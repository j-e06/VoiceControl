"""Dialogue policy: decides what the robot does and says for each transcript.

Pure Python (no ROS, audio or ML imports) so it can be unit-tested anywhere.

Safety rules enforced here
  * STOP is always honoured (short unaddressed utterances included, even while
    the robot is talking) and never needs a slow component.
  * Only an explicit imperative produces motion.  Conversation, questions and
    unknown input can never move the robot.
  * Output of the local function-calling model (planner) is *re-validated*:
    the direction must literally appear in what the user said.
  * Low speech-recognition confidence turns motion into a clarification.
  * Stale or duplicated motion commands are dropped.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime

from .intent import _GREET_WORDS, Intent, IntentClassifier
from .responses import Responder

_PHRASE = {'forward': 'moving forward', 'backward': 'moving backward',
           'left': 'turning left', 'right': 'turning right'}
_GROUND = {
    'forward': {'forward', 'forwards', 'ahead', 'straight', 'front'},
    'backward': {'backward', 'backwards', 'back', 'reverse', 'behind'},
    'left': {'left'}, 'right': {'right'},
    'stop': {'stop', 'halt', 'freeze', 'brake'},
}
_LED_GROUND = {'blink', 'flash', 'led', 'light', 'lights', 'lamp'}
_NUMERIC = {'second', 'seconds', 'sec', 'secs', 'minute', 'minutes'}


@dataclass
class Decision:
    """What the node should do.  Empty Decision = do nothing."""
    say: str = ''
    stop: bool = False
    quiet: bool = False             # interrupt current speech
    motion: tuple = None            # (direction, seconds)
    tool: tuple = None              # (name, args)
    deferred: str = ''              # '' | 'tool' | 'resolve' -> slow worker
    text: str = ''                  # text for deferred resolution
    kind: str = ''                  # intent kind, for logging
    heard_at: float = 0.0
    reason: str = ''


def _fmt_seconds(s):
    return f"{s:g} second{'' if s == 1 else 's'}"


class DialogueManager:
    def __init__(self, cfg, classifier=None, responder=None, clock=time.monotonic,
                 now_fn=datetime.now, log=None):
        self.cfg = cfg
        self.classifier = classifier or IntentClassifier(
            cfg.wake_word, cfg.wake_aliases, cfg.led_pin)
        self.responder = responder or Responder()
        self.clock = clock
        self.now_fn = now_fn
        self.log = log or logging.getLogger('voice_control.dialogue')
        self.motion_state = lambda: None     # -> current direction or None
        self.planner = None                  # tool_exec.ToolExecutor-like (plan())
        self.llm = None                      # llm.OpenAICompatChat-like (reply())
        self.armed_until = 0.0
        self.pending = None
        self.history = deque(maxlen=max(2, cfg.history_turns * 2))
        self._last_motion = None
        self._lock = threading.RLock()

    # ------------------------------------------------------------ utilities
    def phrase(self, key, **fmt):
        return self.responder.say(key, **fmt)

    def arm(self, now=None):
        """Open (or extend) the window in which no wake word is needed."""
        with self._lock:
            now = self.clock() if now is None else now
            self.armed_until = max(self.armed_until, now + self.cfg.command_timeout)

    def _arm_for_reply(self, say):
        # Window starts roughly when the reply has been spoken (~12 chars/s);
        # the TTS completion callback extends it precisely.
        self.armed_until = max(self.armed_until, self.clock() + self.cfg.command_timeout
                               + len(say) / 12.0)

    def _remember(self, user_text, reply):
        if user_text:
            self.history.append(('user', user_text))
        if reply:
            self.history.append(('assistant', reply))

    def _reply(self, say, parsed_text='', kind='', heard_at=0.0, arm=True, **extra):
        if arm:
            self._arm_for_reply(say)
        self._remember(parsed_text, say)
        return Decision(say=say, kind=kind, heard_at=heard_at, **extra)

    # -------------------------------------------------------------- handle
    def handle(self, text, heard_at=None, during_tts=False, confidence=None) -> Decision:
        """Fast, local, non-blocking classification of one transcript."""
        with self._lock:
            now = self.clock()
            heard_at = now if heard_at is None else heard_at
            parsed = self.classifier.parse(text)
            intent = parsed.intent
            armed = heard_at <= self.armed_until
            require = self.cfg.require_wake_word
            direct = parsed.addressed or armed or not require
            utter = ' '.join(parsed.tokens)

            if intent.kind == 'stop':
                if direct or parsed.ntok <= 3:
                    return self._stop(intent, heard_at, utter)
                return Decision(reason='long unaddressed stop-like speech ignored')
            if during_tts:
                return Decision(reason='speech during playback ignored')
            if not direct:
                return Decision(reason='not addressed')
            if intent.kind == 'ignore':
                return Decision(reason='empty')
            if intent.kind == 'quiet':
                return Decision(quiet=True, kind='quiet', heard_at=heard_at)

            low_conf = (confidence is not None
                        and confidence < self.cfg.stt_min_confidence)
            self._expire_pending(heard_at)
            if self.pending:
                decision = self._handle_pending(intent, utter, heard_at, low_conf)
                if decision is not None:
                    return decision
            return self._dispatch(intent, utter, heard_at, low_conf)

    # ---------------------------------------------------------------- stop
    def _stop(self, intent, heard_at, utter):
        self.pending = None
        if intent.name == 'negated':
            say = self.phrase('negated_stop')
        elif self.motion_state():
            say = self.phrase('ack_stop')
        else:
            say = self.phrase('already_stopped')
        self._arm_for_reply(say)
        self._remember(utter, say)
        return Decision(stop=True, say=say, kind='stop', heard_at=heard_at)

    # ------------------------------------------------------------- pending
    def _expire_pending(self, heard_at):
        if self.pending and heard_at > self.pending['expires']:
            self.pending = None

    def _set_pending(self, **data):
        data['expires'] = (self.clock() + self.cfg.command_timeout + 4.0)
        self.pending = data

    def _handle_pending(self, intent, utter, heard_at, low_conf):
        pend, kind = self.pending, self.pending['type']
        if intent.kind == 'reply':
            self.pending = None
            if intent.name == 'no':
                return self._reply(self.phrase('cancelled'), utter, 'reply', heard_at)
            if kind == 'confirm_move' and not low_conf:
                return self._motion(pend['direction'], pend['seconds'], heard_at, utter)
            return None
        if kind == 'clarify_direction' and intent.kind in ('bare_direction', 'motion'):
            direction = intent.args['direction']
            if pend['turn'] and direction not in ('left', 'right'):
                return self._reply(self.phrase('clarify_turn'), utter, 'clarify', heard_at)
            self.pending = None
            if low_conf:
                return self._reply(self.phrase('clarify_repeat'), utter, 'clarify', heard_at)
            seconds = intent.args.get('seconds')
            return self._motion(direction, pend['seconds'] if seconds is None else seconds,
                                heard_at, utter)
        self.pending = None          # unrelated utterance abandons the question
        return None

    # ------------------------------------------------------------ dispatch
    def _dispatch(self, intent, utter, heard_at, low_conf):
        k = intent.kind
        if k == 'attention':
            return self._reply(self.phrase('attention'), utter, k, heard_at)
        if k == 'chat':
            return self._chat(intent, utter, heard_at)
        if k == 'reply':
            return Decision(reason='reply without pending question', kind=k)
        if k in ('motion', 'bare_direction', 'tool') and low_conf:
            return self._reply(self.phrase('clarify_repeat'), utter, 'clarify', heard_at)
        if k == 'motion':
            return self._motion(intent.args['direction'], intent.args['seconds'],
                                heard_at, utter)
        if k == 'bare_direction':
            direction = intent.args['direction']
            self._set_pending(type='confirm_move', direction=direction,
                              seconds=intent.args['seconds'])
            return self._reply(self.phrase('confirm_move', direction=direction),
                               utter, k, heard_at)
        if k == 'tool':
            name, args = intent.name, dict(intent.args)
            say = self.phrase('ack_led') if name == 'blink_led' else ''
            self._arm_for_reply(say)
            self._remember(utter, say)
            return Decision(say=say, tool=(name, args), deferred='tool', kind=k,
                            heard_at=heard_at)
        if k == 'clarify':
            if intent.name == 'repeat':
                return self._reply(self.phrase('clarify_repeat'), utter, k, heard_at)
            if intent.name == 'duration':
                return self._reply(self.phrase('clarify_duration'), utter, k, heard_at)
            turn = intent.name == 'turn'
            self._set_pending(type='clarify_direction', turn=turn,
                              seconds=intent.args.get('seconds'))
            return self._reply(self.phrase('clarify_turn' if turn else 'clarify_direction'),
                               utter, k, heard_at)
        if k == 'unsupported':
            key = {'follow': 'unsupported_follow', 'come_here': 'unsupported_come',
                   'measure': 'unsupported_measure'}.get(intent.name, 'unsupported_other')
            return self._reply(self.phrase(key), utter, k, heard_at)
        if k in ('question', 'unknown'):
            self._arm_for_reply('')
            return Decision(deferred='resolve', text=utter, kind=k, heard_at=heard_at)
        return Decision(reason=f'unhandled intent {k}')

    def _chat(self, intent, utter, heard_at):
        name, R = intent.name, self.responder
        if name == 'greeting':
            key = {'morning': 'greeting_morning', 'afternoon': 'greeting_afternoon',
                   'evening': 'greeting_evening'}.get(intent.args.get('period'), 'greeting')
            say = R.say(key)
        elif name == 'what_doing':
            moving = self.motion_state()
            say = (R.say('what_doing_moving', phrase=_PHRASE[moving]) if moving
                   else R.say('what_doing'))
        elif name == 'identity':
            say = R.say('identity', name=self.cfg.wake_word)
        elif name == 'time':
            say = R.say('time', time=self.now_fn().strftime('%I:%M %p').lstrip('0'))
        elif name == 'date':
            now = self.now_fn()
            say = R.say('date', date=f'{now:%A, %B} {now.day}')
        else:
            say = R.say(name)            # keys match intent names
        decision = self._reply(say, utter, 'chat', heard_at)
        if name in ('farewell', 'farewell_night'):
            self.armed_until = 0.0
            self.pending = None
        return decision

    # -------------------------------------------------------------- motion
    def _motion(self, direction, seconds, heard_at, utter):
        with self._lock:
            now = self.clock()
            secs = self.cfg.default_motion_seconds if seconds is None else float(seconds)
            explicit = seconds is not None
            if secs <= 0:
                return self._reply(self.phrase('clarify_duration'), utter, 'clarify', heard_at)
            if now - heard_at > self.cfg.motion_max_age_seconds:
                return self._reply(self.phrase('stale_motion'), utter, 'motion', heard_at)
            clamped = secs > self.cfg.max_motion_seconds
            secs = min(secs, self.cfg.max_motion_seconds)
            last = self._last_motion
            if (last and last[0] == direction and abs(last[1] - secs) < 1e-6
                    and now - last[2] < self.cfg.dedupe_window_seconds):
                return Decision(reason='duplicate motion command', kind='motion')
            self._last_motion = (direction, secs, now)
            phrase = _PHRASE[direction]
            if clamped:
                say = self.phrase('move_clamped', phrase=phrase, duration=_fmt_seconds(secs))
            elif explicit:
                say = self.phrase('move_timed', phrase=phrase, duration=_fmt_seconds(secs))
            else:
                say = self.phrase(f'move_{direction}')
            self._arm_for_reply(say)
            self._remember(utter, say)
            return Decision(say=say, motion=(direction, secs), kind='motion',
                            heard_at=heard_at)

    # ------------------------------------------------- slow path (worker)
    def resolve(self, decision: Decision) -> Decision:
        """Needle planner then LLM for input the rules could not place.

        Called from the slow worker thread; may block on model/network.
        """
        text, kind, heard_at = decision.text, decision.kind, decision.heard_at
        if kind == 'unknown' and self.planner is not None:
            try:
                planned = self._from_planner(text, heard_at)
            except Exception as error:
                self.log.error(f'Planner failed: {error}')
                planned = None
            if planned is not None:
                return planned

        llm = self.llm
        if llm is not None:
            with self._lock:
                history = list(self.history)
            try:
                reply = llm.reply(text, history)
            except Exception as error:
                self.log.warning(f'LLM unavailable: {error}')
                reply = None
            if reply:
                with self._lock:
                    return self._reply(reply, text, kind, heard_at)

        with self._lock:
            key = 'unknown_question' if kind == 'question' else 'clarify_repeat'
            return self._reply(self.phrase(key), text, kind, heard_at)

    def _from_planner(self, text, heard_at):
        plan = self.planner.plan(text)
        if len(plan.calls) != 1:
            return None
        conf = plan.confidence
        if conf is not None and conf < self.cfg.needle_min_confidence:
            self.log.info(f'Planner confidence {conf} below threshold; ignoring')
            return None
        name, args = plan.calls[0]
        words = set(text.split())
        with self._lock:
            if name == 'move_robot':
                direction = args.get('direction')
                if direction not in _GROUND or not (_GROUND[direction] & words):
                    self.log.info(f'Planner direction {direction!r} not grounded in speech')
                    return None
                if direction == 'stop':
                    return self._stop(Intent('stop'), heard_at, text)
                seconds = args.get('mvtime')
                # Accept a duration only if the user actually said a number.
                has_number = any(w.replace('.', '', 1).isdigit() for w in words) or \
                    bool(_NUMERIC & words)
                return self._motion(direction, seconds if has_number else None,
                                    heard_at, text)
            if name == 'blink_led' and _LED_GROUND & words:
                say = self.phrase('ack_led')
                self._arm_for_reply(say)
                self._remember(text, say)
                return Decision(say=say, tool=('blink_led', {'pin': self.cfg.led_pin}),
                                deferred='tool', kind='tool', heard_at=heard_at)
            if name == 'hello_user' and _GREET_WORDS & words:
                return self._reply(self.phrase('greeting'), text, 'chat', heard_at)
        return None
