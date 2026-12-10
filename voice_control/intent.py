"""Rule-based intent classification (pure Python, no ROS, no ML).

Turns a transcript into a :class:`Parsed` result.  Conversation, control
commands, informational questions and unknown input are separated *before*
anything can move the robot.  Motion is only produced for explicit imperative
phrases ("move forward", "turn left for two seconds"); anything uncertain
becomes a clarification, a question, or ``unknown`` (the latter may go to the
local function-calling model, whose output is grounded again in dialogue.py).

Intent kinds
    stop, quiet, attention, ignore, chat, reply, motion, bare_direction,
    clarify, tool, unsupported, question, unknown
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Intent:
    kind: str
    name: str = ''
    args: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Parsed:
    raw: str
    tokens: tuple          # tokens with the wake word removed
    addressed: bool        # wake word heard in this utterance
    intent: Intent

    @property
    def ntok(self):
        return len(self.tokens)


# ----------------------------------------------------------------- normalise
_CONTRACTIONS = [
    (r"\bwhat's\b|\bwhats\b", 'what is'), (r"\bwhat're\b", 'what are'),
    (r"\bhow's\b|\bhows\b", 'how is'), (r"\bhow're\b", 'how are'),
    (r"\bwho's\b", 'who is'), (r"\bthat's\b", 'that is'), (r"\bit's\b", 'it is'),
    (r"\blet's\b", 'let us'), (r"\byou're\b", 'you are'), (r"\bi'm\b", 'i am'),
    (r"\bdon't\b|\bdont\b", 'do not'), (r"\bdoesn't\b", 'does not'),
    (r"\bcan't\b|\bcant\b", 'can not'), (r"\bwon't\b|\bwont\b", 'will not'),
    (r"\bisn't\b", 'is not'), (r"\bdidn't\b", 'did not'), (r"\bi'll\b", 'i will'),
    (r"\bshouldn't\b", 'should not'), (r"\bnever mind\b", 'nevermind'),
]
_DISFLUENCIES = {'um', 'uh', 'uhm', 'er', 'erm', 'hmm', 'mm', 'ah', 'oh', 'eh'}


def normalize(text: str) -> list:
    t = text.lower().replace('\u2019', "'").replace('`', "'")
    for pattern, repl in _CONTRACTIONS:
        t = re.sub(pattern, repl, t)
    t = t.replace("'", '')
    t = re.sub(r'(?<!\d)\.|\.(?!\d)', ' ', t)     # keep decimal points only
    t = re.sub(r'[^a-z0-9.\s]', ' ', t)
    tokens = [w for w in t.split() if w not in _DISFLUENCIES]
    return ['okay' if w == 'ok' else w for w in tokens]


# ---------------------------------------------------------------- vocabulary
_GREET_WORDS = {'hello', 'hi', 'hey', 'hiya', 'howdy', 'yo', 'heya', 'greetings',
                'terve', 'moi', 'hei', 'hallo'}
_PERIODS = {'morning', 'afternoon', 'evening', 'day'}

_QUIET = re.compile(
    r"(?:be )?(?:quiet|silent|silence)(?: please| now)?|shut up|hush|"
    r"(?:stop|enough|quit) (?:talking|speaking|chatting|answering)(?: now| please)?")

_G = (r"(?:hello|hi|hey|hiya|howdy|yo|heya|greetings|terve|moi|hei|hallo)"
      r"(?: there| again| friend| robot| buddy)?")
_CHAT_RULES = [
    ('greeting', re.compile(
        rf"{_G}|good (?P<period>morning|afternoon|evening|day)(?: to you)?|"
        r"(?:it is )?(?:nice|good|great) to (?:see|hear|meet) you(?: again)?|"
        r"welcome back|what is up|sup|long time no see")),
    ('farewell_night', re.compile(r"good night(?: to you)?|night night|sleep well")),
    ('farewell', re.compile(
        r"(?:good ?bye|bye(?: bye)?|see you(?: later| soon| tomorrow)?|see ya|"
        r"talk to you later|catch you later|have a (?:good|nice|great) (?:day|one)|"
        r"take care|i am (?:going|leaving)(?: now)?|i have to go|later|farewell|so long)"
        r"(?: for now)?")),
    ('thanks', re.compile(
        r"(?:thank you|thanks|thank u|cheers|many thanks|much appreciated|"
        r"i appreciate it|appreciate it)"
        r"(?: very much| so much| a lot| robot| friend| for (?:that|helping|your help|"
        r"everything|the help|listening|answering|the answer))?")),
    ('praise', re.compile(
        r"(?:good|great|nice|excellent|awesome|amazing|perfect|fantastic) "
        r"(?:job|work|one|robot|bot|girl)|well done|you are (?:great|awesome|amazing|"
        r"good|smart|the best|doing great|doing well)")),
    ('how_are_you', re.compile(
        r"how are you(?: doing| feeling)?(?: today| now| this (?:morning|afternoon|evening))?|"
        r"how do you do|how is it going|how is (?:your day|everything|life)(?: going)?|"
        r"how have you been|how are things|are you (?:ok|okay|alright|well|good)|"
        r"you (?:ok|okay|alright)")),
    ('what_doing', re.compile(
        r"what are you (?:doing|up to)(?: now| right now| at the moment| today)?|"
        r"what have you been (?:doing|up to)|what is going on|"
        r"what are you (?:working on|busy with)|are you busy")),
    ('presence', re.compile(
        r"(?:are you|is anyone) (?:there|here|listening|awake|alive|with me|ready|online|"
        r"still (?:there|here|listening))|(?:can|do) you hear me|are you still there")),
    ('capabilities', re.compile(
        r"what can you do(?: for me)?|what else can you do|what do you do|"
        r"what are you (?:able to do|capable of|good at)|"
        r"what are your (?:capabilities|abilities|skills|features|commands)|"
        r"how can you help(?: me)?|what can i (?:ask|say|tell) you(?: to do)?|"
        r"what commands (?:do you (?:know|have|understand)|are available)|help(?: me)?")),
    ('identity', re.compile(
        r"(?:who|what) are you|what is your name|who is this|what should i call you|"
        r"tell me about yourself|introduce yourself|are you a robot")),
    ('creator', re.compile(r"who (?:made|built|created|programmed|designed) you")),
    ('time', re.compile(
        r"what time is it(?: now| right now)?|what is the (?:current )?time(?: now)?|"
        r"do you (?:know|have) the time|tell me the time")),
    ('date', re.compile(
        r"what (?:is|was) (?:the |today is )?(?:date|day)(?: is it)?(?: today)?|"
        r"what day is it(?: today)?|what is today|tell me the date")),
    ('can_move', re.compile(
        r"(?:can|could) you (?:move|drive|walk|turn|go|roll)(?: around)?")),
    ('joke', re.compile(r"(?:tell me |say )?(?:a )?(?:joke|something funny)(?: please)?")),
]

_YES = {'yes', 'yeah', 'yep', 'yup', 'sure', 'correct', 'affirmative', 'do it',
        'go ahead', 'please do', 'yes please', 'okay', 'sure do', 'that is right',
        'right', 'exactly', 'yes do it', 'yes go ahead', 'go for it', 'of course'}
_NO = {'no', 'nope', 'nah', 'cancel', 'nevermind', 'forget it', 'negative', 'do not',
       'no thanks', 'no thank you', 'not now', 'skip it', 'scratch that'}

_LEADING = [('please',), ('can', 'you'), ('could', 'you'), ('would', 'you'),
            ('will', 'you'), ('i', 'want', 'you', 'to'), ('i', 'need', 'you', 'to'),
            ('i', 'would', 'like', 'you', 'to'), ('go', 'ahead', 'and'), ('let', 'us'),
            ('just',), ('robot',), ('now',), ('then',), ('so',), ('and',), ('well',),
            ('okay',), ('good', 'morning'), ('good', 'afternoon'), ('good', 'evening')]
_TRAILING = [('please',), ('now',), ('for', 'me'), ('right', 'now'), ('then',),
             ('okay',), ('thanks',)]

_STOP_FIRST = {'stop', 'halt', 'freeze', 'brake', 'abort', 'wait', 'stay', 'enough'}
_STOP_PHRASES = {'hold on', 'hold up', 'hold it', 'do not move', 'do not go',
                 'stand still', 'emergency stop', 'that is enough', 'do not go anywhere'}

_MOVE_VERBS = {'move', 'go', 'drive', 'walk', 'head', 'roll', 'travel', 'proceed',
               'advance', 'step', 'keep', 'continue'}
_TURN_VERBS = {'turn', 'rotate', 'spin', 'pivot', 'steer'}
_DIRS = {'forward': 'forward', 'forwards': 'forward', 'ahead': 'forward',
         'straight': 'forward', 'backward': 'backward', 'backwards': 'backward',
         'back': 'backward', 'reverse': 'backward', 'left': 'left', 'right': 'right'}
_MOTION_FILLER = {'a', 'bit', 'little', 'slightly', 'just', 'the', 'to', 'towards',
                  'toward', 'your', 'my', 'of', 'way', 'side', 'direction', 'slowly',
                  'carefully', 'again', 'some', 'more', 'further', 'up', 'in', 'on',
                  'going', 'moving', 'please', 'robot'}
_TIME_UNITS = {'second': 1, 'seconds': 1, 'sec': 1, 'secs': 1, 's': 1,
               'minute': 60, 'minutes': 60, 'min': 60, 'mins': 60}
_MEASURE_UNITS = {'meter', 'meters', 'metre', 'metres', 'm', 'cm', 'centimeter',
                  'centimeters', 'foot', 'feet', 'inch', 'inches', 'step', 'steps',
                  'degree', 'degrees', 'yard', 'yards', 'mile', 'miles', 'km'}
_NUMBER_WORDS = {'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
                 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10, 'eleven': 11,
                 'twelve': 12, 'fifteen': 15, 'twenty': 20, 'thirty': 30, 'half': 0.5,
                 'couple': 2}

_LED_WORDS = {'led', 'light', 'lights', 'lamp', 'diode'}
_LED_VERBS = {'blink', 'flash', 'toggle', 'flicker'}

_UNSUPPORTED = [
    ('follow', re.compile(r"(?:keep |start )?follow(?:ing)?(?: me| us| him| her| that| them)?")),
    ('come_here', re.compile(
        r"(?:come|get)(?: over)?(?: here| over here| to me| closer| towards me| back to me)?|"
        r"come (?:with me|along)|come back(?: here)?|approach(?: me)?")),
    ('other', re.compile(
        r"(?:dance|sing|jump|fly|fetch|go home|return home|dock|charge|"
        r"bring .+|pick .+|take (?:a )?(?:photo|picture|selfie|video)|go to .+|"
        r"navigate .+|clean .+|open .+|close .+|play .+|do a .+)")),
]

_QUESTION_START = {'what', 'who', 'why', 'how', 'when', 'where', 'which', 'whose', 'is',
                   'are', 'do', 'does', 'did', 'can', 'could', 'will', 'would',
                   'should', 'have', 'has', 'tell', 'explain', 'describe'}


def _to_number(tok):
    if tok in _NUMBER_WORDS:
        return float(_NUMBER_WORDS[tok])
    try:
        return float(tok)
    except ValueError:
        return None


class IntentClassifier:
    def __init__(self, wake_word='Lena', aliases=(), led_pin=14):
        self.names = {wake_word.strip().lower(), *[a.strip().lower() for a in aliases if a]}
        self.led_pin = led_pin

    # ------------------------------------------------------------------ wake
    def _is_wake(self, tok):
        # Exact match against the configured name and aliases only.  Fuzzy
        # matching was rejected: it wakes the robot on ordinary words.
        return tok in self.names

    def strip_wake(self, tokens):
        """Remove the wake word near the start and/or at the end."""
        tokens, found = list(tokens), False
        for _ in range(2):                      # "Lena, ... , Lena"
            n = len(tokens)
            for idx in sorted(set(range(min(3, n))) | {n - 1}) if n else []:
                if self._is_wake(tokens[idx]):
                    tokens = tokens[:idx] + tokens[idx + 1:]
                    found = True
                    break
            else:
                break
        return found, tokens

    # ----------------------------------------------------------------- parse
    def parse(self, text: str) -> Parsed:
        tokens = normalize(text)
        addressed, core = self.strip_wake(tokens)
        if not core:
            intent = Intent('attention') if addressed else Intent('ignore')
        else:
            intent = self._classify(core, text, 0)
        return Parsed(text, tuple(core), addressed, intent)

    # -------------------------------------------------------------- classify
    def _classify(self, tokens, raw, depth):
        s = ' '.join(tokens)
        n = len(tokens)

        if _QUIET.fullmatch(s):
            return Intent('quiet')
        if self._is_stop(tokens, s):
            return Intent('stop')

        for name, rx in _CHAT_RULES:
            m = rx.fullmatch(s)
            if m:
                args = {}
                if name == 'greeting' and m.groupdict().get('period'):
                    args['period'] = m.group('period')
                return Intent('chat', name, args)

        if s in _YES:
            return Intent('reply', 'yes')
        if s in _NO:
            return Intent('reply', 'no')

        # Strip politeness / greeting prefixes and classify the remainder.
        stripped = self._strip_edges(tokens)
        if stripped != tokens and depth < 4:
            if not stripped:
                return Intent('clarify', 'repeat')
            return self._classify(stripped, raw, depth + 1)

        # "don't move" / "do not go forward": never act, halt to be safe.
        if ({'not', 'never'} & set(tokens)
                and (_MOVE_VERBS | _TURN_VERBS | set(_DIRS)) & set(tokens)):
            return Intent('stop', 'negated')

        motion = self._parse_motion(tokens)
        if motion is not None:
            return motion

        if (_LED_VERBS & set(tokens)) and (_LED_WORDS & set(tokens)):
            return Intent('tool', 'blink_led', {'pin': self.led_pin})

        for name, rx in _UNSUPPORTED:
            if rx.fullmatch(s):
                return Intent('unsupported', name)

        if raw.strip().endswith('?') or tokens[0] in _QUESTION_START:
            return Intent('question')

        if n == 1:
            return Intent('clarify', 'repeat')
        return Intent('unknown')

    def _is_stop(self, tokens, s):
        n = len(tokens)
        first = tokens[0]
        if first in _STOP_FIRST:
            limit = 5 if first in ('stop', 'halt', 'freeze', 'brake', 'abort') else 3
            if n <= limit:
                return True
        if n <= 3 and 'stop' in tokens:
            return True
        return s in _STOP_PHRASES

    @staticmethod
    def _strip_edges(tokens):
        toks = list(tokens)
        changed = True
        while changed and toks:
            changed = False
            for pat in _LEADING:
                if len(toks) > len(pat) and tuple(toks[:len(pat)]) == pat:
                    toks = toks[len(pat):]
                    changed = True
            if toks and toks[0] in _GREET_WORDS and len(toks) > 1:
                toks = toks[1:]
                changed = True
            if (len(toks) > 2 and toks[0] == 'good' and toks[1] in _PERIODS):
                toks = toks[2:]
                changed = True
            for pat in _TRAILING:
                if len(toks) > len(pat) and tuple(toks[-len(pat):]) == pat:
                    toks = toks[:-len(pat)]
                    changed = True
        return toks

    # ---------------------------------------------------------------- motion
    def _parse_motion(self, tokens):
        toks = [t for t in tokens if t not in _MOTION_FILLER]
        if not toks:
            return None
        first = toks[0]
        implied_verb = first in ('back', 'reverse')
        if first in _MOVE_VERBS:
            verb_kind = 'move'
        elif first in _TURN_VERBS:
            verb_kind = 'turn'
        elif implied_verb:
            verb_kind = 'move'
        elif (first in _DIRS or first in _TIME_UNITS or first == 'for'
              or _to_number(first) is not None):
            verb_kind = 'bare'
        else:
            return None
        rest = toks if (implied_verb or verb_kind == 'bare') else toks[1:]

        dirs, seconds, i = [], None, 0
        while i < len(rest):
            t = rest[i]
            nxt = rest[i + 1] if i + 1 < len(rest) else None
            if t in _DIRS:
                dirs.append(_DIRS[t])
            elif t == 'for':
                pass
            elif t in ('around', 'about'):
                return Intent('unsupported', 'other')
            elif t in _MEASURE_UNITS:
                return Intent('unsupported', 'measure')
            elif _to_number(t) is not None and nxt in _MEASURE_UNITS:
                return Intent('unsupported', 'measure')
            elif _to_number(t) is not None and nxt in _TIME_UNITS:
                seconds = _to_number(t) * _TIME_UNITS[nxt]
                i += 1
            elif t in _TIME_UNITS:                       # "for a second"
                seconds = float(_TIME_UNITS[t])
            else:
                return None                              # unrecognised word: not a clean command
            i += 1

        distinct = set(dirs)
        if len(distinct) > 1:
            return Intent('clarify', 'turn' if verb_kind == 'turn' else 'direction',
                          {'seconds': seconds})
        if seconds is not None and seconds <= 0:
            return Intent('clarify', 'duration')
        if not distinct:
            if verb_kind == 'bare':
                return None
            return Intent('clarify', 'turn' if verb_kind == 'turn' else 'direction',
                          {'seconds': seconds})
        direction = next(iter(distinct))
        if verb_kind == 'turn' and direction not in ('left', 'right'):
            return Intent('clarify', 'turn', {'seconds': seconds})
        if verb_kind == 'bare':
            return Intent('bare_direction', '', {'direction': direction, 'seconds': seconds})
        return Intent('motion', '', {'direction': direction, 'seconds': seconds})
