from voice_control.config import VoiceConfig
from voice_control.dialogue import DialogueManager
from voice_control.tool_exec import Plan


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def make(**cfg):
    clock = Clock()
    dm = DialogueManager(VoiceConfig(**cfg), clock=clock)
    return dm, clock


def test_unaddressed_speech_ignored_but_stop_honoured():
    dm, c = make()
    assert not dm.handle('move forward', c.t).motion
    assert dm.handle('stop', c.t).stop
    assert not dm.handle('this is a long sentence that happens to contain stop', c.t).stop


def test_motion_with_wake_word_and_ack():
    dm, c = make()
    d = dm.handle('Lena move forward', c.t)
    assert d.motion == ('forward', 1.0) and 'forward' in d.say.lower()


def test_followup_window_and_expiry():
    dm, c = make()
    dm.handle('Hello Lena', c.t)
    c.t += 2
    assert dm.handle('How are you?', c.t).say                 # armed
    c.t += 60
    assert dm.handle('turn left', c.t).reason == 'not addressed'


def test_farewell_closes_window():
    dm, c = make()
    dm.handle('Goodbye Lena', c.t)
    assert dm.handle('move forward', c.t).reason == 'not addressed'


def test_conversation_never_moves():
    dm, c = make()
    for t in ['Hello Lena', 'How are you', 'What are you doing', 'Are you there',
              'Thank you Lena', 'what can you do', 'tell me a joke', 'I like pizza',
              'how do I make you move forward', 'Follow me', 'Come here']:
        c.t += 20
        d = dm.handle('Lena ' + t, c.t)
        assert d.motion is None and not d.stop and d.tool is None, t


def test_greeting_variation_not_repeated_back_to_back():
    dm, c = make()
    said = []
    for _ in range(8):
        c.t += 1
        said.append(dm.handle('Hello Lena', c.t).say)
    assert all(a != b for a, b in zip(said, said[1:]))
    assert len(set(said)) > 1


def test_ambiguous_then_clarified():
    dm, c = make()
    d = dm.handle('Lena move', c.t)
    assert d.motion is None and 'which way' in d.say.lower()
    c.t += 2
    d = dm.handle('left', c.t)
    assert d.motion == ('left', 1.0)


def test_turn_clarification_rejects_forward():
    dm, c = make()
    dm.handle('Lena turn', c.t)
    d = dm.handle('forward', c.t + 1)
    assert d.motion is None and 'left or right' in d.say.lower()


def test_bare_direction_needs_confirmation():
    dm, c = make()
    d = dm.handle('Lena forward', c.t)
    assert d.motion is None and 'forward' in d.say
    assert dm.handle('yes', c.t + 1).motion == ('forward', 1.0)
    dm2, c2 = make()
    dm2.handle('Lena forward', c2.t)
    d = dm2.handle('no', c2.t + 1)
    assert d.motion is None
    assert dm2.handle('yes', c2.t + 2).motion is None         # nothing pending any more


def test_yes_without_pending_does_nothing():
    dm, c = make()
    dm.handle('Hello Lena', c.t)
    assert dm.handle('yes', c.t + 1).motion is None


def test_unrelated_utterance_abandons_pending():
    dm, c = make()
    dm.handle('Lena forward', c.t)
    dm.handle('what time is it', c.t + 1)
    assert dm.handle('yes', c.t + 2).motion is None


def test_duration_clamped_and_announced():
    dm, c = make(max_motion_seconds=5.0)
    d = dm.handle('Lena move forward for 30 seconds', c.t)
    assert d.motion == ('forward', 5.0) and 'longest' in d.say


def test_duplicate_motion_suppressed():
    dm, c = make()
    assert dm.handle('Lena move forward', c.t).motion
    assert dm.handle('Lena move forward', c.t + 0.5).motion is None
    c.t += 5
    assert dm.handle('Lena move forward', c.t).motion


def test_stale_motion_dropped():
    dm, c = make()
    d = dm.handle('Lena move forward', heard_at=c.t - 20)
    assert d.motion is None and 'too long' in d.say


def test_low_confidence_blocks_motion_not_stop():
    dm, c = make()
    assert dm.handle('Lena move forward', c.t, confidence=0.1).motion is None
    assert dm.handle('stop', c.t, confidence=0.1).stop


def test_during_tts_only_stop():
    dm, c = make()
    assert dm.handle('Lena move forward', c.t, during_tts=True).motion is None
    assert dm.handle('hello lena', c.t, during_tts=True).say == ''
    assert dm.handle('stop', c.t, during_tts=True).stop


def test_robot_own_speech_is_not_a_stop():
    dm, c = make()
    for phrase in ['Stopping now.', 'Okay, stopped.', 'Stopping.', "I'm already stopped."]:
        assert not dm.handle(phrase, c.t, during_tts=True).stop, phrase


def test_stop_message_depends_on_motion_state():
    dm, c = make()
    idle = dm.handle('stop', c.t)
    assert idle.stop and ('already' in idle.say.lower() or 'not moving' in idle.say.lower())
    dm.motion_state = lambda: 'forward'
    moving = dm.handle('stop', c.t + 5)
    assert moving.stop and moving.say in ('Stopping now.', 'Okay, stopped.', 'Stopping.')


def test_negated_motion_halts_instead_of_moving():
    dm, c = make()
    d = dm.handle("Lena don't move forward", c.t)
    assert d.stop and d.motion is None


def test_questions_deferred_and_fallback_text():
    dm, c = make()
    d = dm.handle('Lena why is the sky blue', c.t)
    assert d.deferred == 'resolve' and d.motion is None
    out = dm.resolve(d)
    assert 'not sure' in out.say.lower() and out.motion is None


def test_llm_used_for_questions_but_cannot_act():
    dm, c = make()

    class LLM:
        def reply(self, text, history):
            return 'Because of Rayleigh scattering. Moving forward now!'
    dm.llm = LLM()
    out = dm.resolve(dm.handle('Lena why is the sky blue', c.t))
    assert 'Rayleigh' in out.say and out.motion is None and not out.stop


def test_llm_failure_falls_back():
    dm, c = make()

    class LLM:
        def reply(self, text, history):
            raise RuntimeError('network down')
    dm.llm = LLM()
    assert dm.resolve(dm.handle('Lena why is the sky blue', c.t)).say


class FakePlanner:
    def __init__(self, calls, conf=0.9):
        self.p = Plan(conf, calls)

    def plan(self, text):
        return self.p


def test_planner_grounded_motion_executes():
    dm, c = make()
    dm.planner = FakePlanner([('move_robot', {'direction': 'forward'})])
    d = dm.handle('Lena proceed ahead of me', c.t)
    assert d.deferred == 'resolve'
    out = dm.resolve(d)
    assert out.motion == ('forward', 1.0)


def test_planner_ungrounded_motion_rejected():
    dm, c = make()
    dm.planner = FakePlanner([('move_robot', {'direction': 'forward'})])
    out = dm.resolve(dm.handle('Lena I really like pizza', c.t))
    assert out.motion is None and out.say


def test_planner_low_confidence_and_multi_call_rejected():
    dm, c = make()
    dm.planner = FakePlanner([('move_robot', {'direction': 'forward'})], conf=0.2)
    assert dm.resolve(dm.handle('Lena proceed ahead of me', c.t)).motion is None
    dm.planner = FakePlanner([('move_robot', {'direction': 'forward'}),
                              ('move_robot', {'direction': 'left'})])
    assert dm.resolve(dm.handle('Lena proceed ahead then left', c.t + 10)).motion is None


def test_planner_duration_requires_spoken_number():
    dm, c = make()
    dm.planner = FakePlanner([('move_robot', {'direction': 'left', 'mvtime': 25})])
    out = dm.resolve(dm.handle('Lena swing leftwards left', c.t))
    assert out.motion == ('left', 1.0)


def test_planner_hello_requires_greeting_word():
    dm, c = make()
    dm.planner = FakePlanner([('hello_user', {})])
    assert 'hello' not in dm.resolve(dm.handle('Lena I like pizza', c.t)).kind


def test_led_tool_deferred():
    dm, c = make()
    d = dm.handle('Lena blink the LED', c.t)
    assert d.deferred == 'tool' and d.tool == ('blink_led', {'pin': 14}) and d.say


def test_history_is_bounded():
    dm, c = make(history_turns=2)
    for i in range(10):
        dm.handle('Lena hello', c.t + i * 10)
    assert len(dm.history) <= 4


def test_require_wake_word_false():
    dm, c = make(require_wake_word=False)
    assert dm.handle('move forward', c.t).motion
