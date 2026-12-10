import pytest
from voice_control.intent import IntentClassifier

C = IntentClassifier('Lena', ['lina', 'leena', 'lenna', 'lana', 'laina', 'elena'], 14)


def kind(text):
    i = C.parse(text).intent
    return i.kind, i.name


@pytest.mark.parametrize('text,expected', [
    ('Hello Lena!', ('chat', 'greeting')), ('Hi Lena', ('chat', 'greeting')),
    ('Hey Lena', ('chat', 'greeting')), ('Good morning Lena', ('chat', 'greeting')),
    ('How are you?', ('chat', 'how_are_you')),
    ('hello lena how are you', ('chat', 'how_are_you')),
    ('What are you doing?', ('chat', 'what_doing')),
    ('Are you there?', ('chat', 'presence')), ('Are you listening?', ('chat', 'presence')),
    ('Can you hear me', ('chat', 'presence')),
    ('Thank you, Lena.', ('chat', 'thanks')), ('thanks lena', ('chat', 'thanks')),
    ('Goodbye Lena.', ('chat', 'farewell')), ('good night', ('chat', 'farewell_night')),
    ('What can you do?', ('chat', 'capabilities')), ('who are you', ('chat', 'identity')),
    ('what time is it', ('chat', 'time')), ("what's the date", ('chat', 'date')),
    ('can you move?', ('chat', 'can_move')), ('tell me a joke', ('chat', 'joke')),
    ("Lena what's up", ('chat', 'greeting')),
])
def test_conversation(text, expected):
    assert kind(text) == expected


@pytest.mark.parametrize('text,direction,seconds', [
    ('Move forward', 'forward', None), ('move forward for 3 seconds', 'forward', 3.0),
    ('Turn left', 'left', None), ('turn right for two seconds', 'right', 2.0),
    ('go back', 'backward', None), ('back up', 'backward', None),
    ('please move backward', 'backward', None), ('Lena, move left', 'left', None),
    ('can you move forward?', 'forward', None), ('go straight ahead', 'forward', None),
    ('go forward for a couple of seconds', 'forward', 2.0),
    ('hey lena move forward please', 'forward', None),
    ('drive forward for half a second', 'forward', 0.5),
    ('move forward for one minute', 'forward', 60.0),
])
def test_motion(text, direction, seconds):
    i = C.parse(text).intent
    assert i.kind == 'motion'
    assert i.args == {'direction': direction, 'seconds': seconds}


@pytest.mark.parametrize('text', ['Stop', 'stop moving', 'halt', 'freeze', 'please stop',
                                  'wait', 'stop stop stop', "don't move", 'do not go forward',
                                  'stay', 'hold on', 'robot stop', 'emergency stop'])
def test_stop(text):
    assert C.parse(text).intent.kind == 'stop'


@pytest.mark.parametrize('text', ['stop talking', 'be quiet', 'shut up'])
def test_quiet_is_not_stop(text):
    assert C.parse(text).intent.kind == 'quiet'


@pytest.mark.parametrize('text,expected', [
    ('move', ('clarify', 'direction')), ('turn', ('clarify', 'turn')),
    ('turn forward', ('clarify', 'turn')), ('move left right', ('clarify', 'direction')),
    ('move forward for zero seconds', ('clarify', 'duration')),
    ('forward', ('bare_direction', '')), ('left', ('bare_direction', '')),
    ('move 2 meters', ('unsupported', 'measure')),
    ('turn 90 degrees', ('unsupported', 'measure')),
    ('Follow me', ('unsupported', 'follow')), ('Come here', ('unsupported', 'come_here')),
    ('go to the kitchen', ('unsupported', 'other')), ('turn around', ('unsupported', 'other')),
    ('the', ('clarify', 'repeat')),
])
def test_ambiguous_and_unsupported(text, expected):
    assert kind(text) == expected


@pytest.mark.parametrize('text', [
    'How do I make you move forward?', 'what is the capital of France',
    'do you move forward', 'can you tell me about robots', 'why is the sky blue?'])
def test_questions_never_move(text):
    assert C.parse(text).intent.kind == 'question'


@pytest.mark.parametrize('text', [
    'I like pizza', 'move the chair', 'the robot next door can move forward',
    'I was going to turn left but then I forgot', 'my left arm hurts'])
def test_non_commands_never_move(text):
    assert C.parse(text).intent.kind in ('unknown', 'question')


def test_wake_variants():
    assert C.parse('Lina what time is it').addressed
    assert C.parse('what time is it Lena').addressed
    assert C.parse('Lena').intent.kind == 'attention'
    assert not C.parse('turn left').addressed
    assert not C.parse('a lane change').addressed


def test_led():
    i = C.parse('blink the LED').intent
    assert (i.kind, i.name, i.args) == ('tool', 'blink_led', {'pin': 14})


def test_conversational_phrases_produce_no_motion_kind():
    phrases = ['Hello Lena', 'How are you', 'What are you doing', 'Are you there',
               'Thank you Lena', 'Goodbye Lena', 'What can you do', 'Are you listening',
               'good morning', 'tell me a joke', 'who are you']
    for p in phrases:
        assert C.parse(p).intent.kind not in ('motion', 'bare_direction', 'tool', 'stop')
