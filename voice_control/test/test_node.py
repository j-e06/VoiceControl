"""Node-level tests with stubbed ROS: wiring, motion state, safety paths."""
import time

import pytest
from voice_control.tool_exec import ToolExecutor
from voice_control.voice_control_node import VoiceControlNode


class FakeTTS:
    def __init__(self):
        self.spoken, self.interrupts = [], 0

    def speak(self, text, on_done=None, interrupt=False):
        self.spoken.append(text)
        return True

    def interrupt(self):
        self.interrupts += 1

    def is_active(self):
        return False

    def shutdown(self):
        pass


@pytest.fixture
def node():
    n = VoiceControlNode(start_workers=False, tts=FakeTTS())
    yield n
    n.destroy_node()


def twists(n):
    return [(m.linear.x, m.angular.z) for m in n.pub_cmd.sent]


def say(n, text, at=None):
    return n.handle_transcript(text, time.monotonic() if at is None else at)


def test_parameters_declared_with_defaults(node):
    assert node.cfg.wake_word == 'Lena' and node.cfg.command_timeout == 7.0
    assert node.cfg.max_motion_seconds == 15.0


def test_chat_publishes_response_and_never_moves(node):
    for t in ['Hello Lena', 'How are you', 'What are you doing', 'Are you there',
              'Thank you Lena', 'Goodbye Lena']:
        say(node, t if t.startswith(('Hello', 'Goodbye')) else 'Lena ' + t)
    assert twists(node) == []
    assert len(node.pub_response.sent) == 6
    assert len(node.tts.spoken) == 6


def test_move_then_auto_stop(node):
    say(node, 'Lena move forward for 1 seconds')
    assert twists(node)[-1] == (0.075, 0.0)
    assert node.current_motion() == 'forward'
    node._motion_end = time.monotonic() - 0.01
    node.control_callback()
    assert twists(node)[-1] == (0.0, 0.0) and node.current_motion() is None


def test_turns_use_angular_speed(node):
    say(node, 'Lena turn left')
    assert twists(node)[-1] == (0.0, 0.4)
    say(node, 'stop')
    say(node, 'Lena turn right', time.monotonic() + 5)
    assert twists(node)[-1] == (0.0, -0.4)


def test_stop_is_immediate_unaddressed_and_interrupts_speech(node):
    say(node, 'Lena move forward')
    before = node.tts.interrupts
    say(node, 'stop')
    assert twists(node)[-1] == (0.0, 0.0)
    assert node.current_motion() is None
    assert node.tts.interrupts == before + 1
    assert node.tts.spoken[-1] in ('Stopping now.', 'Okay, stopped.', 'Stopping.')


def test_stop_during_playback_barge_in(node):
    say(node, 'Lena move forward for 10 seconds')
    node.handle_transcript('stop', time.monotonic(), during_tts=True)
    assert twists(node)[-1] == (0.0, 0.0)


def test_unaddressed_noise_does_nothing(node):
    say(node, 'move forward please')
    assert twists(node) == [] and node.tts.spoken == []


def test_deferred_question_goes_to_worker_not_callback(node):
    d = say(node, 'Lena why is the sky blue')
    assert d.deferred == 'resolve'
    assert node.slow_queue.qsize() == 1
    node.run_deferred(node.slow_queue.get_nowait())
    assert 'not sure' in node.tts.spoken[-1].lower()
    assert twists(node) == []


def test_deferred_led_tool_success_and_failure(node):
    calls = []
    node.tool_executor = type('T', (), {'execute': lambda s, n, a: calls.append((n, a)) or {'ok': 1}})()
    say(node, 'Lena blink the LED')
    node.run_deferred(node.slow_queue.get_nowait())
    assert calls == [('blink_led', {'pin': 14})]

    def fail(s, n, a):
        raise RuntimeError('no gpio')
    node.tool_executor = type('T', (), {'execute': fail})()
    say(node, 'Lena blink the LED', time.monotonic() + 30)
    node.run_deferred(node.slow_queue.get_nowait())
    assert "couldn't" in node.tts.spoken[-1].lower() or 'wrong' in node.tts.spoken[-1].lower()


def test_queue_move_tool_handler_validation(node):
    assert 'error' in node.queue_move('sideways')
    assert 'error' in node.queue_move('forward', float('nan'))
    assert 'error' in node.queue_move('forward', -1)
    assert node.queue_move('forward', 999)['seconds'] == node.cfg.max_motion_seconds
    node.stop_motion()


def test_utterance_queue_keeps_newest(node):
    for i in range(10):
        node.queue_utterance(i, {})
    items = []
    while not node.utterance_queue.empty():
        items.append(node.utterance_queue.get_nowait()[0])
    assert items == [6, 7, 8, 9]


def test_destroy_publishes_final_stop():
    n = VoiceControlNode(start_workers=False, tts=FakeTTS())
    say(n, 'Lena move forward')
    n.destroy_node()
    assert twists(n)[-1] == (0.0, 0.0)


def test_tool_executor_without_needle_and_schema_consistency():
    ex = ToolExecutor(move_handler=lambda **k: k, use_needle=False)
    assert not ex.has_planner and ex.plan('hello').calls == []
    assert ex.execute('hello_user', {}) == {'greeting': True}
    with pytest.raises(Exception):
        ex.execute('blink_led', {'pin': 99})          # schema enum guards GPIO pin


def test_tool_executor_plan_validates_with_fake_needle(monkeypatch):
    import sys
    import types

    class Needle:
        def __init__(self, tools): pass
        def reset(self): pass
        def complete(self, text):
            return {'confidence': 0.9, 'function_calls': [
                {'name': 'move_robot', 'arguments': {'direction': 'forward'}},
                {'name': 'move_robot', 'arguments': {'direction': 'up'}},      # invalid enum
                {'name': 'nope', 'arguments': {}}]}
    monkeypatch.setitem(sys.modules, 'needle', types.SimpleNamespace(Needle=Needle))
    ex = ToolExecutor(move_handler=lambda **k: k)
    plan = ex.plan('x')
    assert plan.calls == [('move_robot', {'direction': 'forward'})] and plan.confidence == 0.9
