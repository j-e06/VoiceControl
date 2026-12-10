import threading
import time

import numpy as np
from voice_control.microphone import CHUNK, SAMPLE_RATE, Listener, preprocess
from voice_control.tts import TTSEngine, clean_text, split_sentences


class Player:
    def __init__(self, duration=0.05):
        self.active, self.max_active, self.played, self.duration = 0, 0, [], duration
        self.lock = threading.Lock()

    def __call__(self, wav, aborted):
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        end = time.monotonic() + self.duration
        ok = True
        while time.monotonic() < end:
            if aborted():
                ok = False
                break
            time.sleep(0.005)
        with self.lock:
            self.active -= 1
        if ok:
            self.played.append(wav)
        return ok


def engine(**kw):
    p = Player(kw.pop('duration', 0.05))
    e = TTSEngine(synth=lambda t: t.encode(), play=p, holdoff=kw.pop('holdoff', 0.1), **kw)
    return e.start(), p


def test_split_and_clean():
    assert clean_text('Hello **world** 😀 http://x.y/z ok') == 'Hello world ok'
    long = 'word, ' * 100
    parts = split_sentences(long)
    assert len(parts) > 1 and all(len(p) <= 241 for p in parts)
    assert split_sentences('One. Two! Three?') == ['One.', 'Two!', 'Three?']


def test_long_reply_plays_fully_in_order():
    e, p = engine()
    done = []
    text = ' '.join(f'Sentence number {i}.' for i in range(6))
    e.speak(text, on_done=done.append)
    assert e.wait_idle(5)
    assert [w.decode() for w in p.played] == [f'Sentence number {i}.' for i in range(6)]
    assert done == [True]
    e.shutdown()


def test_no_overlapping_playback():
    e, p = engine()
    for i in range(5):
        e.speak(f'Reply {i}. And more.')
    assert e.wait_idle(5)
    assert p.max_active == 1 and len(p.played) == 10
    e.shutdown()


def test_interrupt_stops_and_reports():
    e, p = engine(duration=0.5)
    done = []
    e.speak('First sentence. Second sentence. Third sentence.', on_done=done.append)
    time.sleep(0.15)
    assert e.is_active()
    e.interrupt()
    assert done == [False]
    assert e.wait_idle(1)
    time.sleep(0.3)
    assert len(p.played) == 0
    e.shutdown()


def test_active_holdoff_after_speech():
    e, p = engine(holdoff=0.3)
    e.speak('Hi.')
    assert e.wait_idle(2)
    assert e.is_active()
    time.sleep(0.4)
    assert not e.is_active()
    e.shutdown()


def test_synth_failure_does_not_hang():
    p = Player()
    def boom(t):
        raise RuntimeError('x')
    e = TTSEngine(synth=boom, play=p).start()
    done = []
    e.speak('Hello.', on_done=done.append)
    assert e.wait_idle(2) and done == [False]
    e.shutdown()


def test_missing_model_degrades(tmp_path):
    e = TTSEngine(model_path=str(tmp_path / 'nope.onnx')).start()
    done = []
    e.speak('Hello.', on_done=done.append)
    assert e.wait_idle(3) and done == [False] and not e.available
    e.shutdown()


# ------------------------------------------------------------------ mic
def test_preprocess_dc_and_gain():
    t = np.arange(16000) / 16000
    quiet = (0.05 * np.sin(2 * np.pi * 440 * t) + 0.2).astype(np.float32)
    out = preprocess(quiet)
    assert abs(out.mean()) < 0.01
    assert 0.5 < np.abs(out).max() <= 1.0
    loud = np.full(8000, 0.9, np.float32) * np.sign(np.sin(np.arange(8000)))
    assert np.abs(preprocess(loud)).max() <= 1.0
    assert preprocess(np.array([], np.float32)).size == 0


class FakeVAD:
    """Emits start when a chunk's first sample is 1.0 and end when it is -1.0."""
    def __call__(self, chunk):
        if chunk[0] == 1.0:
            return {'start': 0}
        if chunk[0] == -1.0:
            return {'end': 0}
        return None


def chunk(marker=0.0, level=0.1):
    c = np.full(CHUNK, level, np.float32)
    c[0] = marker
    return c


def make_listener(**kw):
    got = []
    l = Listener(lambda a, m: got.append((a, m)), threading.Event(), vad=FakeVAD(),
                 min_rms=0.004, **kw)
    return l, got


def feed(l, chunks):
    for c in chunks:
        l.process_chunk(c)


def test_utterance_captured_with_preroll():
    l, got = make_listener(preroll_ms=96)
    feed(l, [chunk() for _ in range(5)] + [chunk(1.0)] + [chunk() for _ in range(20)] + [chunk(-1.0)])
    assert len(got) == 1
    audio, meta = got[0]
    assert len(audio) == (3 + 1 + 20 + 1) * CHUNK          # 3 pre-roll chunks
    assert meta['during_tts'] is False


def test_short_blip_and_quiet_rejected():
    l, got = make_listener()
    feed(l, [chunk(1.0)] + [chunk() for _ in range(2)] + [chunk(-1.0)])
    assert got == []
    l, got = make_listener()
    l.min_rms = 0.05            # the marker sample itself contributes ~0.013 rms
    feed(l, [chunk(1.0, 0.0001)] + [chunk(0, 0.0001) for _ in range(20)] + [chunk(-1.0, 0.0001)])
    assert got == []


def test_max_length_is_flushed_not_discarded():
    l, got = make_listener(max_seconds=1.0)
    feed(l, [chunk(1.0)] + [chunk() for _ in range(60)])
    assert len(got) == 1
    assert len(got[0][0]) >= SAMPLE_RATE


def test_tts_overlap_flag():
    speaking = {'v': False}
    got = []
    l = Listener(lambda a, m: got.append(m), threading.Event(), vad=FakeVAD(),
                 tts_active=lambda: speaking['v'])
    feed(l, [chunk(1.0)] + [chunk() for _ in range(10)])
    speaking['v'] = True
    feed(l, [chunk()])
    speaking['v'] = False
    feed(l, [chunk(-1.0)])
    assert got and got[0]['during_tts'] is True
