"""Piper text-to-speech with a single playback queue.

* The voice is loaded once (in a worker thread), not per sentence.
* Text is split into sentences; sentence N+1 is synthesised while N plays, so
  long replies start quickly and are never cut off.
* One playback thread => replies can never overlap.
* ``interrupt()`` stops playback immediately (used for STOP / "be quiet").
* ``is_active()`` is True while speaking and for a short hold-off afterwards,
  so the microphone pipeline can ignore the robot's own voice and echo.
"""
from __future__ import annotations

import io
import logging
import queue
import re
import shlex
import subprocess
import threading
import time
import wave


def clean_text(text: str, max_chars: int = 1200) -> str:
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'[*_`#>~|]+', ' ', text)
    text = re.sub(r'[^\x20-\x7E\u00C0-\u024F]', ' ', text)     # emoji etc.
    return re.sub(r'\s+', ' ', text).strip()[:max_chars]


def split_sentences(text: str, max_len: int = 240) -> list:
    out = []
    for sentence in re.split(r'(?<=[.!?])\s+', text):
        sentence = sentence.strip()
        while len(sentence) > max_len:
            cut = sentence.rfind(',', 0, max_len)
            cut = cut if cut > 40 else sentence.rfind(' ', 0, max_len)
            cut = cut if cut > 0 else max_len
            out.append(sentence[:cut + 1].strip())
            sentence = sentence[cut + 1:].strip()
        if sentence:
            out.append(sentence)
    return out


class _Utterance:
    __slots__ = ('sentences', 'on_done', 'cancelled', 'done')

    def __init__(self, sentences, on_done):
        self.sentences, self.on_done = sentences, on_done
        self.cancelled = self.done = False


class TTSEngine:
    def __init__(self, model_path='', volume=3.0, length_scale=1.0, noise_scale=1.0,
                 noise_w_scale=1.0, player='aplay -q', device='', holdoff=0.4,
                 max_chars=1200, log=None, synth=None, play=None, clock=time.monotonic):
        self.model_path, self.volume = str(model_path), volume
        self.length_scale, self.noise_scale = length_scale, noise_scale
        self.noise_w_scale = noise_w_scale
        self.player, self.device = player, device
        self.holdoff, self.max_chars = holdoff, max_chars
        self.log = log or logging.getLogger('voice_control.tts')
        self._clock = clock
        self._synth = synth             # callable(text) -> WAV bytes (tests inject)
        self._play = play or self._play_aplay   # callable(wav, aborted) -> bool
        self.available = synth is not None
        self._lock = threading.Lock()
        self._live = set()
        self._last_end = -1e9
        self._proc = None
        self._stop = threading.Event()
        self._requests = queue.Queue()
        self._chunks = queue.Queue(maxsize=2)
        self._threads = []

    # ----------------------------------------------------------- public API
    def start(self):
        for name, target in (('tts-synth', self._synth_loop), ('tts-play', self._play_loop)):
            thread = threading.Thread(target=target, name=name, daemon=True)
            thread.start()
            self._threads.append(thread)
        return self

    def speak(self, text, on_done=None, interrupt=False) -> bool:
        sentences = split_sentences(clean_text(text, self.max_chars))
        if not sentences or self._stop.is_set():
            return False
        if interrupt:
            self.interrupt()
        utt = _Utterance(sentences, on_done)
        with self._lock:
            self._live.add(utt)
        self._requests.put(utt)
        return True

    def interrupt(self):
        with self._lock:
            live = list(self._live)
            for utt in live:
                utt.cancelled = True
        self._abort_playback()
        for utt in live:
            self._finish(utt, False)

    def is_active(self) -> bool:
        with self._lock:
            return bool(self._live) or (self._clock() - self._last_end) < self.holdoff

    def wait_idle(self, timeout=10.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self._lock:
                if not self._live:
                    return True
            time.sleep(0.01)
        return False

    def shutdown(self):
        self._stop.set()
        self.interrupt()
        for thread in self._threads:
            thread.join(timeout=1.0)

    # ------------------------------------------------------------- internals
    def _finish(self, utt, completed):
        with self._lock:
            if utt.done:
                return
            utt.done = True
            self._live.discard(utt)
            self._last_end = self._clock()
        if utt.on_done:
            try:
                utt.on_done(completed)
            except Exception as error:
                self.log.error(f'TTS completion callback failed: {error}')

    def _load_piper(self):
        from pathlib import Path
        from piper import PiperVoice
        if not Path(self.model_path).is_file():
            raise FileNotFoundError(f'Piper model not found: {self.model_path}')
        voice = PiperVoice.load(self.model_path)
        try:
            from piper import SynthesisConfig
            config = SynthesisConfig(volume=self.volume, length_scale=self.length_scale,
                                     noise_scale=self.noise_scale,
                                     noise_w_scale=self.noise_w_scale)
        except ImportError:        # older piper-tts without SynthesisConfig
            config = None

        def synth(text):
            buf = io.BytesIO()
            with wave.open(buf, 'wb') as wav_file:
                if config is not None:
                    voice.synthesize_wav(text, wav_file, syn_config=config)
                else:
                    voice.synthesize(text, wav_file)
            return buf.getvalue()
        return synth

    def _synth_loop(self):
        if self._synth is None:
            try:
                self._synth = self._load_piper()
                self.available = True
                self.log.info('Piper voice loaded')
            except Exception as error:
                self.log.error(f'Text-to-speech unavailable: {error}')
        while not self._stop.is_set():
            try:
                utt = self._requests.get(timeout=0.2)
            except queue.Empty:
                continue
            if self._synth is None:
                utt.cancelled = True
                self._finish(utt, False)
                continue
            last_index = len(utt.sentences) - 1
            for i, sentence in enumerate(utt.sentences):
                if utt.cancelled or self._stop.is_set():
                    break
                try:
                    wav = self._synth(sentence)
                except Exception as error:
                    self.log.error(f'TTS synthesis failed: {error}')
                    utt.cancelled = True
                    break
                while not (utt.cancelled or self._stop.is_set()):
                    try:
                        self._chunks.put((utt, wav, i == last_index), timeout=0.1)
                        break
                    except queue.Full:
                        continue
            if utt.cancelled:
                self._finish(utt, False)

    def _play_loop(self):
        while not self._stop.is_set():
            try:
                utt, wav, last = self._chunks.get(timeout=0.2)
            except queue.Empty:
                continue
            if utt.cancelled:
                continue
            try:
                ok = self._play(wav, lambda u=utt: u.cancelled or self._stop.is_set())
            except Exception as error:
                self.log.error(f'TTS playback failed: {error}')
                ok = False
            if not ok:
                utt.cancelled = True
                self._finish(utt, False)
            elif last:
                self._finish(utt, True)

    def _play_aplay(self, wav: bytes, aborted) -> bool:
        cmd = shlex.split(self.player)
        if self.device:
            cmd += ['-D', self.device]
        cmd.append('-')
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        with self._lock:
            self._proc = proc
        try:
            try:
                proc.stdin.write(wav)
                proc.stdin.close()
            except (BrokenPipeError, OSError):
                pass
            while proc.poll() is None:
                if aborted():
                    proc.terminate()
                    break
                time.sleep(0.02)
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        finally:
            with self._lock:
                self._proc = None
        return proc.returncode == 0 and not aborted()

    def _abort_playback(self):
        with self._lock:
            proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
