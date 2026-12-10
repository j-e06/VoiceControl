"""Microphone capture + Silero VAD -> complete utterances.

Improvements over the original
  * utterances that hit the length limit are flushed instead of discarded
  * configurable VAD threshold / silence / padding / pre-roll
  * very short and very quiet "utterances" (clicks, hiss) are rejected
  * DC/rumble removal and gain normalisation before STT
  * utterances are tagged with whether the robot was speaking meanwhile
  * dropped-audio and stalled-stream detection
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque

import numpy as np

SAMPLE_RATE = 16000
CHUNK = 512                       # 32 ms, required by Silero VAD at 16 kHz


def preprocess(audio, target_peak=0.7, max_gain=8.0, highpass_samples=200):
    """Remove DC/low rumble (moving-average high-pass) and lift quiet speech."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        return audio
    if audio.size > highpass_samples * 2:
        kernel = np.full(highpass_samples, 1.0 / highpass_samples, dtype=np.float32)
        audio = audio - np.convolve(audio, kernel, mode='same')
    else:
        audio = audio - audio.mean()
    peak = float(np.max(np.abs(audio)))
    if peak > 1e-4:
        gain = min(target_peak / peak, max_gain)
        if gain > 1.0:             # never attenuate
            audio = audio * gain
    return np.clip(audio, -1.0, 1.0).astype(np.float32)


class Listener:
    def __init__(self, on_utterance, stop_event: threading.Event, device=None, log=None,
                 *, threshold=0.5, silence_ms=800, speech_pad_ms=150, min_speech_ms=250,
                 preroll_ms=500, max_seconds=29.0, min_rms=0.004, tts_active=None,
                 vad=None):
        self.on_utterance = on_utterance
        self.stop_event = stop_event
        self.device = device
        self.log = log or logging.getLogger('voice_control.microphone')
        self.min_speech_s = min_speech_ms / 1000.0
        self.max_seconds = max_seconds
        self.min_rms = min_rms
        self.tts_active = tts_active or (lambda: False)

        self.audio_queue = queue.Queue(maxsize=128)
        self.pre_roll = deque(maxlen=max(1, int(preroll_ms * SAMPLE_RATE / 1000 / CHUNK)))
        self.recording = False
        self.frames = []
        self.overlap_tts = False
        self.dropped_blocks = 0
        self.stream_errors = 0

        if vad is not None:                 # injected (tests)
            self.vad, self._wrap = vad, (lambda x: x)
        else:
            import torch
            from silero_vad import VADIterator, load_silero_vad
            torch.set_num_threads(1)
            self.vad = VADIterator(load_silero_vad(), threshold=threshold,
                                   sampling_rate=SAMPLE_RATE,
                                   min_silence_duration_ms=silence_ms,
                                   speech_pad_ms=speech_pad_ms)
            self._wrap = torch.from_numpy

    # ------------------------------------------------------------- capture
    def audio_callback(self, indata, frames, time_info, status):
        if self.stop_event.is_set():
            return
        if status:
            self.stream_errors += 1
        try:
            self.audio_queue.put_nowait(indata[:, 0].copy())
        except queue.Full:
            self.dropped_blocks += 1     # processing too slow; logged in run()

    def _reset(self):
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break
        self.recording, self.frames, self.overlap_tts = False, [], False
        self.pre_roll.clear()
        if hasattr(self.vad, 'reset_states'):
            self.vad.reset_states()

    def run(self):
        import sounddevice as sd
        self._reset()
        self.log.info('Listening for speech...')
        last_audio = last_report = time.monotonic()
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='float32',
                            blocksize=CHUNK, device=self.device,
                            callback=self.audio_callback):
            while not self.stop_event.is_set():
                try:
                    chunk = self.audio_queue.get(timeout=0.2)
                except queue.Empty:
                    if time.monotonic() - last_audio > 5.0:
                        raise RuntimeError('no audio from microphone for 5 s')
                    continue
                last_audio = time.monotonic()
                self.process_chunk(chunk)
                if last_audio - last_report > 30 and (self.dropped_blocks or self.stream_errors):
                    self.log.warning(f'Audio issues: {self.dropped_blocks} dropped blocks, '
                                     f'{self.stream_errors} stream warnings')
                    last_report = last_audio

    # ---------------------------------------------------------- processing
    def process_chunk(self, chunk):
        speaking = self.tts_active()
        event = self.vad(self._wrap(chunk))

        if not self.recording:
            if event and 'start' in event:
                self.recording = True
                self.frames = list(self.pre_roll) + [chunk]
                self.overlap_tts = speaking
        else:
            self.frames.append(chunk)
            self.overlap_tts = self.overlap_tts or speaking
            if event and 'end' in event:
                self._finish()
            elif len(self.frames) * CHUNK > self.max_seconds * SAMPLE_RATE:
                self.log.info('Recording limit reached; flushing utterance')
                self._finish()
                if hasattr(self.vad, 'reset_states'):
                    self.vad.reset_states()
        self.pre_roll.append(chunk)

    def _finish(self):
        audio = np.concatenate(self.frames)
        overlap = self.overlap_tts
        self.recording, self.frames, self.overlap_tts = False, [], False
        duration = len(audio) / SAMPLE_RATE
        rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
        if duration < self.min_speech_s:
            self.log.debug(f'Ignoring {duration:.2f}s blip')
            return
        if rms < self.min_rms:
            self.log.debug(f'Ignoring too-quiet audio (rms {rms:.4f})')
            return
        self.on_utterance(preprocess(audio), {
            'during_tts': overlap, 'duration': duration, 'rms': rms})
