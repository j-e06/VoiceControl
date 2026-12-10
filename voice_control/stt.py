"""Speech-to-text backends behind one interface.

``whistle``        the engine the project already used (needle.Whistle).
``faster_whisper`` CTranslate2 Whisper (int8, CPU).  Optional dependency.
``auto``           faster_whisper when installed, otherwise whistle.
"""
from __future__ import annotations

import logging
import math
import re
from collections import namedtuple

import numpy as np

Transcript = namedtuple('Transcript', 'text confidence')   # confidence 0..1 or None

# Phrases speech models emit for silence/noise.
_HALLUCINATION = re.compile(
    r"^\s*(?:\[.*\]|\(.*\)|\*.*\*|[\u266a\u266b\s.\-]*|"
    r"(?:thanks|thank you) for watching.*|please subscribe.*|subtitles? by.*|"
    r"captions? by.*|.*amara\.org.*|you|\.+)\s*$", re.IGNORECASE)


def clean_transcript(text: str) -> str:
    text = (text or '').strip()
    return '' if _HALLUCINATION.match(text) else re.sub(r'\s+', ' ', text)


def build_vocabulary(cfg) -> list:
    words = [cfg.wake_word, *cfg.wake_aliases[:2], 'LED', 'GPIO', 'move', 'stop',
             'forward', 'backward', 'left', 'right', 'turn', 'seconds', 'hello',
             'follow me', 'come here']
    if cfg.stt_extra_vocabulary.strip():
        words += [w.strip() for w in cfg.stt_extra_vocabulary.split(',') if w.strip()]
    return words


class WhistleSTT:
    name = 'whistle'

    def __init__(self, cfg, log=None):
        import needle
        self.log = log or logging.getLogger('voice_control.stt')
        self.language = cfg.stt_language
        self.keywords = build_vocabulary(cfg)
        self._whistle = needle.Whistle()

    def transcribe(self, audio) -> Transcript:
        result = self._whistle.transcribe(audio, language=self.language,
                                          keywords=self.keywords)
        return Transcript(str(result.get('text', '')).strip(), None)


class FasterWhisperSTT:
    name = 'faster_whisper'

    def __init__(self, cfg, log=None):
        from faster_whisper import WhisperModel
        self.log = log or logging.getLogger('voice_control.stt')
        self.language = cfg.stt_language
        self.beam_size = cfg.whisper_beam_size
        # Prompt biases decoding towards the wake word and command vocabulary.
        self.prompt = ('Commands for a robot named ' + cfg.wake_word + ': '
                       + ', '.join(build_vocabulary(cfg)) + '.')
        self._model = WhisperModel(cfg.whisper_model, device='cpu',
                                   compute_type=cfg.whisper_compute_type,
                                   cpu_threads=cfg.whisper_threads, num_workers=1)
        self.transcribe(np.zeros(16000, dtype=np.float32))   # warm-up

    def transcribe(self, audio) -> Transcript:
        segments, _ = self._model.transcribe(
            audio, language=self.language, beam_size=self.beam_size, best_of=1,
            temperature=0.0, condition_on_previous_text=False,
            initial_prompt=self.prompt, vad_filter=False, without_timestamps=True,
            no_speech_threshold=0.6, log_prob_threshold=-1.0)
        texts, logprobs = [], []
        for seg in segments:
            if seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0:
                continue
            texts.append(seg.text.strip())
            logprobs.append(seg.avg_logprob)
        if not texts:
            return Transcript('', None)
        return Transcript(' '.join(texts).strip(),
                          math.exp(sum(logprobs) / len(logprobs)))


def create_stt(cfg, log=None):
    log = log or logging.getLogger('voice_control.stt')
    order = {'auto': ['faster_whisper', 'whistle'], 'faster_whisper': ['faster_whisper'],
             'whistle': ['whistle']}[cfg.stt_backend]
    classes = {'faster_whisper': FasterWhisperSTT, 'whistle': WhistleSTT}
    errors = []
    for name in order:
        try:
            stt = classes[name](cfg, log)
            log.info(f'Speech recognition backend: {name}')
            return stt
        except Exception as error:      # missing package, bad model, ...
            errors.append(f'{name}: {error}')
            log.warning(f'STT backend {name} unavailable: {error}')
    raise RuntimeError('no speech recognition backend could be loaded (' +
                       '; '.join(errors) + ')')
