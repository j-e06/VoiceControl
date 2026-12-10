"""Central configuration for the voice controller.

Every field of :class:`VoiceConfig` is declared as a ROS 2 parameter with the
same name, so any value can be overridden from a YAML file or the command line.
"""
from __future__ import annotations

from dataclasses import MISSING, dataclass, field, fields


@dataclass
class VoiceConfig:
    # --- wake word / conversation window -----------------------------------
    wake_word: str = 'Lena'
    # Common mis-transcriptions of the wake word.
    wake_aliases: list = field(
        default_factory=lambda: ['lina', 'leena', 'lenna', 'lana', 'laina', 'elena'])
    require_wake_word: bool = True
    # After the robot interacts, follow-ups without the wake word are accepted
    # for this many seconds (previously "command_timeout").
    command_timeout: float = 7.0
    history_turns: int = 4

    # --- motion ------------------------------------------------------------
    max_motion_seconds: float = 15.0
    default_motion_seconds: float = 1.0
    linear_speed: float = 0.075
    angular_speed: float = 0.4
    # Motion commands older than this when they are about to run are dropped.
    motion_max_age_seconds: float = 6.0
    dedupe_window_seconds: float = 1.2
    max_utterance_age_seconds: float = 15.0
    led_pin: int = 14

    # --- microphone / VAD --------------------------------------------------
    microphone_device: int = -1
    vad_threshold: float = 0.5
    vad_silence_ms: int = 800
    vad_speech_pad_ms: int = 150
    min_speech_ms: int = 250
    preroll_ms: int = 500
    max_utterance_seconds: float = 29.0
    min_utterance_rms: float = 0.004

    # --- speech to text ----------------------------------------------------
    # 'auto' = faster-whisper if installed, otherwise the existing Whistle.
    stt_backend: str = 'auto'
    stt_language: str = 'en'
    stt_min_confidence: float = 0.35
    whisper_model: str = 'base.en'
    whisper_compute_type: str = 'int8'
    whisper_threads: int = 3
    whisper_beam_size: int = 1
    stt_extra_vocabulary: str = ''
    # Accept short speech while the robot is talking, but only as STOP.
    barge_in_stop: bool = True
    barge_in_max_seconds: float = 2.5

    # --- text to speech ----------------------------------------------------
    tts_enabled: bool = True
    tts_model: str = ''           # empty = <share>/models/piper/en_US-arctic-medium.onnx
    tts_volume: float = 3.0
    tts_length_scale: float = 1.0  # >1 slower, <1 faster
    tts_noise_scale: float = 1.0
    tts_noise_w_scale: float = 1.0
    tts_player: str = 'aplay -q'   # must read a WAV stream from stdin ('-')
    tts_device: str = ''           # ALSA device for aplay -D, empty = default
    tts_holdoff_seconds: float = 0.4

    # --- local function-calling model (Needle) -----------------------------
    needle_enabled: bool = True
    needle_min_confidence: float = 0.5

    # --- optional cloud / local LLM for open conversation ------------------
    llm_enabled: bool = False
    llm_base_url: str = 'https://api.openai.com/v1'
    llm_model: str = 'gpt-4o-mini'
    llm_api_key_env: str = 'OPENAI_API_KEY'
    llm_timeout: float = 6.0
    llm_max_tokens: int = 120

    def validate(self):
        if not self.wake_word.strip():
            raise ValueError('wake_word must not be empty')
        positive = ('command_timeout', 'max_motion_seconds', 'default_motion_seconds',
                    'max_utterance_age_seconds', 'motion_max_age_seconds',
                    'linear_speed', 'angular_speed', 'max_utterance_seconds',
                    'llm_timeout', 'barge_in_max_seconds')
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive')
        if not 0.0 < self.vad_threshold < 1.0:
            raise ValueError('vad_threshold must be between 0 and 1')
        if self.max_utterance_seconds > 30:
            raise ValueError('max_utterance_seconds must be <= 30')
        if self.stt_backend not in ('auto', 'whistle', 'faster_whisper'):
            raise ValueError("stt_backend must be 'auto', 'whistle' or 'faster_whisper'")


def _default_of(f):
    return f.default if f.default is not MISSING else f.default_factory()


def _coerce(value, default):
    if isinstance(default, bool):
        return bool(value)
    if isinstance(default, int):
        return int(value)
    if isinstance(default, float):
        return float(value)
    if isinstance(default, str):
        return str(value)
    if isinstance(default, list):
        return [str(v) for v in value]
    return value


def load_config(node) -> VoiceConfig:
    """Declare every field as a ROS parameter and build the config."""
    try:  # dynamic typing lets YAML give `7` for a double parameter
        from rcl_interfaces.msg import ParameterDescriptor
        descriptor = ParameterDescriptor(dynamic_typing=True)
    except Exception:  # older distros
        descriptor = None

    values = {}
    for f in fields(VoiceConfig):
        default = _default_of(f)
        if descriptor is not None:
            node.declare_parameter(f.name, default, descriptor)
        else:
            node.declare_parameter(f.name, default)
        values[f.name] = _coerce(node.get_parameter(f.name).value, default)
    cfg = VoiceConfig(**values)
    cfg.validate()
    return cfg
