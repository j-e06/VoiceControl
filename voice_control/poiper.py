"""Backward-compatible shim: use ``tts.TTSEngine`` for new code."""
_engine = None


def play_sound(instruction: str):
    """Speak ``instruction`` and block until playback has finished."""
    global _engine
    from pathlib import Path

    from ament_index_python.packages import get_package_share_directory

    from .tts import TTSEngine
    if _engine is None:
        model = (Path(get_package_share_directory('voice_control')) / 'models' /
                 'piper' / 'en_US-arctic-medium.onnx')
        _engine = TTSEngine(model_path=model).start()
    _engine.speak(instruction)
    _engine.wait_idle(60.0)
