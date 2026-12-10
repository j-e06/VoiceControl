# Lena voice controller

Pipeline: mic -> VAD (microphone.py) -> STT (stt.py) -> intent rules (intent.py)
-> dialogue policy (dialogue.py) -> motion / speech (voice_control_node.py, tts.py)
with a slow worker for Needle (tool_exec.py) and the optional LLM (llm.py).

Run:   ros2 run voice_control voice_control_node --ros-args --params-file config/voice_control.yaml
Test:  python3 -m pytest test        (no ROS, microphone or GPU needed; ROS is stubbed)
Topics: cmd_vel (Twist), voice/transcript (String), voice/response (String, new)

Extending: add a phrase in intent.py (`_CHAT_RULES`) and a variant list in responses.py;
add a robot action by returning a new Intent kind from intent.py, handling it in
dialogue.py `_dispatch`, and executing the resulting Decision field in the node.
Replace the LLM by providing any object with `reply(text, history) -> str`.
