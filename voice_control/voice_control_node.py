"""ROS 2 voice controller.

Pipeline
    microphone thread (VAD) -> STT thread -> DialogueManager (fast rules)
        -> motion / stop / speech immediately
        -> slow worker thread (Needle planner, LLM, blocking tools) when needed
    TTS runs in its own threads; ROS callbacks never block.

Topics (unchanged): publishes ``cmd_vel`` (Twist) and ``voice/transcript``
(String).  Added: ``voice/response`` (String) with everything Lena says.
"""
import math
import queue
import threading
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String

from .config import load_config
from .dialogue import DialogueManager
from .stt import clean_transcript


class VoiceControlNode(Node):

    def __init__(self, *, start_workers=True, tts=None):
        super().__init__('voice_control')
        self.cfg = load_config(self)
        cfg = self.cfg

        self.direction_speeds = {
            'forward': (cfg.linear_speed, 0.0),
            'backward': (-cfg.linear_speed, 0.0),
            'left': (0.0, cfg.angular_speed),
            'right': (0.0, -cfg.angular_speed),
            'stop': (0.0, 0.0),
        }
        self.pub_cmd = self.create_publisher(Twist, 'cmd_vel', 10)
        self.pub_transcript = self.create_publisher(String, 'voice/transcript', 10)
        self.pub_response = self.create_publisher(String, 'voice/response', 10)

        self.stop_event = threading.Event()
        self.utterance_queue = queue.Queue(maxsize=4)
        self.slow_queue = queue.Queue(maxsize=4)

        # Motion state: written from worker threads, read by the ROS timer.
        self._motion_lock = threading.Lock()
        self._motion_end = None
        self._motion_dir = None

        self.dialogue = DialogueManager(cfg, log=self.get_logger())
        self.dialogue.motion_state = self.current_motion
        self.tool_executor = None
        self.tts = tts if tts is not None else self._create_tts()

        self.timer = self.create_timer(0.05, self.control_callback)
        self.health_timer = self.create_timer(2.0, self.health_callback)

        self._targets = {'voice-microphone': self._mic_loop,
                         'voice-stt': self._stt_loop,
                         'voice-worker': self._worker_loop}
        self._threads, self._restarts = {}, {}
        if start_workers:
            for name in self._targets:
                self._spawn(name)
        self.get_logger().info(
            f'Voice control started. Say "{cfg.wake_word}" then a command or question. '
            'Publishing motion commands to cmd_vel.')

    # ------------------------------------------------------------ lifecycle
    def _spawn(self, name):
        thread = threading.Thread(target=self._targets[name], name=name, daemon=True)
        self._threads[name] = thread
        thread.start()

    def health_callback(self):
        if self.stop_event.is_set():
            return
        for name, thread in list(self._threads.items()):
            if thread.is_alive():
                continue
            count = self._restarts.get(name, 0)
            if count >= 5:
                continue
            self._restarts[name] = count + 1
            self.get_logger().error(f'Thread {name} died; restarting ({count + 1}/5)')
            self._spawn(name)

    def _create_tts(self):
        cfg = self.cfg
        if not cfg.tts_enabled:
            return None
        try:
            from pathlib import Path

            from .tts import TTSEngine
            model = cfg.tts_model
            if not model:
                from ament_index_python.packages import get_package_share_directory
                model = str(Path(get_package_share_directory('voice_control')) /
                            'models' / 'piper' / 'en_US-arctic-medium.onnx')
            return TTSEngine(
                model_path=model, volume=cfg.tts_volume, length_scale=cfg.tts_length_scale,
                noise_scale=cfg.tts_noise_scale, noise_w_scale=cfg.tts_noise_w_scale,
                player=cfg.tts_player, device=cfg.tts_device,
                holdoff=cfg.tts_holdoff_seconds, log=self.get_logger()).start()
        except Exception as error:
            self.get_logger().error(f'Text-to-speech disabled: {error}')
            return None

    def speaking(self):
        return bool(self.tts and self.tts.is_active())

    # -------------------------------------------------------- audio threads
    def queue_utterance(self, audio, meta):
        if self.stop_event.is_set():
            return
        item = (audio, meta, time.monotonic())
        while True:
            try:
                self.utterance_queue.put_nowait(item)
                return
            except queue.Full:                       # keep the newest speech
                try:
                    self.utterance_queue.get_nowait()
                    self.get_logger().warning('Recognition queue full; dropped oldest')
                except queue.Empty:
                    pass

    def _mic_loop(self):
        cfg, listener, backoff = self.cfg, None, 1.0
        while not self.stop_event.is_set():
            try:
                if listener is None:
                    from .microphone import Listener
                    listener = Listener(
                        on_utterance=self.queue_utterance, stop_event=self.stop_event,
                        device=None if cfg.microphone_device < 0 else cfg.microphone_device,
                        log=self.get_logger(), threshold=cfg.vad_threshold,
                        silence_ms=cfg.vad_silence_ms, speech_pad_ms=cfg.vad_speech_pad_ms,
                        min_speech_ms=cfg.min_speech_ms, preroll_ms=cfg.preroll_ms,
                        max_seconds=cfg.max_utterance_seconds, min_rms=cfg.min_utterance_rms,
                        tts_active=self.speaking)
                listener.run()
                backoff = 1.0
            except Exception as error:
                if self.stop_event.is_set():
                    break
                self.get_logger().error(f'Microphone/VAD failed: {error}; retry in {backoff:.0f}s')
                self.stop_event.wait(backoff)
                backoff = min(backoff * 2, 15.0)

    def _stt_loop(self):
        from .stt import create_stt
        stt, backoff = None, 2.0
        while stt is None and not self.stop_event.is_set():
            try:
                stt = create_stt(self.cfg, self.get_logger())
            except Exception as error:
                self.get_logger().error(f'Speech recognition init failed: {error}')
                self.stop_event.wait(backoff)
                backoff = min(backoff * 2, 30.0)

        while not self.stop_event.is_set():
            try:
                audio, meta, queued_at = self.utterance_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                if time.monotonic() - queued_at > self.cfg.max_utterance_age_seconds:
                    self.get_logger().warning('Dropping stale utterance')
                    continue
                during_tts = meta.get('during_tts', False)
                if during_tts and (not self.cfg.barge_in_stop
                                   or meta.get('duration', 0) > self.cfg.barge_in_max_seconds):
                    continue                          # robot's own voice / echo
                result = stt.transcribe(audio)
                text = clean_transcript(result.text)
                if not text or self.stop_event.is_set():
                    continue
                self.get_logger().info(f'Heard: {text}')
                if not during_tts:
                    self.publish_transcript(text)
                self.handle_transcript(text, queued_at, during_tts=during_tts,
                                       confidence=result.confidence)
            except Exception as error:
                self.get_logger().error(f'Speech processing failed: {error}')

    def _worker_loop(self):
        """Slow work: Needle model load, LLM calls, blocking tools (LED)."""
        try:
            from .tool_exec import ToolExecutor
            self.tool_executor = ToolExecutor(
                move_handler=self.queue_move, log=self.get_logger(),
                use_needle=self.cfg.needle_enabled)
            if self.tool_executor.has_planner:
                self.dialogue.planner = self.tool_executor
        except Exception as error:
            self.get_logger().error(f'Tool executor init failed: {error}')
        try:
            from .llm import create_chat_backend
            self.dialogue.llm = create_chat_backend(self.cfg, self.get_logger())
        except Exception as error:
            self.get_logger().error(f'LLM init failed: {error}')

        while not self.stop_event.is_set():
            try:
                decision = self.slow_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                if time.monotonic() - decision.heard_at > self.cfg.max_utterance_age_seconds:
                    self.get_logger().warning('Dropping stale deferred request')
                    continue
                self.run_deferred(decision)
            except Exception as error:
                self.get_logger().error(f'Deferred request failed: {error}')

    # ------------------------------------------------------------ decisions
    def handle_transcript(self, text, heard_at, *, during_tts=False, confidence=None):
        decision = self.dialogue.handle(text, heard_at, during_tts=during_tts,
                                        confidence=confidence)
        if decision.reason:
            self.get_logger().debug(f'Ignored "{text}": {decision.reason}')
        self.apply_decision(decision)
        return decision

    def apply_decision(self, decision):
        if decision.stop:
            self.stop_motion()                        # zero Twist first, speech second
            if self.tts:
                self.tts.interrupt()
        elif decision.quiet and self.tts:
            self.tts.interrupt()
        if decision.motion:
            self.begin_motion(*decision.motion)
        if decision.say:
            self.say(decision.say)
        if decision.deferred:
            try:
                self.slow_queue.put_nowait(decision)
            except queue.Full:
                self.get_logger().warning('Worker queue full; dropping request')

    def run_deferred(self, decision):
        if decision.deferred == 'tool':
            name, args = decision.tool
            try:
                if self.tool_executor is None:
                    raise RuntimeError('tools unavailable')
                result = self.tool_executor.execute(name, args)
                self.get_logger().info(f'Tool {name} -> {result}')
            except Exception as error:
                self.get_logger().error(f'Tool {name} failed: {error}')
                self.say(self.dialogue.phrase('tool_failed'))
        elif decision.deferred == 'resolve':
            self.apply_decision(self.dialogue.resolve(decision))

    def say(self, text):
        message = String()
        message.data = text
        self.pub_response.publish(message)
        self.get_logger().info(f'Say: {text}')
        if self.tts:
            self.tts.speak(text, on_done=self._speech_done)

    def _speech_done(self, completed):
        self.dialogue.arm()          # follow-up window starts when speech ends

    def publish_transcript(self, text):
        message = String()
        message.data = text
        self.pub_transcript.publish(message)

    # --------------------------------------------------------------- motion
    def current_motion(self):
        with self._motion_lock:
            return self._motion_dir if self._motion_end is not None else None

    def queue_move(self, direction: str, mvtime: float = 1.0):
        """Tool handler (kept for compatibility); starts motion immediately."""
        direction = str(direction).lower().strip()
        if direction not in self.direction_speeds:
            return {'error': f'Invalid direction: {direction}'}
        try:
            duration = float(mvtime)
        except (TypeError, ValueError):
            return {'error': 'Invalid movement duration'}
        if not math.isfinite(duration) or duration < 0:
            return {'error': 'Movement duration must be finite and non-negative'}
        duration = min(duration, self.cfg.max_motion_seconds)
        self.begin_motion(direction, duration)
        return {'queued': True, 'direction': direction, 'seconds': duration}

    def begin_motion(self, direction, duration):
        if direction == 'stop' or duration <= 0:
            self.stop_motion()
            return
        linear, angular = self.direction_speeds[direction]
        with self._motion_lock:
            self._motion_dir = direction
            self._motion_end = time.monotonic() + duration
            self.publish_twist(linear, angular)
        self.get_logger().info(f'Moving {direction} for {duration:.2f}s')

    def stop_motion(self):
        with self._motion_lock:
            was_moving = self._motion_end is not None
            self._motion_end = None
            self._motion_dir = None
            self.publish_twist(0.0, 0.0)
        if was_moving:
            self.get_logger().info('Voice movement stopped')

    def control_callback(self):
        with self._motion_lock:
            if self._motion_end is None:
                return
            if time.monotonic() >= self._motion_end:
                self._motion_end = None
                self._motion_dir = None
                self.publish_twist(0.0, 0.0)
            else:
                self.publish_twist(*self.direction_speeds[self._motion_dir])

    def publish_twist(self, linear, angular):
        msg = Twist()
        msg.linear.x = float(linear)
        msg.angular.z = float(angular)
        self.pub_cmd.publish(msg)

    def destroy_node(self):
        self.stop_event.set()
        try:
            self.stop_motion()
        except Exception as error:
            self.get_logger().error(f'Failed to publish final stop: {error}')
        if self.tts:
            self.tts.shutdown()
        for thread in self._threads.values():
            thread.join(timeout=1.0)
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = VoiceControlNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
