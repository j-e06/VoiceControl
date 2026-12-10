"""Spoken response templates with variation (never the same line twice in a row)."""
from __future__ import annotations

import random

TEMPLATES = {
    'greeting': [
        "Hello! It's nice to hear from you. How can I help?",
        "Hi there! What can I do for you?",
        "Hey! Good to hear you. What are we doing?",
        "Hello! I'm all ears.",
    ],
    'greeting_morning': [
        "Good morning! Ready when you are.",
        "Good morning! What are we doing today?",
        "Morning! How can I help?",
    ],
    'greeting_afternoon': [
        "Good afternoon! How can I help?",
        "Good afternoon! What are we up to?",
    ],
    'greeting_evening': [
        "Good evening! How can I help?",
        "Good evening! What can I do for you?",
    ],
    'how_are_you': [
        "I'm doing great! Ready to help. What are we doing today?",
        "I'm doing well, thanks for asking. How about you?",
        "Doing fine, thank you! What can I do for you?",
        "I'm good! Ears open and ready. How are you?",
    ],
    'what_doing': [
        "I'm here, keeping an eye on things and waiting for your next command.",
        "Just standing by and listening for you.",
        "Waiting for your next command. What do you need?",
        "Not much, just listening. What would you like me to do?",
    ],
    'what_doing_moving': [
        "I'm {phrase} right now.",
        "Right now I'm {phrase}.",
    ],
    'presence': [
        "Yes, I'm here and listening.",
        "I'm here! What do you need?",
        "Right here. I can hear you fine.",
        "Yes, I'm listening.",
    ],
    'attention': ["Yes?", "I'm listening.", "Yes, I'm here.", "Go ahead, I'm listening."],
    'thanks': ["You're welcome!", "Happy to help!", "Anytime!", "No problem at all."],
    'praise': [
        "Thank you, that's kind of you!",
        "Glad I could help!",
        "Thanks, I try my best.",
    ],
    'farewell': [
        "Goodbye! Say my name when you need me.",
        "See you later!",
        "Bye for now!",
        "Take care!",
    ],
    'farewell_night': ["Good night! Sleep well.", "Good night!"],
    'capabilities': [
        "I can move around, respond to your questions, and help you interact with the "
        "environment. Try saying move forward, turn left, or stop.",
        "I can drive forward and backward, turn left or right, and stop right away when "
        "you say stop. I can also blink my LED and chat with you.",
        "I can move when you tell me to, blink my LED, answer simple questions, and keep "
        "you company. Just say my name first.",
    ],
    'identity': [
        "I'm {name}, a robot assistant running on a Raspberry Pi. I can move around and "
        "chat with you.",
        "My name is {name}. I'm your robot assistant.",
    ],
    'creator': ["I was built by my developers, but I don't know much more than that."],
    'can_move': [
        "Yes! I can drive forward and backward and turn left or right. Just tell me which way.",
        "I can. Tell me a direction, like forward or turn left.",
    ],
    'time': ["It's {time}.", "The time is {time}."],
    'date': ["Today is {date}.", "It's {date}."],
    'joke': [
        "Why did the robot go on vacation? It needed to recharge.",
        "I told my battery a joke, but it had no charge to laugh.",
        "Why was the robot so calm? It had nerves of steel.",
        "I would tell you a UDP joke, but you might not get it.",
    ],
    'move_forward': ["Okay, moving forward.", "Sure, heading forward.", "On it, moving forward."],
    'move_backward': ["Okay, moving backward.", "Sure, backing up.", "On it, going backward."],
    'move_left': ["Okay, turning left.", "Sure, turning left.", "Turning left now."],
    'move_right': ["Okay, turning right.", "Sure, turning right.", "Turning right now."],
    'move_timed': ["Okay, {phrase} for {duration}.", "Sure, {phrase} for {duration}."],
    'move_clamped': ["Okay, {phrase} for {duration}. That's the longest I'll go at once."],
    'ack_stop': ["Stopping now.", "Okay, stopped.", "Stopping."],
    'already_stopped': ["I'm already stopped.", "I'm not moving right now."],
    'negated_stop': ["Okay, I won't move.", "Alright, staying put."],
    'ack_led': ["Okay, blinking the LED.", "Sure, blinking the LED now."],
    'tool_failed': ["Sorry, I couldn't do that.", "Sorry, something went wrong with that."],
    'clarify_repeat': [
        "Sorry, I didn't catch that. Could you say it again?",
        "I didn't quite get that. Can you repeat it?",
        "Hmm, could you say that again?",
    ],
    'clarify_direction': ["Which way should I go? Forward, backward, left, or right?"],
    'clarify_turn': ["Should I turn left or right?"],
    'clarify_duration': ["For how long? Tell me a number of seconds."],
    'confirm_move': ["Do you want me to move {direction}?", "Should I go {direction}?"],
    'cancelled': ["Okay, never mind.", "Alright, cancelled."],
    'unsupported_follow': [
        "I can't follow you yet. I can move forward, backward, left and right when you "
        "tell me to."
    ],
    'unsupported_come': [
        "I can't come to you on my own yet, but I can move forward, backward, left or "
        "right if you tell me which way."
    ],
    'unsupported_other': [
        "Sorry, I can't do that yet. I can move around, blink my LED, and chat."
    ],
    'unsupported_measure': [
        "I can only move for a length of time, not a distance or an angle. Try saying, "
        "forward for two seconds."
    ],
    'unknown_question': [
        "I'm not sure about that one. I can chat, answer simple questions about myself, "
        "and move around when you ask."
    ],
    'stale_motion': [
        "Sorry, that took too long to process, so I didn't move. Please say it again."
    ],
}


class Responder:
    """Picks a template, avoiding an immediate repeat of the previous variant."""

    def __init__(self, seed=None):
        self._rng = random.Random(seed)
        self._last = {}

    def say(self, key: str, **fmt) -> str:
        variants = TEMPLATES[key]
        choices = [v for v in variants if v != self._last.get(key)] or variants
        text = self._rng.choice(choices)
        self._last[key] = text
        return text.format(**fmt) if fmt else text
