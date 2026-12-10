"""Optional chat backend for open-ended conversation.

Talks to any OpenAI-compatible ``/chat/completions`` endpoint (OpenAI, a local
llama.cpp / Ollama server, ...) using only the standard library.  It returns
text only: it has no access to robot actions, so it can never cause movement.
A circuit breaker stops repeated slow failures from stalling the robot.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.request

SYSTEM_PROMPT = (
    "You are {name}, a small friendly robot assistant running on a Raspberry Pi 5. "
    "Your replies are spoken aloud: answer in one or two short plain sentences, no "
    "markdown, no lists, no emoji. You cannot see. You never move on your own and you "
    "must never claim to have moved or done a physical action; movement is handled by "
    "separate commands such as 'move forward', 'turn left' or 'stop'. If the user "
    "wants you to move, tell them to say one of those commands. If you do not know "
    "something, say so briefly."
)


class LLMError(Exception):
    pass


class OpenAICompatChat:
    def __init__(self, base_url, model, api_key='', timeout=6.0, max_tokens=120,
                 name='Lena', log=None, failure_limit=3, cooldown=60.0):
        self.url = base_url.rstrip('/') + '/chat/completions'
        self.model, self.api_key = model, api_key
        self.timeout, self.max_tokens = timeout, max_tokens
        self.system = SYSTEM_PROMPT.format(name=name)
        self.log = log or logging.getLogger('voice_control.llm')
        self.failure_limit, self.cooldown = failure_limit, cooldown
        self._failures, self._open_until = 0, 0.0

    def reply(self, user_text, history=()):
        now = time.monotonic()
        if now < self._open_until:
            raise LLMError('circuit open after repeated failures')
        messages = [{'role': 'system', 'content': self.system}]
        messages += [{'role': r, 'content': t} for r, t in history]
        if not messages[-1:] or messages[-1]['content'] != user_text:
            messages.append({'role': 'user', 'content': user_text})
        body = json.dumps({'model': self.model, 'messages': messages,
                           'max_tokens': self.max_tokens, 'temperature': 0.7}).encode()
        headers = {'Content-Type': 'application/json'}
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'
        request = urllib.request.Request(self.url, data=body, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
            text = data['choices'][0]['message']['content']
        except Exception as error:
            self._failures += 1
            if self._failures >= self.failure_limit:
                self._open_until = time.monotonic() + self.cooldown
                self._failures = 0
            raise LLMError(str(error)) from error
        self._failures = 0
        return self._clean(text)

    @staticmethod
    def _clean(text):
        text = re.sub(r'[*_`#>]+', '', str(text))
        text = re.sub(r'\s+', ' ', text).strip()
        return text[:400]


def create_chat_backend(cfg, log=None):
    log = log or logging.getLogger('voice_control.llm')
    if not cfg.llm_enabled:
        return None
    key = os.environ.get(cfg.llm_api_key_env, '') if cfg.llm_api_key_env else ''
    local = any(h in cfg.llm_base_url for h in ('localhost', '127.0.0.1'))
    if not key and not local:
        log.warning(f'LLM enabled but ${cfg.llm_api_key_env} is not set; LLM disabled')
        return None
    log.info(f'LLM fallback enabled: {cfg.llm_model} @ {cfg.llm_base_url}')
    return OpenAICompatChat(cfg.llm_base_url, cfg.llm_model, key, cfg.llm_timeout,
                            cfg.llm_max_tokens, cfg.wake_word, log)
