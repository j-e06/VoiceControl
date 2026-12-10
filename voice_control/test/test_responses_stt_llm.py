import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from voice_control.llm import LLMError, OpenAICompatChat
from voice_control.responses import TEMPLATES, Responder
from voice_control.stt import clean_transcript


def test_no_immediate_repeat_for_every_key():
    r = Responder(seed=1)
    for key, variants in TEMPLATES.items():
        if len(variants) < 2:
            continue
        fmt = dict(name='Lena', phrase='moving forward', duration='2 seconds', time='1:00 PM',
                   date='Monday, May 1', direction='forward')
        last = None
        for _ in range(20):
            s = r.say(key, **fmt)
            assert s != last
            last = s


@pytest.mark.parametrize('raw,expected', [
    ('', ''), ('  ', ''), ('.', ''), ('you', ''), ('[BLANK_AUDIO]', ''),
    ('(music)', ''), ('Thanks for watching!', ''), ('Subtitles by the Amara.org community', ''),
    ('Hello  Lena.', 'Hello Lena.'), ('Thank you, Lena.', 'Thank you, Lena.'),
    ('move forward', 'move forward')])
def test_clean_transcript(raw, expected):
    assert clean_transcript(raw) == expected


class _H(BaseHTTPRequestHandler):
    mode = 'ok'
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        _H.seen.append((self.headers.get('Authorization'), body))
        if _H.mode == 'fail':
            self.send_response(500)
            self.end_headers()
            return
        data = json.dumps({'choices': [{'message': {'content': '**Hi** there\n friend'}}]})
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(data.encode())

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    srv = HTTPServer(('127.0.0.1', 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _H.mode, _H.seen = 'ok', []
    yield f'http://127.0.0.1:{srv.server_port}/v1'
    srv.shutdown()


def test_llm_reply_cleaning_history_and_auth(server):
    llm = OpenAICompatChat(server, 'm', 'KEY', timeout=2)
    out = llm.reply('hello', [('user', 'earlier'), ('assistant', 'yes')])
    assert out == 'Hi there friend'
    auth, body = _H.seen[0]
    assert auth == 'Bearer KEY'
    roles = [m['role'] for m in body['messages']]
    assert roles == ['system', 'user', 'assistant', 'user']
    assert 'never move' in body['messages'][0]['content']


def test_llm_circuit_breaker(server):
    llm = OpenAICompatChat(server, 'm', '', timeout=2, failure_limit=2, cooldown=60)
    _H.mode = 'fail'
    for _ in range(2):
        with pytest.raises(LLMError):
            llm.reply('x')
    n = len(_H.seen)
    with pytest.raises(LLMError, match='circuit'):
        llm.reply('x')
    assert len(_H.seen) == n                     # no network call while open
