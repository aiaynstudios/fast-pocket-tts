"""fast-pocket: the door between Hermes and the local fast-pocket-tts server.

Text goes in as Hermes wrote it, audio comes out. Voices, mood tags, long texts and queueing are the
server's job. Only what must outlive a server restart is done here.
"""
from __future__ import annotations

import json
import os
import pathlib
import time
import urllib.error
import urllib.request
from typing import Any, Iterator, Optional

from agent.tts_provider import TTSProvider

SERVER = os.environ.get("FAST_POCKET_URL", "http://127.0.0.1:8811").rstrip("/")
RATE = 24000
_HEALTH_TTL = 5.0
_RESTART_WAIT = 20.0
_STREAM_TIMEOUT = 60  # seconds without audio, as Hermes's own streamers
_FILE_TIMEOUT = 600  # a whole file is silent until it is done, and gives way to live speech
_down_since = 0.0  # monotonic time of the first refused connection; 0 while the server answers
_open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open  # loopback, never a proxy


def _post(path: str, text: str, voice: Optional[str], timeout: float):
    """POST, riding out a server restart. Only failures before any audio are retried, so nothing is spoken
    twice. The wait counts from the first failure across all sentences: a dead server fails the rest at once.
    """
    global _down_since
    headers = {"Content-Type": "text/plain; charset=utf-8", "X-Voice": voice or ""}
    while True:
        req = urllib.request.Request(SERVER + path, data=text.encode(), method="POST", headers=headers)
        try:
            response = _open(req, timeout=timeout)
        except urllib.error.HTTPError as e:  # "HTTP Error 400" says nothing; the server's own reason does
            with e:
                try:
                    reason = json.loads(e.read(4096))["error"]
                except Exception:
                    reason = e.reason
            raise RuntimeError(f"pocket server: {reason} (HTTP {e.code})") from None
        except (urllib.error.URLError, ConnectionError) as e:
            if not isinstance(getattr(e, "reason", e), ConnectionError):
                raise
            now = time.monotonic()
            _down_since = _down_since or now
            if now - _down_since >= _RESTART_WAIT:
                raise
            time.sleep(0.25)
        else:
            _down_since = 0.0
            return response


class FastPocketTTS(TTSProvider):
    streams_pcm = True
    stream_sample_rate = RATE
    name = "fast-pocket"
    display_name = "Pocket TTS (local, Rust)"
    voice_compatible = True

    def __init__(self) -> None:
        self._health_at, self._health = float("-inf"), {}

    def _ask_health(self) -> dict[str, Any]:
        global _down_since
        now = time.monotonic()
        if now - self._health_at >= _HEALTH_TTL:
            try:
                with _open(f"{SERVER}/health", timeout=1.0) as r:
                    self._health = json.loads(r.read())
                _down_since = 0.0
            except Exception:
                self._health = {}
            self._health_at = now
        return self._health

    def is_available(self) -> bool:
        return bool(self._ask_health().get("ok"))

    def list_voices(self) -> list[dict[str, Any]]:
        names = [v.removesuffix(".safetensors") for v in self._ask_health().get("voices", [])]
        first = self.default_voice()
        names.sort(key=lambda n: (n != first, n))
        return [{"id": n, "display": n.replace("_", " ").title(), "language": "en"} for n in names]

    def default_voice(self) -> Optional[str]:
        return self._ask_health().get("default", "").removesuffix(".safetensors") or None

    def synthesize(self, text: str, output_path: str, *, voice: Optional[str] = None, **extra: Any) -> str:
        out = pathlib.Path(output_path).with_suffix(".wav")  # base class: closest format, fix the extension
        with _post("/speak", text, voice, _FILE_TIMEOUT) as r:
            out.write_bytes(r.read())
        return str(out)

    def stream(self, text: str, *, voice: Optional[str] = None, format: str = "opus", **extra: Any) -> Iterator[bytes]:
        if format != "pcm":
            raise NotImplementedError("fast-pocket streams raw PCM only; use synthesize() for files")
        with _post("/stream", text, voice, _STREAM_TIMEOUT) as r:
            carry = b""
            while chunk := r.read1(9600):
                chunk = carry + chunk
                cut = len(chunk) & ~1  # never split an int16 sample
                carry = chunk[cut:]
                if cut:
                    yield chunk[:cut]


def register(ctx) -> None:
    ctx.register_tts_provider(FastPocketTTS())
