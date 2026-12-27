"""The real Rust server around a fake model, and the plugin in front of it. After `cargo build --release --examples`:
python3 -m unittest discover -s tests -v
"""
import contextlib
import http.client
import importlib.util
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import wave
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
ALBA, TWO, TENDER, ANGRY = "alba.safetensors", "vera.safetensors", "alba-tender.safetensors", "alba-angry.safetensors"
VOICES = [ALBA, TWO] + [f"alba-{m}.safetensors" for m in ("neutral", "tender", "angry", "sad", "excited")]
CLIP = 3 * 1920 * 2  # bytes of the fake model's usual answer

try:
    import agent.tts_provider  # noqa: F401
except ImportError:
    sys.modules["agent"] = types.ModuleType("agent")
    sys.modules["agent.tts_provider"] = types.SimpleNamespace(TTSProvider=object)


class Fake:
    def __init__(self, timeout, port=None):
        self.dir = pathlib.Path(tempfile.mkdtemp())
        for v in VOICES:
            (self.dir / v).write_bytes(b"x")
        self.p = subprocess.Popen([ROOT / "target/release/examples/fake", self.dir, str(timeout)],
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.lines = []
        while not (line := self.p.stdout.readline()).startswith("port"):
            self.lines.append(line.strip())
        self.port = int(line.split()[1])
        self.reader = threading.Thread(target=lambda: self.lines.extend(x.rstrip("\n") for x in self.p.stdout), daemon=True)
        self.reader.start()

    def said(self):
        return [tuple(x.split(" ", 2)[1:]) for x in self.lines if x.startswith("say ")]

    def texts(self):
        return [t for _v, t in self.said()]


@contextlib.contextmanager
def running(timeout=30):
    f = Fake(timeout)
    try:
        yield f
    finally:
        f.p.kill(); f.p.wait(); f.reader.join(); f.p.stdout.close()


def post(port, path, text, voice=None, timeout=10):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("POST", path, text.encode(), {"X-Voice": voice} if voice else {})
    return c, c.getresponse()


def ask(port, path, text, voice=None):
    c, r = post(port, path, text, voice)
    try:
        return r.status, r.read()
    finally:
        c.close()


def load(port, path=ROOT / "plugin/fast-pocket/__init__.py"):
    spec = importlib.util.spec_from_file_location("fast_pocket", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.SERVER = f"http://127.0.0.1:{port}"
    return mod, mod.FastPocketTTS()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Cancel(unittest.TestCase):
    def test_generation_stops_when_the_listener_leaves(self):
        for path in ("/stream", "/speak"):
            with running() as f:
                s = socket.create_connection(("127.0.0.1", f.port))
                s.sendall(f"POST {path} HTTP/1.1\r\nContent-Length: 9\r\n\r\nlong #200".encode())
                time.sleep(0.2)
                s.close()
                time.sleep(0.2)
                seen = f.lines.count("step")
                time.sleep(0.3)
                self.assertTrue(0 < seen < 60)
                self.assertEqual(f.lines.count("step"), seen, "model kept generating for nobody")
                self.assertEqual(ask(f.port, "/stream", "next")[0], 200)

    def test_queued_request_whose_client_left_is_never_generated(self):
        with running() as f:
            c, r = post(f.port, "/stream", "first #20")
            s = socket.create_connection(("127.0.0.1", f.port))
            s.sendall(b"POST /stream HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\n\r\nghost")
            time.sleep(0.1)
            s.close()
            r.read(); c.close()
            time.sleep(0.2)
            self.assertEqual(f.texts(), ["first #20"])


class Order(unittest.TestCase):
    def run_jobs(self, f, jobs):
        threads = []
        for path, text in jobs:
            threads.append(threading.Thread(target=ask, args=(f.port, path, text))); threads[-1].start()
            time.sleep(0.03)
        for t in threads:
            t.join()

    def test_streams_go_in_arrival_order_and_ahead_of_whole_files(self):
        with running() as f:
            self.run_jobs(f, [("/stream", "a #15"), ("/speak", "file"), ("/stream", "b"), ("/stream", "c"), ("/stream", "d")])
            self.assertEqual(f.texts(), ["a #15", "b", "c", "d", "file"])

    def test_a_long_file_lets_live_speech_in_between_and_stays_ahead_of_later_files(self):
        with running() as f:
            self.run_jobs(f, [("/speak", "one #8|two|three"), ("/speak", "later"), ("/stream", "live")])
            self.assertEqual(f.texts(), ["one #8", "live", "two", "three", "later"])


class Failures(unittest.TestCase):
    def test_model_error_is_a_500_not_a_dropped_socket(self):
        with running() as f:
            for path in ("/speak", "/stream"):
                status, body = ask(f.port, path, "BOOM")
                self.assertEqual(status, 500, path)
                self.assertIn(b"empty", body)

    def test_error_mid_stream_is_not_a_clean_end(self):
        with running() as f:
            with self.assertRaises(http.client.IncompleteRead):
                ask(f.port, "/stream", "MIDFAIL #9")
            self.assertEqual(len(ask(f.port, "/stream", "next")[1]), CLIP)

    def test_stalled_listener_does_not_hold_the_voice(self):
        with running(timeout=1) as f:
            c, r = post(f.port, "/stream", "BIG #60")  # ~24 MB, never read
            t = time.time()
            self.assertEqual(len(ask(f.port, "/stream", "next")[1]), CLIP)
            self.assertLess(time.time() - t, 6)
            r.close(); c.close()

    def test_half_sent_body_is_dropped(self):
        with running(timeout=1) as f, socket.create_connection(("127.0.0.1", f.port), timeout=5) as s:
            s.sendall(b"POST /speak HTTP/1.1\r\nHost: x\r\nContent-Length: 50\r\n\r\nabc")
            self.assertEqual(s.recv(100), b"")
            self.assertEqual(f.texts(), [])

    def test_refused_body_is_not_read_as_a_second_request(self):
        with running() as f, socket.create_connection(("127.0.0.1", f.port), timeout=5) as s:
            s.sendall(b"POST /speak HTTP/1.1\r\nHost: x\r\nContent-Length: 90000\r\n\r\nGET /health HTTP/1.1\r\nHost: x\r\n\r\n")
            got = b""
            with contextlib.suppress(ConnectionResetError):
                while part := s.recv(65536):
                    got += part
            self.assertEqual(got.count(b"HTTP/1.1 "), 1)
            self.assertIn(b" 400 ", got)


class Voices(unittest.TestCase):
    def test_one_load_per_version_of_a_voice(self):
        with running() as f:
            ts = [threading.Thread(target=ask, args=(f.port, "/speak", "hi", TWO)) for _ in range(4)]
            [t.start() for t in ts]; [t.join() for t in ts]
            self.assertEqual(f.lines.count(f"load {TWO}"), 1)
            os.utime(f.dir / TWO, (1, 1))
            ask(f.port, "/speak", "hi", "vera")
            self.assertEqual(f.lines.count(f"load {TWO}"), 2)

    def test_unknown_names_speak_in_the_default_voice(self):
        with running() as f:
            for v in ("nope", "../vera", "/etc/passwd", ".hidden", ""):
                self.assertEqual(ask(f.port, "/speak", "hi", v)[0], 200)
            self.assertEqual({v for v, _ in f.said()}, {ALBA})

    def test_unreadable_voice_file_answers_500(self):
        with running() as f:
            (f.dir / TWO).write_bytes(b"broken")
            self.assertEqual(ask(f.port, "/speak", "hi", TWO)[0], 500)
            self.assertEqual(ask(f.port, "/speak", "hi")[0], 200)


class Plugin(unittest.TestCase):
    def test_moods_through_the_plugin(self):
        with running() as f, tempfile.TemporaryDirectory() as d:
            _m, tts = load(f.port)
            text = "Hi. [tender] One. Two.\nThree. [angry] Four! Five."
            want = [(ALBA, "Hi."), (TENDER, "One. Two. Three."), (ANGRY, "Four! Five.")]
            self.assertEqual(len(b"".join(tts.stream(text, format="pcm"))), 3 * CLIP)
            self.assertEqual(f.said(), want)
            out = tts.synthesize(text, f"{d}/a.mp3", model=None, speed=None, format="mp3")
            self.assertTrue(out.endswith(".wav"))
            with wave.open(out) as w:
                self.assertEqual((w.getframerate(), w.getnchannels(), w.getsampwidth()), (24000, 1, 2))
                self.assertEqual(w.getnframes(), 3 * CLIP // 2)
            self.assertEqual(f.said(), want * 2)
            (f.dir / TENDER).unlink()  # a missing mood keeps the chosen voice
            list(tts.stream("[tender] Hey.", voice="vera", format="pcm"))
            self.assertEqual(f.said()[-1], (TWO, "Hey."))

    def test_a_mood_never_changes_who_speaks(self):
        with running() as f:
            (f.dir / "azelma.safetensors").write_bytes(b"x")
            (f.dir / "azelma-sad.safetensors").write_bytes(b"x")
            _m, tts = load(f.port)
            list(tts.stream("[tender] One. [sad] Two.", voice="azelma", format="pcm"))
            self.assertEqual(f.said(), [("azelma.safetensors", "One."), ("azelma-sad.safetensors", "Two.")])

    def test_symbols_alone_are_silent(self):
        with running() as f, tempfile.TemporaryDirectory() as d:
            _m, tts = load(f.port)
            for junk in ("\u2014", ")", "\U0001F60A", "...", "[tender]"):
                self.assertEqual(list(tts.stream(junk, format="pcm")), [])
            self.assertGreater(pathlib.Path(tts.synthesize("\u2014", f"{d}/a.wav")).stat().st_size, 44)
            self.assertEqual(f.texts(), [])

    def test_health_and_voices(self):
        with running() as f:
            _m, tts = load(f.port)
            self.assertTrue(tts.is_available())
            self.assertEqual([v["id"] for v in tts.list_voices()][0], "alba")
        _m, tts = load(free_port())
        self.assertFalse(tts.is_available())
        self.assertEqual([v["id"] for v in tts.list_voices()], [])

    def test_dead_server_waits_once_then_fails_fast(self):
        mod, tts = load(free_port())
        mod._RESTART_WAIT = 1.0
        took = []
        for _ in range(3):
            t = time.monotonic()
            with self.assertRaises(OSError):
                list(tts.stream("Hello there.", format="pcm"))
            took.append(time.monotonic() - t)
        self.assertLess(took[0], 2.5)
        self.assertLess(max(took[1:]), 0.3)

    def test_reply_carries_on_over_a_server_restart(self):
        gap = free_port()  # nothing listens yet; a forwarder to the server appears 1 s later
        with running() as f:
            _m, tts = load(gap)

            def late():
                time.sleep(1)
                with socket.create_server(("127.0.0.1", gap)) as ls:
                    c, _ = ls.accept()
                    with c, socket.create_connection(("127.0.0.1", f.port)) as s:
                        def up():
                            with contextlib.suppress(OSError):
                                while b := c.recv(65536):
                                    s.sendall(b)
                        threading.Thread(target=up, daemon=True).start()
                        while b := s.recv(65536):
                            c.sendall(b)
            t = threading.Thread(target=late); t.start()
            self.assertEqual(len(b"".join(tts.stream("Two.", format="pcm"))), CLIP)
            t.join()

    def test_server_reason_reaches_the_user_and_a_cut_is_an_error(self):
        with running() as f:
            _m, tts = load(f.port)
            with self.assertRaisesRegex(RuntimeError, "Text prompt cannot be empty"):
                list(tts.stream("BOOM", format="pcm"))
            with self.assertRaises(http.client.IncompleteRead):
                list(tts.stream("MIDFAIL", format="pcm"))

    def test_proxy_settings_never_carry_the_words_off_the_box(self):
        with running() as f, mock.patch.dict(os.environ, {"http_proxy": "http://127.0.0.1:9", "no_proxy": ""}):
            _m, tts = load(f.port)
            self.assertTrue(tts.is_available())
            self.assertTrue(b"".join(tts.stream("Hi there.", format="pcm")))


if __name__ == "__main__":
    unittest.main()
