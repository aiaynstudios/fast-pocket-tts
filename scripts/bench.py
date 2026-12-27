"""Start-up, memory and speed, on your machine. Run it when nothing else is busy.

    python3 scripts/bench.py                                  # this server, int8 and fp32
    python3 scripts/bench.py --python /path/to/venv/bin/python  # and Kyutai's own package from that venv

Every engine gets a fresh process, one thread per model, the same stock voice and the same lines.
Start: from launching the process to ready, voice loaded. Memory: resident plus swapped. Linux only.
"""
import argparse
import http.client
import json
import pathlib
import statistics as st
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
PORT = 8819
LINES = ["The kettle is on.",
         "Close the window before the storm arrives. I can hear the thunder rolling in from the next valley.",
         "The battery is holding at four point one kilowatts, nothing has tripped, and the house is warm, so relax."]

# Kyutai's package in its own process: says "ready", then answers each line with [first audio, wall, audio].
WORKER = r"""
import json, sys, time, torch
torch.set_num_threads(1)
from pocket_tts import TTSModel
m = TTSModel.load_model(); s = m.get_state_for_audio_prompt(sys.argv[1])
print("ready", flush=True)
for line in sys.stdin:
    t = time.perf_counter(); first = None; n = 0
    for a in m.generate_audio_stream(s, line.strip()):
        first = first or time.perf_counter() - t; n += a.shape[-1]
    print(json.dumps([first, time.perf_counter() - t, n / m.sample_rate]), flush=True)
"""


def mem(pid, *keys):
    rows = dict(x.split(":", 1) for x in open(f"/proc/{pid}/status"))
    return sum(int(rows[k].split()[0]) for k in keys) / 1024


class Rust:
    def __init__(self, precision, voice):
        t = time.perf_counter()
        self.p = subprocess.Popen([ROOT / "target/release/fast-pocket-tts", "--precision", precision, "--port", str(PORT), "--default-voice", voice],
                                  cwd=ROOT, stderr=subprocess.DEVNULL)
        while True:
            try:
                c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=60)
                c.request("GET", "/health")
                c.getresponse().read()
                break
            except OSError:
                if self.p.poll() is not None:
                    sys.exit("the server did not start: build it and run scripts/get_model.py first")
                time.sleep(.01)
        self.start = time.perf_counter() - t

    def say(self, text):
        c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=120)
        t, first, n = time.perf_counter(), None, 0
        c.request("POST", "/stream", text.encode())
        r = c.getresponse()
        while b := r.read1(65536):
            first, n = first or time.perf_counter() - t, n + len(b)
        return first, time.perf_counter() - t, n / 48000


class Python:
    def __init__(self, python, voice):
        t = time.perf_counter()
        self.p = subprocess.Popen([python, "-c", WORKER, voice], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        while (line := self.p.stdout.readline()) != "ready\n":
            if not line:
                sys.exit("pocket-tts did not start in that Python")
        self.start = time.perf_counter() - t

    def say(self, text):
        self.p.stdin.write(text + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--python")
    a.add_argument("--voice", default="alba")
    a.add_argument("--reps", type=int, default=5)
    a = a.parse_args()
    engines = [("Rust int8", lambda: Rust("int8", a.voice)), ("Rust fp32", lambda: Rust("fp32", a.voice))]
    if a.python:
        engines.insert(0, ("Python", lambda: Python(a.python, a.voice)))
    print("| | Start | Memory, ready | Memory, after speaking | Peak | First audio | x real time |\n|---|---|---|---|---|---|---|")
    for name, make in engines:
        starts = []
        for i in range(3):
            e = make()
            starts.append(e.start)
            if i < 2:
                e.p.kill(); e.p.wait()
        time.sleep(1)
        ready = mem(e.p.pid, "VmRSS", "VmSwap")
        e.say("Warm up.")
        rows = [e.say(x) for _ in range(a.reps) for x in LINES]
        time.sleep(1)
        after, peak = mem(e.p.pid, "VmRSS", "VmSwap"), mem(e.p.pid, "VmHWM")
        e.p.kill(); e.p.wait()
        print(f"| {name} | {st.median(starts):.2f} s | {ready:.0f} MB | {after:.0f} MB | {peak:.0f} MB "
              f"| {st.median(r[0] for r in rows):.2f} s | {st.median(r[2] / r[1] for r in rows):.1f} |", flush=True)


if __name__ == "__main__":
    main()
