# Fast TTS: Pocket TTS in Rust, with a streaming plugin

[Kyutai's Pocket TTS](https://github.com/kyutai-labs/pocket-tts) as one small Rust server on ONNX Runtime. CPU only.
It starts in about a second, needs about a third of the memory, and streams the first audio in under a tenth of a
second. A plugin for [Hermes Agent](https://github.com/NousResearch/hermes-agent) is included, for live voice chat.

## Benchmarks

| | Python (pocket-tts 4.0.1) | Rust, full precision | **Rust, int8 (default)** |
|---|---|---|---|
| **Start, voice loaded** | 13.3 s | 1.4 s | **0.8 s** (17x faster) |
| **Memory, ready** | 816 MB | 438 MB | **177 MB** (78% less) |
| **Memory, after speaking** | 892 MB | 569 MB | **314 MB** (65% less) |
| **Memory, peak** | 1024 MB | 576 MB | **324 MB** (68% less) |
| First audio | 0.18 s | 0.13 s | **0.07 s** |
| Speed, x real time | 2.1 | 2.7 | **4.9** |

Medians on a shared 4-core VPS (AMD EPYC 9354P), 28 December 2026: voice `alba`, three lines, five rounds, three
starts, one thread per model. Starts are with the files already in the disk cache; one start outside the benchmark
took 3.2 s. Run it on yours:

    python3 scripts/bench.py --python /path/to/venv/bin/python   # leave --python out to test only this server

Where the gains come from:
- **Memory and start-up** come from replacing Python and PyTorch with Rust and ONNX Runtime. They hold at full precision too.
- **Speed** comes mostly from int8, not from Rust.
- pocket-tts has an int8 option of its own, which was not tested here.
- int8 probably gains from this CPU's AVX-512 VNNI instructions. Expect less on a CPU without them.

### In use

An earlier run on the same machine, busy with other builds, through the plugin, with a longer custom voice and more
voices loaded. The Python side is our own resident server around pocket-tts.

| | Python | Rust, full precision | Rust, int8 |
|---|---|---|---|
| Start | 12 to 15 s | 1.8 s | 0.9 s |
| Memory after speaking | 1.36 GB + 0.48 GB swapped | 0.67 GB | 0.38 GB |
| First audio, warm | 0.15 to 0.25 s | 0.10 to 0.27 s | 0.06 to 0.13 s |
| Speed, x real time | 1.7 to 1.9 | 1.6 to 1.9 | 3.0 to 3.2 |
| Word errors in 240 words | 5 | 4 | 6 |

The error counts come from transcribing the audio back, and are too close to rank. Longer voice prompts are slower and
take more memory.

## Install

Linux, with [Rust](https://rustup.rs), Python 3 and a C/C++ compiler. Python is only needed to fetch the model.

    git clone https://github.com/aiaynstudios/fast-pocket-tts ~/fast-pocket-tts
    cd ~/fast-pocket-tts
    cargo build --release
    python3 -m venv .venv && .venv/bin/pip install -r scripts/requirements.txt
    .venv/bin/python scripts/get_model.py      # about 600 MB, no account needed
    target/release/fast-pocket-tts

Then, from another terminal:

    curl --data-binary 'Hello, world.' 127.0.0.1:8811/speak -o hello.wav

To keep it running, use `contrib/fast-pocket-tts.service` (systemd; not tested by us, we use another supervisor).

## Hermes plugin

With the server running:

    hermes plugins install aiaynstudios/fast-pocket-tts/plugin/fast-pocket --enable
    hermes config set tts.provider fast-pocket
    hermes config set --force tts.voice alba   # optional: any voice in voices/

Replies are spoken as they are written: Hermes sends each sentence, and the plugin passes the audio on as the server
makes it. It rides out a server restart, so an update costs a pause and not a lost reply. Tested with Hermes Agent
1.0.8. If the server is elsewhere, set `FAST_POCKET_URL`.

To remove it: set `tts.provider` back, then `hermes plugins remove fast-pocket`.

## Voices

`get_model.py` fetches `alba` and `azelma`. `--voices NAME ...` fetches others from
[Kyutai's list](https://huggingface.co/kyutai/pocket-tts-without-voice-cloning/tree/main/languages/english/embeddings).
Each has its own licence, and [some are non-commercial](https://huggingface.co/kyutai/tts-voices).

For your own voice, export one with the Python package's English model and put the `.safetensors` file in `voices/`. No
restart needed. Keep the clip under about 30 seconds, and only use a voice whose owner has said yes.

**Moods.** A mood is a second voice file, made from a clip of the same speaker in that mood: `anna-sad.safetensors`
beside `anna.safetensors`. Then `[sad] I missed you.` is spoken with it. The moods are `neutral`, `tender`, `angry`,
`sad` and `excited`. Without the file, the tag is dropped and the voice stays the same. No stock voice comes with moods.

## API

| | |
|---|---|
| `POST /speak` | text in, WAV out |
| `POST /stream` | text in, raw 16-bit mono 24 kHz PCM out, as it is made |
| `GET /health` | voices, moods, default voice |

The `X-Voice` header picks a voice. One request speaks at a time: live streams go before whole files, and work stops
when the listener hangs up. Options: `--precision int8|fp32`, `--port`, `--voices`, `--default-voice`, `--bundle`,
`--temp`, `--seed`.

## Limits

- English only, and tested only on x86-64 Linux.
- New: in daily use by us since 27 December 2026, and nobody else has tried it yet.
- It listens on 127.0.0.1 and has no password. Don't put it on the internet as it is.
- It speaks with existing voice files but cannot make one from a recording. The Python package does that.

## Tests

    cargo test --release                       # needs the model
    cargo build --release --examples
    python3 -m unittest discover -s tests      # the server around a fake model, and the plugin

## Credits and licences

The code is MIT. The model is [Kyutai's](https://huggingface.co/kyutai/pocket-tts), CC BY 4.0 with prohibited uses that
include cloning a voice without consent. The ONNX graphs are
[KevinAHM's](https://huggingface.co/KevinAHM/pocket-tts-onnx). Details in [NOTICE](NOTICE). Not affiliated with
either, or with Nous Research.
