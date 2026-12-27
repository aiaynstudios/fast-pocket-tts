"""Download Pocket TTS from its publishers and build the ONNX bundle the server runs.

    python scripts/get_model.py                      # model, and the stock voices alba and azelma
    python scripts/get_model.py --voices alba vera   # other stock voices

Nothing here needs an account. Two downloads, both pinned to a commit:
- KevinAHM/pocket-tts-onnx: the english_2026-04 ONNX graphs
- kyutai/pocket-tts-without-voice-cloning: Kyutai's newer english (2026-10) weights, tokenizer and stock voices
The two checkpoints share one architecture, so the newer weights go into the older graphs. Every tensor must be
accounted for and every shape must match, or this stops. Then the graphs get two edits that leave the maths alone
(a KV cache sized to the request, and no unused encoder state) and int8 copies are made.
"""
import argparse
import json
import pathlib
import shutil

import numpy as np
import onnx
from huggingface_hub import hf_hub_download
from onnx import numpy_helper as nh
from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = pathlib.Path(__file__).resolve().parents[1]
GRAPHS = ("KevinAHM/pocket-tts-onnx", "58a6d00cf13d239b6748cb0769f35c580a8f606c", "onnx/english_2026-04/")
WEIGHTS = ("kyutai/pocket-tts-without-voice-cloning", "0fc18535ef60b43603130f82832a2b6dbbe6b04b", "languages/english/")
TIME = "flow_lm.flow_net.time_embed."


def fetch(source, name):
    repo, revision, folder = source
    return pathlib.Path(hf_hub_download(repo, folder + name, revision=revision))


def load_bf16(path):
    """safetensors reader that widens BF16 to float32 (numpy has no bf16)."""
    raw = path.read_bytes()
    n = int.from_bytes(raw[:8], "little")
    out = {}
    for k, v in json.loads(raw[8:8 + n]).items():
        if k == "__metadata__":
            continue
        if v["dtype"] != "BF16":
            raise SystemExit(f"{k}: expected BF16, got {v['dtype']}")
        a, b = v["data_offsets"]
        out[k] = (np.frombuffer(raw[8 + n + a:8 + n + b], "<u2").astype(np.uint32) << 16).view(np.float32).reshape(v["shape"])
    return out


def layer_mats(prefix, n):
    """The anonymous, transposed MatMul weights, in graph order."""
    parts = ("self_attn.in_proj", "self_attn.out_proj", "linear1", "linear2")
    return [f"{prefix}.layers.{i}.{p}.weight" for i in range(n) for p in parts]


def graft(model, weights, used, rename, anonymous=(), special=None):
    """Replace every float weight in the graph by the one from `weights`."""
    anonymous, special, first_use = list(anonymous), special or {}, {}

    def take(key):
        used.add(key)
        return weights[key]

    for i, node in enumerate(model.graph.node):
        for x in node.input:
            first_use.setdefault(x, i)
    for t in sorted(model.graph.initializer, key=lambda t: first_use.get(t.name, 1 << 30)):
        old = nh.to_array(t)
        if old.dtype != np.float32:
            continue
        if rename(t.name) in weights:
            new = take(rename(t.name))
        elif t.name in special:
            new = take(special[t.name]).reshape(old.shape)
        elif t.name.startswith("onnx::MatMul"):
            new = take(anonymous.pop(0)).T
        elif old.size == 1:
            continue  # a constant of the graph, not a weight
        else:
            raise SystemExit(f"unmapped weight {t.name} {old.shape}")
        if new.shape != old.shape:
            raise SystemExit(f"{t.name}: {old.shape} in the graph, {new.shape} in the weights")
        t.CopyFrom(nh.from_array(np.ascontiguousarray(new), t.name))
    if anonymous:
        raise SystemExit(f"weights with no place in the graph: {anonymous}")


def free_cache_length(model):
    """The fixed 1000-slot KV cache becomes a free dimension: every step copies the whole cache."""
    for v in [*model.graph.input, *model.graph.output]:
        d = v.type.tensor_type.shape.dim
        if len(d) == 5 and d[2].dim_value == 1000:
            d[2].Clear()
            d[2].dim_param = "cache_len"
    del model.graph.value_info[:]


def drop_encoder_state(model, manifest):
    """The decoder graph copies encoder state through on every call without using it."""
    drop = [e for e in manifest if e["module"].startswith(("encoder", "downsample"))]
    ins, outs = {e["input_name"] for e in drop}, {e["output_name"] for e in drop}
    g = model.graph
    for v in [v for v in g.output if v.name in outs]:
        g.output.remove(v)
    need, keep = {v.name for v in g.output}, []  # dead-code elimination, back to front
    for node in reversed(g.node):
        if need & set(node.output):
            keep.append(node)
            need |= set(node.input)
    if need & ins:
        raise SystemExit("the audio depends on encoder state")
    del g.node[:]
    g.node.extend(reversed(keep))
    for v in [v for v in g.input if v.name in ins]:
        g.input.remove(v)
    kept = [e for e in manifest if e not in drop]
    return [{**e, "index": i} for i, e in enumerate(kept)]


def build(out):
    out.mkdir(parents=True, exist_ok=True)
    print("downloading (about 600 MB)", flush=True)
    weights, used = load_bf16(fetch(WEIGHTS, "model.safetensors")), set()
    meta = json.loads(fetch(GRAPHS, "bundle.json").read_text())
    lm, flow, mimi, embed = (onnx.load(fetch(GRAPHS, f"{n}.onnx")) for n in ("flow_lm_main", "flow_lm_flow", "mimi_decoder", "text_conditioner"))

    print("putting the 2026-10 weights in", flush=True)
    graft(lm, weights, used, lambda n: n, ["flow_lm.input_linear.weight", *layer_mats("flow_lm.transformer", 6)])
    graft(flow, weights, used, lambda n: "flow_lm." + n, special={
        "onnx::Mul_412": TIME + "0.freqs", "onnx::Mul_413": TIME + "0.mlp.3.alpha", "onnx::Mul_415": TIME + "1.mlp.3.alpha"})
    graft(mimi, weights, used, lambda n: "flow_lm." + n if n.startswith("emb_") else n,
          layer_mats("mimi.decoder_transformer.transformer", 2),
          {f"onnx::Sub_{n}": f"mimi.decoder.model.{i}.convtr.bias" for n, i in ((1267, 2), (1288, 5), (1309, 8))})
    graft(embed, weights, used, lambda n: "flow_lm." + n)
    # The graph folds both time embeddings' equal frequencies into one. The other two only matter when making a
    # voice from audio.
    same = np.array_equal(weights[TIME + "0.freqs"], weights[TIME + "1.freqs"])
    known = {"flow_lm.bos_before_voice", "flow_lm.speaker_proj_weight"} | ({TIME + "1.freqs"} if same else set())
    left = [k for k in weights if k not in used | known and not k.startswith(("mimi.encoder", "mimi.downsample"))]
    if left:
        raise SystemExit(f"weights not placed: {left}")

    print("making int8 copies", flush=True)
    free_cache_length(lm)
    meta["mimi_state_manifest"] = drop_encoder_state(mimi, meta["mimi_state_manifest"])
    meta["bundle_name"] = "english_2026-10"
    for name, model in (("flow_lm_main", lm), ("flow_lm_flow", flow), ("mimi_decoder", mimi), ("text_conditioner", embed)):
        onnx.checker.check_model(model)
        onnx.save(model, out / f"{name}.onnx")
        if model is not embed:
            quantize_dynamic(out / f"{name}.onnx", out / f"{name}_int8.onnx", weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
    shutil.copyfile(fetch(WEIGHTS, "tokenizer.json"), out / "tokenizer.json")
    (out / "bundle.json").write_text(json.dumps(meta))  # last: its presence means the bundle is complete


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--out", type=pathlib.Path, default=ROOT / "models/english")
    a.add_argument("--voices-dir", type=pathlib.Path, default=ROOT / "voices")
    a.add_argument("--voices", nargs="*", default=["alba", "azelma"])
    a = a.parse_args()
    if (a.out / "bundle.json").exists():
        print(f"{a.out} is already built")
    else:
        build(a.out)
    a.voices_dir.mkdir(parents=True, exist_ok=True)
    for v in a.voices:
        shutil.copyfile(fetch(WEIGHTS, f"embeddings/{v}.safetensors"), a.voices_dir / f"{v}.safetensors")
    print("model:", a.out, "| voices:", *a.voices)


if __name__ == "__main__":
    main()
