"""Frozen speech encoders. Input is the waveform. Readout target is all 768 units."""

import hashlib
import json
import shutil

import h5py
import numpy as np
import pandas as pd
from config import CENTER_DELAY, HZ, LAYERS, MODEL_ROOT, V2, V4

from . import basis
from .acoustic_features import audio16, basis_design, events
from .trf_encoding import (
    EFFECTS,
    design,
    models,
    moments,
    score,
    stories,
    subset,
    total,
)

CACHE = V2 / "cache"

NETWORKS = {"HuBERT": "chinese-hubert-base", "wav2vec2": "chinese-wav2vec2-base"}


def sha(path):
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def extract(name, path, device):
    import torch
    import transformers
    from transformers import AutoModel

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The GPU job cannot access CUDA. Check the Slurm allocation.")
    print(name, device, torch.__version__, transformers.__version__, flush=True)
    net, info = AutoModel.from_pretrained(str(path), local_files_only=True, output_loading_info=True)
    if info.get("error_msgs"):
        raise RuntimeError(info["error_msgs"])
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError(f"Incomplete encoder weights: {info}")
    net = net.eval().to(device)
    c = net.config
    if (
        c.model_type != ("hubert" if name == "HuBERT" else "wav2vec2")
        or c.num_hidden_layers != 12
        or c.hidden_size != 768
        or list(c.conv_kernel) != [10, 3, 3, 3, 3, 2, 2]
        or list(c.conv_stride) != [5, 2, 2, 2, 2, 2, 2]
    ):
        raise ValueError(f"Check base checkpoint at {path}")
    prep = path / "preprocessor_config.json"
    normalize = name == "HuBERT"
    if prep.exists():
        meta = json.loads(prep.read_text())
        if meta["do_normalize"] != normalize or meta["sampling_rate"] != 16000:
            raise ValueError(f"Unexpected waveform processing {prep}")
    hashes = {p.name: sha(p) for p in path.iterdir() if p.suffix in (".json", ".safetensors", ".bin")}
    (V2 / f"{name}_checkpoint.json").write_text(
        json.dumps(
            dict(
                path=str(path),
                normalized=normalize,
                torch=torch.__version__,
                transformers=transformers.__version__,
                sha256=hashes,
            ),
            indent=2,
        )
    )
    temp = CACHE / f"{name}.partial.h5"
    with torch.inference_mode(), h5py.File(temp, "w") as out:
        out.attrs["model"] = name
        for r in events().query("material_role=='natural_story'").itertuples():
            print("Extracting", name, r.audio, flush=True)
            audio = audio16(r)
            if normalize:
                audio = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
            dst = out.create_dataset(
                r.audio, (12, r.native_frames, 768), dtype="f4", chunks=(1, 256, 768), fillvalue=np.nan
            )
            for start in range(50, r.native_frames - 50, 800):
                stop = min(start + 800, r.native_frames - 50)
                left = max(0, start - 100)
                w = audio[left * 320 : (stop + 100) * 320]
                u = torch.as_tensor(w, device=device)[None]
                states = net(u, output_hidden_states=True, return_dict=True).hidden_states
                if len(states) != 13 or states[-1].shape[-1] != 768:
                    raise ValueError(f"{name}: expected input state and 12 transformer outputs")
                states = states[1:]
                # Stride 320. The first receptive field spans samples 0..399.
                j = np.arange(start, stop) - left - 199.5 / 320
                lo = np.floor(j).astype(int)
                if lo.min() < 0 or lo.max() + 1 >= states[0].shape[1]:
                    raise ValueError(f"{name} {r.audio}: invalid receptive-field support")
                wgt = (j - lo)[:, None].astype("f4")
                for layer, s in enumerate(states):
                    x = s[0].float().cpu().numpy()
                    dst[layer, start:stop] = x[lo] * (1 - wgt) + x[lo + 1] * wgt

    temp.replace(CACHE / f"{name}.h5")


def probe(name, data, cols, context):
    with h5py.File(CACHE / f"{name}.h5") as activations:
        for layer in range(12):
            chunks = {}
            for clip, (family, i, x) in data.items():
                y = activations[clip][layer, i[0] : i[-1] + 1].astype(float)
                if not np.isfinite(y).all():
                    raise ValueError((name, layer, clip))
                chunks.setdefault(family, []).append(basis.moments(x, y))
            parts = {f: basis.combine(items) for f, items in chunks.items()}
            result = basis.nested(parts, cols, sorted(parts), basis.CORE)
            for f, solutions in result.items():
                yield dict(
                    network=name,
                    layer=layer + 1,
                    context=context,
                    family=f,
                    **{k: v[0] for k, v in solutions.items()},
                    **{"alpha_" + k: v[1] for k, v in solutions.items()},
                )
            print(name, layer + 1, context, flush=True)


def extract_models(device):
    for name, folder in NETWORKS.items():
        extract(name, MODEL_ROOT / folder, device)


def probe_models():
    data, cols, _ = basis_design()
    rows = [row for name in NETWORKS for row in probe(name, data, cols, "past")]
    pd.DataFrame(rows).to_csv(V2 / "layer_scores.csv", index=False)
    del data
    speech()


def reuse_scores(root):
    """Only frozen-model readouts are independent of the SEEG band."""
    old, center = root / "results_v2", root / "results_v4"
    if (center / "pipeline.version").read_text().strip() != "native50-squared-v4":
        raise ValueError("Expected the completed 50 Hz prediction analysis")
    for path in (old / "probe.status", center / "speech.status"):
        if path.read_text().strip() != "COMPLETE":
            raise ValueError(f"Incomplete network stage {path}")
    reference = pd.read_csv(old / "order.csv")
    current = pd.read_csv(V2 / "order.csv")
    for k in ("audio", "family", "native_frames", "leading_silence_s", "trailing_silence_s"):
        mask = current.material_role.eq("natural_story") if k.endswith("_s") else current.audio.notna()
        if not reference.loc[mask, k].equals(current.loc[mask, k]):
            raise ValueError(f"Network schedule mismatch in {k}")
    expected = {(name, i, f) for name in NETWORKS for i in range(1, 13) for f in stories().family}
    for origin, dest, values in [
        (old, V2, ["B", "G", "L"]),
        (center, V4, ["r2_M1", "r2_M2", "r2_M3", "r2_M4"]),
    ]:
        data = pd.read_csv(origin / "layer_scores.csv", float_precision="round_trip")
        if dest == V2:
            data = data.query("context=='past'")[
                ["network", "layer", "context", "family", *values, "alpha_B", "alpha_G", "alpha_L"]
            ]
        keys = set(zip(data.network, data.layer, data.family))
        if len(data) != len(expected) or keys != expected or not np.isfinite(data[values]).all().all():
            raise ValueError(f"Unmatched model scores in {origin}")
        data.to_csv(dest / "layer_scores.csv", index=False)
    if (center / "network_clip_qc.csv").exists():
        shutil.copyfile(center / "network_clip_qc.csv", V4 / "network_clip_qc.csv")


def speech():
    """Score all 12 layers of each cached network using the shared acoustic design."""

    data, cols = design()
    scores, clips = [], []
    for name in LAYERS:
        with h5py.File(V2 / "cache" / f"{name}.h5", "r") as h:
            if h.attrs["model"] != name or set(h) != set(data):
                raise ValueError(f"Unexpected checkpoint or clip set in {h.filename}")
            for layer in range(1, 13):
                print(name, layer, flush=True)
                pieces = {}
                for a, (_, i, x) in data.items():
                    # Map time-aligned cached activations to the original 50 Hz
                    # acoustic centers. No interpolation of the acoustic features.
                    pos = i - CENTER_DELAY * HZ
                    lo = np.floor(pos).astype(int)
                    if lo[0] < 50 or lo[-1] + 1 >= h[a].shape[1] - 50 or not (np.diff(lo) == 1).all():
                        raise ValueError(f"Network support mismatch for {a}")
                    y0 = h[a][layer - 1, lo[0] : lo[-1] + 2].astype(float)
                    y = y0[:-1] + (pos - lo)[:, None] * np.diff(y0, axis=0)
                    if (
                        y.shape != (len(i), 768)
                        or not np.isfinite(y).all()
                        or np.var(y, axis=0).sum() < 1.0e-10
                    ):
                        raise ValueError(f"Check {name} layer {layer}, {a}")
                    pieces[a] = moments(x, y)
                parts = {
                    f: total(s for a, s in pieces.items() if data[a][0] == f)
                    for f in sorted({v[0] for v in data.values()})
                }
                for f, row, coef, _ in models(parts, cols, parts.keys()):
                    scores.append(dict(network=name, layer=layer, **row))
                    for a, s in pieces.items():
                        if data[a][0] != f:
                            continue
                        one = {}
                        for m, (idx, w) in coef.items():
                            one["r2_" + m] = score(subset(s, idx), w)
                        for k, (j, i) in EFFECTS.items():
                            one["gain_" + k] = one["r2_" + j] - one["r2_" + i]
                        clips.append(
                            dict(network=name, layer=layer, family=f, clip=a, alpha=row["alpha"], **one)
                        )
    pd.DataFrame(clips).to_csv(V4 / "network_clip_qc.csv", index=False)
    pd.DataFrame(scores).to_csv(V4 / "layer_scores.csv", index=False)
