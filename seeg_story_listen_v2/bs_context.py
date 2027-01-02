"""Offline Chinese GPT-2 and shared, strictly training-family PCA projections."""
import itertools
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from bs_config import MODELS, CACHE, QC, N_PC, SUBJECTS, check, status, available, read_events

LAYERS = range(1,13)


def checkpoint():
    override = os.getenv("CHINESE_GPT2")
    candidates = [Path(override)] if override else [p.parent for p in MODELS.rglob("config.json")]
    valid = []
    for path in candidates:
        try:
            cfg = json.loads((path/"config.json").read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(cfg, dict):
            continue
        if (cfg.get("model_type") == "gpt2" and cfg.get("n_layer") == 12 and
            cfg.get("n_embd") == 768 and cfg.get("vocab_size") == 21128 and
            (path/"vocab.txt").is_file() and
            any((path/f).is_file() for f in ("model.safetensors","pytorch_model.bin",
                "model.safetensors.index.json","pytorch_model.bin.index.json"))):
            valid.append(path)
    preferred = [p for p in valid if "gpt2-chinese-cluecorpussmall" in str(p).lower()]
    found = preferred or valid
    check(len(found)==1, f"Set CHINESE_GPT2 in job 02 to the exact checkpoint folder. Found {found}")
    return found[0]


def extract(events):
    import torch
    import transformers
    from transformers import GPT2Model
    folder = checkpoint()
    check(torch.cuda.is_available(), "Job 02 needs a GPU and a CUDA-enabled torch build")
    model, info = GPT2Model.from_pretrained(str(folder), local_files_only=True, output_loading_info=True)
    check(not info.get("missing_keys") and not info.get("mismatched_keys"),
          f"Incomplete checkpoint {info}")
    model.eval().to("cuda")
    vocab = (folder/"vocab.txt").read_text(encoding="utf-8-sig").splitlines()
    ids = {v:i for i,v in enumerate(vocab)}
    check(len(vocab)==model.config.vocab_size, "Vocabulary and weights disagree")
    report = dict(path=str(folder), torch=torch.__version__, transformers=transformers.__version__,
                  gpu=torch.cuda.get_device_name(), tokens={})
    for clip, d in events.groupby("clip", sort=False):
        # One validated Han character per vocabulary ID. No separators or adjacent-clip context.
        tokens = [ids.get(ch, -1) for ch in d.char]
        check(min(tokens)>=0 and len(tokens)<=model.config.n_positions, f"OOV or length in {clip}")
        x = torch.tensor([tokens], device="cuda")
        with torch.inference_mode():
            h = model(input_ids=x, use_cache=False, output_hidden_states=True, return_dict=True)
            z = torch.stack([h.hidden_states[k][0] for k in LAYERS]).float().cpu().numpy()
            if not report["tokens"]:
                short = model(input_ids=x[:,:50], use_cache=False).last_hidden_state
                check(torch.allclose(short, h.last_hidden_state[:,:50], atol=2e-3, rtol=2e-3),
                      "Causal prefix check failed")
        check(z.shape==(12,len(d),768) and np.isfinite(z).all(), "Invalid hidden states")
        np.save(CACHE / f"{clip}_gpt.npy", z)
        report["tokens"][clip] = len(tokens)
        print("Embedded", clip, z.shape, flush=True)
    (QC / "gpt2.json").write_text(json.dumps(report, indent=2))


def pc_file(train, layer):
    return CACHE / ("pc_%02d_" % layer + "-".join(sorted(train)) + ".npy")


def training_sets():
    sets = set()
    for subject in (None, "sub011"):
        tab = available(subject)
        all_families = set(tab.loc[tab.role=="natural","family"])
        for n in (1,2):
            for hold in itertools.combinations(all_families,n):
                sets.add(tuple(sorted(all_families-set(hold))))
    return sorted(sets)


def project(x, fam, plans, layer):
    """The same training split is shared across listeners. No test moments enter the PCA."""
    moments = {}
    for name in np.unique(fam):
        a = x[fam==name]
        moments[name] = (len(a),a.sum(0),a.T @ a)
    for train in plans:
        n, s, g = [sum(v) for v in zip(*(moments[k] for k in train))]
        vals, vec = eigh(g - np.outer(s,s)/n, subset_by_index=(x.shape[1]-N_PC, x.shape[1]-1))
        check(vals.min()>1e-9, "Degenerate training PCA")
        z = (x - s/n) @ vec[:,::-1] / np.sqrt(vals[::-1]/n)
        np.save(pc_file(train,layer), z.astype("f4"))


if __name__ == "__main__":
    status("audit")
    status("context","RUNNING")
    for sub in SUBJECTS:
        status(sub+"_fit","PENDING")
    events = read_events()
    extract(events)
    plans = training_sets()
    for layer in LAYERS:
        x = np.concatenate([np.load(CACHE / f"{clip}_gpt.npy", mmap_mode="r")[layer-1]
                            for clip in events["clip"].unique()]).astype(float)
        project(x, events.family.to_numpy(), plans, layer)
        print("Projected", layer, "training sets", len(plans), flush=True)
    status("context","COMPLETE")
