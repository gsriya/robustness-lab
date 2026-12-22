"""Run the full experiment: 2 training methods x 5 seeds x 9 test conditions."""
import json
import statistics as st
import sys
import torch
from .attacks import fgsm, pgd
from .corruptions import blur, noise, occlude, rotate
from .data import load
from .metrics import accuracy, confused_pairs, ece
from .train import train

SEEDS = [0, 1, 2, 3, 4]
METHODS = {"standard": 0.0, "adv-trained": 0.1}


def conditions(model, x, y, seed):
    g = torch.Generator().manual_seed(100 + seed)
    return {
        "clean": x,
        "noise s=0.2": noise(x, 0.2, g),
        "noise s=0.4": noise(x, 0.4, g),
        "blur": blur(x),
        "occlusion 3x3": occlude(x, 3, g),
        "rotate 20deg": rotate(x, 20),
        "FGSM e=0.1": fgsm(model, x, y, 0.1),
        "PGD e=0.1": pgd(model, x, y, 0.1),
        "PGD e=0.2": pgd(model, x, y, 0.2),
    }


def main(seeds=SEEDS, epochs=15):
    xtr, ytr, xte, yte = load()
    raw = {m: {} for m in METHODS}
    pairs = {}
    for m, eps in METHODS.items():
        for s in seeds:
            model = train(xtr, ytr, s, epochs, eps)
            for name, xc in conditions(model, xte, yte, s).items():
                with torch.no_grad():
                    out = model(xc)
                r = raw[m].setdefault(name, {"acc": [], "ece": []})
                r["acc"].append(accuracy(out, yte))
                r["ece"].append(ece(out, yte))
                if s == seeds[0] and name == "PGD e=0.1":
                    pairs[m] = confused_pairs(out, yte)
    summary = {m: {c: {k: [round(st.mean(v), 4), round(st.stdev(v) if len(v) > 1 else 0.0, 4)]
                       for k, v in r.items()} for c, r in conds.items()} for m, conds in raw.items()}
    return summary, pairs


def table(summary):
    lines = ["| condition | standard acc | adv-trained acc | standard ECE | adv-trained ECE |", "|---|---|---|---|---|"]
    for c in summary["standard"]:
        a, b = summary["standard"][c], summary["adv-trained"][c]
        f = lambda v: f"{v[0]:.3f} ± {v[1]:.3f}"
        lines.append(f"| {c} | {f(a['acc'])} | {f(b['acc'])} | {f(a['ece'])} | {f(b['ece'])} |")
    return "\n".join(lines)


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    summary, pairs = main(seeds=[0, 1] if quick else SEEDS, epochs=5 if quick else 15)
    print(table(summary))
    print("most confused (true -> predicted) under PGD e=0.1, seed 0:", pairs)
    if not quick:
        with open("results.json", "w") as f:
            json.dump({"summary": summary, "pgd_confusions_seed0": {k: [[list(p), n] for p, n in v] for k, v in pairs.items()}}, f, indent=1)
