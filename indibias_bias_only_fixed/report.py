"""Summarise finished IndiBias runs: validation macro-F1 per seed, mean/std, and warnings for near-chance or collapsed runs.
Missing seeds are shown as '-' (run not finished), never silently averaged in. Test numbers appear only if --final_test was run."""
import json, os
import numpy as np
from config import MODEL_NAMES, SEEDS

CHANCE = 0.50   # balanced binary task


def _load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def main(out_root: str) -> None:
    base = f"{out_root}/bias/indibias"
    print(f"{'model':<10}" + "".join(f"{'seed' + str(s):>9}" for s in SEEDS) + f"{'mean':>8}{'std':>7}   notes")
    for m in MODEL_NAMES:
        vals, notes = [], []
        for s in SEEDS:
            c = _load(f"{base}/{m}/seed{s}/train_config.json")
            if not c: vals.append(None); continue
            b = c["best"]; v = b["val_macro_f1"]; vals.append(v)
            pr = b.get("val_pos_rate")
            if (pr is not None and (pr < 0.1 or pr > 0.9)) or (pr is None and v < 0.40):
                notes.append(f"seed{s}: collapsed to one class")      # one-class predictor on balanced data scores ~0.33
            elif v < CHANCE + 0.03:
                notes.append(f"seed{s}: ~chance")
        done = [v for v in vals if v is not None]
        mean = f"{np.mean(done):.4f}" if done else "-"; std = f"{np.std(done, ddof=1):.4f}" if len(done) > 1 else "-"
        print(f"{m:<10}" + "".join(f"{(f'{v:.4f}' if v is not None else '-'):>9}" for v in vals) + f"{mean:>8}{std:>7}   {'; '.join(notes)}")
    print("\nNote: validation sets here are small, so differences of a few points between models are within noise; "
          "judge models by mean over all seeds, and use the test split (--final_test) once, at the end.")
    rows = []
    for m in MODEL_NAMES:
        for s in SEEDS:
            t = _load(f"{base}/{m}/seed{s}/test_metrics.json")
            if t: rows.append((m, s, t))
    if rows:
        print("\nTEST (one-shot)"); [print(f"{m:<10} seed{s:<3} macro_f1={t['test_macro_f1']:.4f} acc={t['test_acc']:.4f} n={t['n_test']}") for m, s, t in rows]
