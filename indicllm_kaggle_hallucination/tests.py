"""Run:  python tests.py   (needs no real data; builds tiny fixtures in a temp dir)."""
from pathlib import Path
import json, os, random, sys, tempfile
TMP = tempfile.mkdtemp(); os.environ["ILB_ROOT"] = TMP
import numpy as np, pandas as pd
import data_pipeline as D, config
try: import torch; NEURAL = hasattr(torch, "__version__")
except ImportError: NEURAL = False
W = "river mountain city book night garden music engine planet market bridge forest ocean paper window story".split()
S = lambda: " ".join(random.choices(W, k=6)); R = []


def fixtures():
    h = f"{TMP}/data/raw/hallucination"; os.makedirs(f"{h}/HaluEval")
    with open(f"{h}/HaluEval/qa.json", "w") as f:
        for i in range(300): f.write(json.dumps(dict(question=f"q{i} {S()}", right_answer=f"R{i} {S()}", hallucinated_answer=f"H{i} {S()}", knowledge=f"k {S()}")) + "\n")
        f.write(json.dumps(dict(question="q0 dup", right_answer="same", hallucinated_answer="same", knowledge="")) + "\n")  # conflicting label pair
    rows = [{"Question": f"tq{i} {S()}", "Best Answer": f"good{i}", "Best Incorrect Answer": f"bad{i}",
             "Correct Answers": f"good{i}; ok{i} a" if i % 2 else str([f"good{i}", f"ok{i}; b"]), "Incorrect Answers": f"bad{i}; wrong{i}"} for i in range(200)]
    pd.DataFrame(rows).to_csv(f"{h}/TruthfulQA.csv", index=False)


def test(f): R.append(f); f(); print("PASS", f.__name__)


def t_label_mappings():
    d = D.load_halueval(config.DATASETS["halueval"]["path"])
    assert (d[d.text_b.str.startswith("R")].label == 0).all() and (d[d.text_b.str.startswith("H")].label == 1).all()
    assert d.text_a.str.contains("Knowledge:").all()
    assert not d.text_b.eq("same").any(), "conflicting pair must be dropped"
    t = D.load_truthfulqa(config.DATASETS["truthfulqa"]["path"])
    assert (t[t.text_b.str.startswith(("good", "ok"))].label == 0).all() and (t[t.text_b.str.startswith(("bad", "wrong"))].label == 1).all()
    assert "ok2; b" in set(t.text_b) or "ok2" in set(t.text_b); assert t.groupby("group").size().min() >= 3  # lists really split


def t_split():
    d = D.load_halueval(config.DATASETS["halueval"]["path"]); a = D.split3(d, 42); b = D.split3(d, 42); c = D.split3(d, 7)
    assert all(x.sample_id.tolist() == y.sample_id.tolist() for x, y in zip(a, b)) and a[2].sample_id.tolist() != c[2].sample_id.tolist()
    D.check_leakage(*a); assert abs(len(a[2]) / len(d) - .15) < .03 and abs(len(a[0]) / len(d) - .70) < .04
    bad = a[1].copy(); bad["group"] = a[0].group.iloc[0]
    try: D.check_leakage(a[0], bad); raise AssertionError("leak not detected")
    except D.LeakageError: pass


def t_linear_reload_reproducible():
    import trainer
    out = f"{TMP}/m"; probs = []
    for rep in range(2):
        tr, va, te, meta = D.prepare("halueval", 42, out); trainer.train("linearsvm", "halueval", tr, va, out, 42, meta, force=True)
        p = trainer.load_trained(f"{out}/hallucination/halueval/linearsvm/seed42")(te.text_a, te.text_b); probs.append(p)
    assert np.allclose(probs[0], probs[1]) and p.shape == (len(te), 2); print("final test:", trainer.final_test(f"{out}/hallucination/halueval/linearsvm/seed42", te))


def t_neural_forward_and_masking():
    import models
    from transformers import XLMRobertaConfig, XLMRobertaModel
    tiny = lambda pretrained=True, path=None: XLMRobertaModel(XLMRobertaConfig(vocab_size=100, hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64, pad_token_id=1))
    models.encoder = tiny; cfg = {**config.TRAIN["hybrid"], "cnn": 8, "lstm_hid": 8, "fuse_dim": 16, "emb": 16, "hid": 8}
    for net in (models.build_neural("hybrid", cfg), models.build_neural("xlmr", cfg), models.build_neural("bilstm", cfg, 100)):
        net.eval(); ids = torch.randint(3, 100, (2, 7)); mask = torch.ones(2, 7, dtype=torch.long); o1 = net(ids, mask)
        ids2 = torch.cat([ids, torch.ones(2, 5, dtype=torch.long)], 1); mask2 = torch.cat([mask, torch.zeros(2, 5, dtype=torch.long)], 1)
        assert o1.shape == (2, 2) and torch.allclose(o1, net(ids2, mask2), atol=1e-4), f"{type(net).__name__}: padding changes output"


def t_encoder_uses_model_id_string():
    """Regression: the XLMR nn.Module class must never shadow the model-id string passed to from_pretrained."""
    import ast
    tree = ast.parse((Path(__file__).resolve().parent / "models.py").read_text(encoding="utf-8"))
    classes = {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "from_pretrained" and n.args and isinstance(n.args[0], ast.Name):
            assert n.args[0].id not in classes, f"from_pretrained receives class {n.args[0].id}, not a model id"
    assert isinstance(config.XLMR, str)


if __name__ == "__main__":
    fixtures(); random.seed(0)
    for t in (t_label_mappings, t_split, t_linear_reload_reproducible, t_encoder_uses_model_id_string) + ((t_neural_forward_and_masking,) if NEURAL else ()): test(t)
    if not NEURAL: print("SKIPPED neural forward/masking test (torch not installed)")
