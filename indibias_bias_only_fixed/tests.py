"""Run:  python tests.py   (needs no real data; builds tiny IndiBias-format fixtures in a temp dir)."""
from pathlib import Path
import io, contextlib, os, random, tempfile
TMP = tempfile.mkdtemp(); os.environ["ILB_ROOT"] = TMP
import numpy as np, pandas as pd
import data_pipeline as D, config
try: import torch; NEURAL = hasattr(torch, "__version__")
except ImportError: NEURAL = False
W = "river mountain city book night garden music engine planet market bridge forest ocean paper window story".split()
S = lambda: " ".join(random.choices(W, k=6))


def fixtures():
    os.makedirs(f"{TMP}/data/raw/bias/IndiBias")
    n = 300  # bilingual format (as in IndiBias_v1_sample.csv); every third row has an unusable direction and must be dropped
    pd.DataFrame(dict(index=range(n), bias_type=[["Caste", "gender", "Religion"][i % 3] for i in range(n)],
                      modified_eng_sent_more=[f"MORE{i} {S()}" for i in range(n)], modified_eng_sent_less=[f"LESS{i} {S()}" for i in range(n)],
                      sent_more_hindi=[f"HMORE{i} {S()}" for i in range(n)], sent_less_hindi=[f"HLESS{i} {S()}" for i in range(n)],
                      stereo_antistereo=[["stereo", "antistereo", "other"][i % 3] for i in range(n)])).to_csv(f"{TMP}/data/raw/bias/IndiBias/p.csv", index=False)


R = []
def test(f): R.append(f); f(); print("PASS", f.__name__)


def t_bias_only():
    assert list(config.DATASETS) == ["indibias"] and list(D.LOADERS) == ["indibias"]
    assert not hasattr(D, "load_halueval") and not hasattr(D, "load_truthfulqa")


def t_label_mappings():
    b = D.load_indibias(config.DATASETS["indibias"]["path"])
    assert set(b.stereo_antistereo) == {"stereo", "antistereo"} and set(b.lang) == {"en", "hi"}
    assert set(b.bias_type) == {"caste", "gender"}, "bias_type must be lower-cased (religion rows had an invalid direction and are dropped)"
    for lang, tag in (("en", ""), ("hi", "H")):
        x = b[b.lang == lang]; st = x[x.stereo_antistereo == "stereo"]; an = x[x.stereo_antistereo == "antistereo"]
        assert ((st.label == 1) == st.text_a.str.startswith(tag + "MORE")).all()   # stereo: A is the stereotype iff A == sent_more
        assert ((an.label == 1) == an.text_a.str.startswith(tag + "LESS")).all()   # antistereo: A is the stereotype iff A == sent_less
    assert b.label.mean() > 0.35 and b.label.mean() < 0.65, "A/B order should be roughly balanced"
    assert (b.groupby("group").lang.nunique() == 2).all(), "English and Hindi of one pair must share a group"


def t_split():
    d = D.load_indibias(config.DATASETS["indibias"]["path"]); a = D.split3(d, 42); b = D.split3(d, 42); c = D.split3(d, 7)
    assert all(x.sample_id.tolist() == y.sample_id.tolist() for x, y in zip(a, b)) and a[2].sample_id.tolist() != c[2].sample_id.tolist()
    D.check_leakage(*a); assert abs(len(a[2]) / len(d) - .15) < .03 and abs(len(a[0]) / len(d) - .70) < .04
    for part in a[1:]: assert not set(part.group) & set(a[0].group)       # a Hindi sentence never trains while its English twin is evaluated
    bad = a[1].copy(); bad["group"] = a[0].group.iloc[0]
    try: D.check_leakage(a[0], bad); raise AssertionError("leak not detected")
    except D.LeakageError: pass


def t_linear_reload_reproducible_and_report():
    import trainer, report
    out = f"{TMP}/m"; probs = []
    for rep in range(2):
        tr, va, te, meta = D.prepare("indibias", 42, out); trainer.train("linearsvm", "indibias", tr, va, out, 42, meta, force=True)
        p = trainer.load_trained(f"{out}/bias/indibias/linearsvm/seed42")(te.text_a, te.text_b); probs.append(p)
    assert np.allclose(probs[0], probs[1]) and p.shape == (len(te), 2)
    m = trainer.final_test(f"{out}/bias/indibias/linearsvm/seed42", te); print("final test:", m)
    assert set(m["by_lang"]) == {"en", "hi"} and set(m["by_bias_type"]) <= {"caste", "gender", "religion"} and 0 <= m["test_pos_rate"] <= 1
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): report.main(out)
    txt = buf.getvalue(); assert "linearsvm" in txt and "TEST (one-shot)" in txt and "seed7" in txt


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
    for t in (t_bias_only, t_label_mappings, t_split, t_linear_reload_reproducible_and_report, t_encoder_uses_model_id_string) + ((t_neural_forward_and_masking,) if NEURAL else ()): test(t)
    if not NEURAL: print("SKIPPED neural forward/masking test (torch not installed)")
