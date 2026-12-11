"""Common training interface for all five models (IndiBias): tuning, loops, validation, early stopping, resume, checkpoints."""
import gc, json, logging, math, os, random, time
import joblib, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader
from config import DATASETS, TRAIN
from data_pipeline import HFEncoder, SPEncoder
from models import PairTfidf, build_neural, make_linear

LOG = logging.getLogger("ilb")
mf1 = lambda y, p: f1_score(y, p, average="macro", labels=[0, 1], zero_division=0)


def seed_all(s: int) -> None:
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def dump(obj, path: str) -> None: json.dump(obj, open(path, "w"), indent=1, default=str, ensure_ascii=False)


def sgkf(y, g, k: int, seed: int) -> list:
    """Stratified group-aware folds (no group on both sides of a fold)."""
    return list(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, g))


# ---------------------------------------------------------------- Models 1 & 2 (hyper-parameters tuned on train only)
def fit_linear(name, C, X, y, g, seed):
    return make_linear(name, C, sgkf(y, g, 3, seed) if name == "linearsvm" else None).fit(X, y)  # group-aware calibration folds


def train_linear(name, tr, va, cfg, out, seed):
    vec = PairTfidf(cfg["max_features"]).fit(tr.text_a, tr.text_b)
    Xtr, Xva = vec.transform(tr.text_a, tr.text_b), vec.transform(va.text_a, va.text_b); y, g = tr.label.values, tr.group.values
    folds, cv = sgkf(y, g, cfg["cv_folds"], seed), {}
    for C in cfg["C_grid"]:  # C chosen by grouped CV macro-F1 inside the TRAINING split; validation is not used
        cv[C] = float(np.mean([mf1(y[b], fit_linear(name, C, Xtr[a], y[a], g[a], seed).predict(Xtr[b])) for a, b in folds])); LOG.info("%s C=%s cv_macro_f1=%.4f", name, C, cv[C])
    C = max(cv, key=cv.get); clf = fit_linear(name, C, Xtr, y, g, seed); pv, pt = clf.predict_proba(Xva), clf.predict_proba(Xtr)
    joblib.dump(dict(vec=vec, clf=clf), f"{out}/model.joblib")
    best = dict(best_C=C, cv_macro_f1=cv[C], train_loss=log_loss(y, pt, labels=[0, 1]), val_loss=log_loss(va.label, pv, labels=[0, 1]),
                val_macro_f1=mf1(va.label, pv.argmax(1)), val_acc=accuracy_score(va.label, pv.argmax(1)), val_pos_rate=float((pv.argmax(1) == 1).mean()))
    return [dict(C=c, cv_macro_f1=v) for c, v in cv.items()] + [best], best


# ---------------------------------------------------------------- Models 3-5
def make_loader(enc, df, bs, shuffle):
    data = list(zip(enc.encode(df.text_a, df.text_b), df.label))
    def collate(batch):  # padding-aware batching + attention mask
        L = max(len(i) for i, _ in batch); ids = torch.full((len(batch), L), enc.pad, dtype=torch.long); mask = torch.zeros(len(batch), L, dtype=torch.long)
        for k, (i, _) in enumerate(batch): ids[k, :len(i)] = torch.tensor(i); mask[k, :len(i)] = 1
        return ids, mask, torch.tensor([y for _, y in batch])
    return DataLoader(data, batch_size=bs, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def predict(model, loader, dev, lossf=None):
    model.eval(); probs, ys, tl = [], [], 0.
    for ids, mask, y in loader:
        ids, mask, y = ids.to(dev), mask.to(dev), y.to(dev)
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"): lg = model(ids, mask).float()
        if lossf: tl += lossf(lg, y).item() * len(y)
        probs.append(lg.softmax(-1).cpu().numpy()); ys.append(y.cpu().numpy())
    ys = np.concatenate(ys); return np.concatenate(probs), ys, tl / len(ys)


def rng_state(): return dict(py=random.getstate(), np=np.random.get_state(), t=torch.get_rng_state())


def set_rng(s):
    random.setstate(s["py"]); np.random.set_state(s["np"]); torch.set_rng_state(s["t"].cpu())


def train_neural(name, tr, va, cfg, out, seed):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "bilstm":
        texts = list(tr.text_a) + list(tr.text_b)  # tokenizer sees training text only
        enc = SPEncoder.load(out, cfg["max_len"]) if os.path.exists(f"{out}/spm.model") else SPEncoder.fit(texts, cfg["vocab"], out, cfg["max_len"])
        model = build_neural(name, cfg, enc.size)
    else: enc = HFEncoder(cfg["max_len"]); model = build_neural(name, cfg)
    model.to(dev); trl, val = make_loader(enc, tr, cfg["bs"], True), make_loader(enc, va, cfg["bs"] * 2, False)
    body = [p for n, p in model.named_parameters() if n.startswith("enc.")]; rest = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([dict(params=rest, lr=cfg["head_lr"])] + ([dict(params=body, lr=cfg["lr"])] if body else []), weight_decay=cfg["wd"])  # differential LRs
    acc = cfg["accum"]; steps = cfg["epochs"] * math.ceil(len(trl) / acc); warm = int(cfg["warmup"] * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / max(1, warm) if s < warm else max(0., (steps - s) / max(1, steps - warm)))
    cnt = np.bincount(tr.label, minlength=2)  # class-imbalance handling
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(cnt.sum() / (2 * np.maximum(cnt, 1)), dtype=torch.float, device=dev))
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda"); hist, best, bad, ep0 = [], None, 0, 0
    if os.path.exists(f"{out}/last.pt"):  # resume an interrupted run
        s = torch.load(f"{out}/last.pt", map_location=dev, weights_only=False); model.load_state_dict(s["m"]); opt.load_state_dict(s["o"])
        sched.load_state_dict(s["s"]); scaler.load_state_dict(s["sc"]); hist, best, bad, ep0 = s["h"], s["b"], s["bad"], s["ep"]; set_rng(s["rng"]); LOG.info("resumed from epoch %d", ep0)
    for ep in range(ep0, cfg["epochs"]):
        if bad >= cfg["patience"]: break
        model.train(); tl = tc = n = 0; opt.zero_grad()
        for i, (ids, mask, y) in enumerate(trl):
            ids, mask, y = ids.to(dev), mask.to(dev), y.to(dev)
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"): lg = model(ids, mask).float()
            loss = lossf(lg, y); scaler.scale(loss / acc).backward()  # gradient accumulation
            if (i + 1) % acc == 0 or i + 1 == len(trl):
                scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step()
            tl += loss.item() * len(y); tc += (lg.argmax(1) == y).sum().item(); n += len(y)
        pv, yv, vl = predict(model, val, dev, lossf)
        h = dict(epoch=ep + 1, train_loss=tl / n, train_acc=tc / n, val_loss=vl, val_macro_f1=mf1(yv, pv.argmax(1)), val_acc=accuracy_score(yv, pv.argmax(1)), val_pos_rate=float((pv.argmax(1) == 1).mean())); hist.append(h); LOG.info("%s %s", name, h)
        mon = cfg.get("monitor", "val_macro_f1"); better = best is None or (h[mon] < best[mon] if mon.endswith("loss") else h[mon] > best[mon])
        if better: best, bad = h, 0; torch.save(model.state_dict(), f"{out}/best.pt")  # best-validation checkpoint
        else: bad += 1
        torch.save(dict(m=model.state_dict(), o=opt.state_dict(), s=sched.state_dict(), sc=scaler.state_dict(), h=hist, b=best, bad=bad, ep=ep + 1, rng=rng_state()), f"{out}/last.pt")
    enc.save(out)
    if name != "bilstm": model.enc.config.save_pretrained(out)  # lets the checkpoint rebuild the encoder offline
    if os.path.exists(f"{out}/last.pt"): os.remove(f"{out}/last.pt")
    return hist, best


# ---------------------------------------------------------------- common entry points
def train(name, ds, tr, va, out_root, seed, meta, overrides=None, force=False):
    """Train one model for one dataset/seed using train+validation only. Completed runs are skipped (resume)."""
    cfg = {**TRAIN[name], **(overrides or {})}; out = f"{out_root}/{DATASETS[ds]['area']}/{ds}/{name}/seed{seed}"; os.makedirs(out, exist_ok=True)
    if os.path.exists(f"{out}/train_config.json") and not force: LOG.info("skip (already trained): %s", out); return json.load(open(f"{out}/train_config.json"))["best"]
    seed_all(seed); t0 = time.time()
    try: hist, best = (train_linear if name in ("logreg", "linearsvm") else train_neural)(name, tr, va, cfg, out, seed)
    finally: gc.collect(); torch.cuda.empty_cache()  # free GPU memory between runs
    dump(hist, f"{out}/history.json"); dump(DATASETS[ds]["labels"], f"{out}/label_map.json")
    dump(dict(model=name, dataset=ds, task=DATASETS[ds]["task"], seed=seed, cfg=cfg, n_train=len(tr), n_val=len(va), best=best, **meta,
              train_class_counts=tr.label.value_counts().to_dict(), val_class_counts=va.label.value_counts().to_dict(),
              train_sec=round(time.time() - t0, 1), device="cuda" if torch.cuda.is_available() else "cpu"), f"{out}/train_config.json")
    return best


def load_trained(path: str):
    """Rebuild any saved model from its folder alone; returns f(text_a_list, text_b_list) -> (n, 2) probabilities."""
    c = json.load(open(f"{path}/train_config.json")); name, cfg = c["model"], c["cfg"]
    if name in ("logreg", "linearsvm"):
        art = joblib.load(f"{path}/model.joblib"); return lambda a, b: art["clf"].predict_proba(art["vec"].transform(a, b))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "bilstm": enc = SPEncoder.load(path, cfg["max_len"]); model = build_neural(name, cfg, enc.size)
    else: enc = HFEncoder(cfg["max_len"], src=path); model = build_neural(name, cfg, pretrained=False, path=path)
    model.load_state_dict(torch.load(f"{path}/best.pt", map_location=dev)); model.to(dev).eval()
    return lambda a, b: predict(model, make_loader(enc, pd.DataFrame(dict(text_a=list(a), text_b=list(b), label=0)), cfg["bs"] * 2, False), dev)[0]


def final_test(path: str, te: pd.DataFrame) -> dict:
    """One-shot evaluation of a finished checkpoint on the untouched test split (refuses to run twice).
    Also reports accuracy per language and per bias category, and the share of class-1 predictions (collapse check)."""
    f = f"{path}/test_metrics.json"
    if os.path.exists(f): raise RuntimeError(f"{path}: test split already evaluated; test results must not be re-used for decisions")
    pred = load_trained(path)(te.text_a, te.text_b).argmax(1); y = te.label.values
    m = dict(test_macro_f1=mf1(y, pred), test_acc=accuracy_score(y, pred), n_test=len(te), test_pos_rate=float((pred == 1).mean()))
    for col in ("lang", "bias_type"):
        if col in te.columns:
            m[f"by_{col}"] = {}
            for k in sorted(te[col].astype(str).unique()):
                ix = np.where(te[col].astype(str).values == k)[0]; m[f"by_{col}"][k] = dict(n=int(len(ix)), acc=float(accuracy_score(y[ix], pred[ix])))
    dump(m, f); return m
