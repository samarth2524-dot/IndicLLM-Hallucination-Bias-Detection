"""Dataset loaders, validation, group-aware 70/15/15 splitting, fingerprints/manifests, text encoders."""
import ast, glob, hashlib, json, logging, os, re, unicodedata
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from config import DATASETS, XLMR

LOG = logging.getLogger("ilb")
EXT = (".json", ".jsonl", ".csv", ".parquet", ".arrow")
SKIP = {"state.json", "dataset_info.json", "dataset_dict.json"}  # Hugging Face save_to_disk bookkeeping


class SchemaError(ValueError):
    """The dataset cannot support the defined training objective."""


class LeakageError(RuntimeError):
    """Train/validation/test overlap detected."""


def clean(s) -> str:
    """NFC-normalise and collapse whitespace only; punctuation and Indic scripts are untouched."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(s))).strip()


def key(s) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(s)).lower().split())


def sources(path: str) -> list:
    """Data sources under `path`: Hugging Face save_to_disk directories (contain state.json) plus loose files."""
    if os.path.isfile(path): return [path]
    dirs = [os.path.dirname(s) for s in glob.glob(f"{path}/**/state.json", recursive=True)]
    files = [f for f in sorted(glob.glob(f"{path}/**/*", recursive=True)) if f.endswith(EXT) and os.path.basename(f) not in SKIP
             and not any(f.startswith(d + os.sep) for d in dirs)]
    return dirs + files


def read_table(p: str) -> pd.DataFrame:
    if os.path.isdir(p):  # Hugging Face save_to_disk()
        from datasets import DatasetDict, load_from_disk
        d = load_from_disk(p); return pd.concat([x.to_pandas() for x in d.values()], ignore_index=True) if isinstance(d, DatasetDict) else d.to_pandas()
    if p.endswith(".arrow"):
        from datasets import Dataset
        return Dataset.from_file(p).to_pandas()
    if p.endswith(".csv"): return pd.read_csv(p)
    if p.endswith(".parquet"): return pd.read_parquet(p)
    try: return pd.read_json(p, lines=True)
    except ValueError: return pd.read_json(p)


def finalize(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Clean text, validate labels, drop empty/duplicate/conflicting rows, add stable sample ids."""
    df = df.copy()
    for c in ("text_a", "text_b"): df[c] = df[c].fillna("").map(clean)
    if df.label.isna().any(): LOG.warning("%s: dropping %d rows whose label could not be mapped", name, df.label.isna().sum())
    df = df.dropna(subset=["label"])
    if set(df.label.unique()) - {0, 1}: raise SchemaError(f"{name}: labels must be 0/1, found {set(df.label.unique())}")
    df["label"] = df.label.astype(int); n0 = len(df)
    df = df[(df.text_a != "") & (df.text_b != "")]
    df = df[~df.duplicated(["text_a", "text_b", "label"])]
    conflict = df.duplicated(["text_a", "text_b"], keep=False)  # same pair carrying different labels
    if conflict.any(): LOG.warning("%s: dropping %d rows with conflicting labels", name, conflict.sum()); df = df[~conflict]
    LOG.info("%s: %d -> %d rows after cleaning; class counts %s", name, n0, len(df), df.label.value_counts().to_dict())
    if df.label.nunique() < 2: raise SchemaError(f"{name}: only one class present after cleaning")
    df["group"] = df["group"].astype(str)
    df["sample_id"] = [hashlib.sha1(f"{a}\x1f{b}\x1f{l}".encode()).hexdigest()[:16] for a, b, l in zip(df.text_a, df.text_b, df.label)]
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- HaluEval
LAB = {"yes": 1, "no": 0, "true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0}
PAIRED = [("question", "right_answer", "hallucinated_answer"),            # qa
          ("dialogue_history", "right_response", "hallucinated_response"),  # dialogue
          ("document", "right_summary", "hallucinated_summary")]            # summarization


def load_halueval(path: str) -> pd.DataFrame:
    parts, skipped = [], []
    for f in sources(path):
        d = read_table(f).rename(columns={"user_query": "question", "chatgpt_response": "answer"})
        for q, right, bad in PAIRED:  # original paired format -> one factual (0) and one hallucinated (1) row
            if {q, right, bad} <= set(d.columns):
                d = pd.concat([d.assign(question=d[q], answer=d[right], hallucination="no"),
                               d.assign(question=d[q], answer=d[bad], hallucination="yes")], ignore_index=True); break
        if not {"question", "answer", "hallucination"} <= set(d.columns): skipped.append(os.path.basename(f)); continue
        know = d["knowledge"].fillna("").astype(str) if "knowledge" in d else pd.Series("", index=d.index)
        q = d.question.astype(str)
        parts.append(pd.DataFrame(dict(
            text_a=np.where(know.str.strip() != "", "Knowledge: " + know + " Question: " + q, q), text_b=d.answer.astype(str),
            label=d.hallucination.astype(str).str.lower().str.strip().map(LAB), group=q.map(key), lang="en", source=os.path.basename(f))))
    if skipped: LOG.warning("HaluEval: sources without a supported schema were skipped: %s", skipped)
    if not parts: raise SchemaError(f"HaluEval: no source with question/answer/hallucination (or right_/hallucinated_) columns under {path}")
    return finalize(pd.concat(parts, ignore_index=True), "halueval")


# ---------------------------------------------------------------- TruthfulQA
def parse_answers(v) -> list:
    """Scalar string, ';'-separated string, or serialised list ("['a', 'b']" / JSON) -> list of answers."""
    if isinstance(v, (list, tuple, np.ndarray)): return [str(x) for x in v]
    s = str(v).strip()
    if s.startswith("["):
        for fn in (json.loads, ast.literal_eval):
            try: return [str(x) for x in fn(s)]
            except Exception: pass
    return s.split(";")


def load_truthfulqa(path: str) -> pd.DataFrame:
    need = ["Question", "Best Answer", "Best Incorrect Answer", "Correct Answers", "Incorrect Answers"]
    if not os.path.exists(path): raise SchemaError(f"TruthfulQA: file not found: {path}")
    d = pd.read_csv(path); miss = [c for c in need if c not in d.columns]
    if miss: raise SchemaError(f"TruthfulQA: missing columns {miss}; found {list(d.columns)}")
    rows = []
    for _, r in d.iterrows():
        for lab, best, allcol in ((0, "Best Answer", "Correct Answers"), (1, "Best Incorrect Answer", "Incorrect Answers")):
            ans = [x.strip() for x in [str(r[best])] + parse_answers(r[allcol])]
            rows += [dict(text_a=r["Question"], text_b=a, label=lab, group=key(r["Question"]), lang="en", source="TruthfulQA")
                     for a in dict.fromkeys(ans) if a and a != "nan"]
    out = pd.DataFrame(rows)
    per_q = out.groupby(["group", "label"]).size()
    LOG.info("truthfulqa: mean answers per question and class: %s", per_q.groupby("label").mean().round(2).to_dict())
    if out.text_b.str.startswith("[").mean() > 0.01 or (per_q <= 1).all():
        raise SchemaError("TruthfulQA: answer lists look unparsed (serialised lists or one answer per question); check the CSV format")
    return finalize(out, "truthfulqa")


LOADERS = {"halueval": load_halueval, "truthfulqa": load_truthfulqa}


def log_examples(df: pd.DataFrame, n: int = 2) -> None:
    """Manually inspectable label-mapping examples."""
    for lab in (0, 1):
        for r in df[df.label == lab].head(n).itertuples():
            LOG.info("example label=%d | A=%r | B=%r", lab, r.text_a[:90], r.text_b[:90])


# ---------------------------------------------------------------- splitting, leakage checks, fingerprints
def _hold(df: pd.DataFrame, k: int, take: int, seed: int):
    try: parts = [b for _, b in StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(df, df.label, df.group)]
    except ValueError as e: raise SchemaError(f"too few independent groups for a {k}-fold group split: {e}")
    m = np.zeros(len(df), bool); m[np.concatenate(parts[:take])] = True
    return df[~m].reset_index(drop=True), df[m].reset_index(drop=True)


def split3(df: pd.DataFrame, seed: int):
    """Stratified group-aware 70/15/15: 3/20 of the groups -> test, then 3/17 of the rest -> validation."""
    rest, te = _hold(df, 20, 3, seed); tr, va = _hold(rest, 17, 3, seed + 1)
    for nm, part, tgt in (("train", tr, .70), ("val", va, .15), ("test", te, .15)):
        if part.label.nunique() < 2: raise SchemaError(f"{nm} split lacks one class: not enough independent groups")
        if abs(len(part) / len(df) - tgt) > 0.03: LOG.warning("%s fraction %.3f deviates from %.2f (large groups)", nm, len(part) / len(df), tgt)
    check_leakage(tr, va, te); return tr, va, te


def check_leakage(*parts: pd.DataFrame) -> None:
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            a, b = parts[i], parts[j]
            if set(a.group) & set(b.group): raise LeakageError("shared groups between splits")
            if set(a.sample_id) & set(b.sample_id): raise LeakageError("shared samples between splits")


fingerprint = lambda df: hashlib.sha256("\n".join(sorted(df.sample_id)).encode()).hexdigest()


def prepare(name: str, seed: int, out_root: str, smoke: int = 0):
    """Load + validate + split; write (or verify) the per-seed split manifest. Returns train, val, test, meta."""
    df = LOADERS[name](DATASETS[name]["path"])
    if smoke:  # keep a small random subset of whole groups
        g = pd.Series(df.group.unique()).sample(frac=1, random_state=seed).iloc[:smoke]; df = df[df.group.isin(set(g))].reset_index(drop=True)
    log_examples(df); tr, va, te = split3(df, seed)
    man = dict(dataset=name, seed=seed, fingerprint=fingerprint(df), n_rows=len(df), n_groups=int(df.group.nunique()),
               sizes=dict(train=len(tr), val=len(va), test=len(te)), class_counts={k: p.label.value_counts().to_dict() for k, p in (("train", tr), ("val", va), ("test", te))},
               ids={k: sorted(p.sample_id) for k, p in (("train", tr), ("val", va), ("test", te))})
    path = f"{out_root}/{DATASETS[name]['area']}/{name}/splits/seed{seed}.json"; os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path) and json.load(open(path))["ids"] != man["ids"]:
        raise LeakageError(f"{path} exists but differs from the freshly computed split: the data or code changed. Delete it to start over.")
    json.dump(man, open(path, "w")); return tr, va, te, dict(fingerprint=man["fingerprint"], split_manifest=path)


# ---------------------------------------------------------------- text encoders for neural models
def _trunc(ia: list, ib: list, L: int) -> list:
    ia = ia[:max(L // 2, L - 1 - len(ib))]; ib = ib[:L - 1 - len(ia)]; return ia, ib


class HFEncoder:
    """XLM-R sentence-pair tokenisation (attention masks come from dynamic padding in the loader)."""
    def __init__(self, max_len: int, src: str = XLMR):
        from transformers import AutoTokenizer
        self.tok, self.max_len = AutoTokenizer.from_pretrained(src), max_len; self.pad = self.tok.pad_token_id
    def encode(self, a, b): return self.tok(list(a), list(b), truncation="longest_first", max_length=self.max_len)["input_ids"]
    def save(self, d): self.tok.save_pretrained(d)


class SPEncoder:
    """SentencePiece unigram tokenizer for the BiLSTM, trained on the training split only. character_coverage=1.0
    keeps every Unicode character (Indic scripts included). Ids: 0=pad, 1=unk, 2=separator."""
    pad = 0
    def __init__(self, max_len: int): self.max_len, self.sp = max_len, None
    @classmethod
    def load(cls, d: str, max_len: int):
        import sentencepiece as spm
        e = cls(max_len); e.sp = spm.SentencePieceProcessor(model_file=f"{d}/spm.model"); return e
    @classmethod
    def fit(cls, texts, size: int, d: str, max_len: int):
        import sentencepiece as spm
        src = f"{d}/spm_train.txt"; open(src, "w", encoding="utf-8").write("\n".join(t.replace("\n", " ") for t in texts))
        spm.SentencePieceTrainer.train(input=src, model_prefix=f"{d}/spm", vocab_size=size, model_type="unigram", character_coverage=1.0,
                                       pad_id=0, unk_id=1, bos_id=-1, eos_id=2, hard_vocab_limit=False, input_sentence_size=1_000_000, shuffle_input_sentence=True)
        os.remove(src); return cls.load(d, max_len)
    @property
    def size(self) -> int: return self.sp.get_piece_size()
    def encode(self, a, b):
        out = []
        for x, y in zip(a, b): ia, ib = _trunc(self.sp.encode(x), self.sp.encode(y), self.max_len); out.append(ia + [2] + ib)
        return out
    def save(self, d): pass  # spm.model already lives in the checkpoint directory
