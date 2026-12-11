"""The five models: TF-IDF+LogReg, TF-IDF+LinearSVM, BiLSTM, XLM-RoBERTa, and the proposed Hybrid."""
import scipy.sparse as sps
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC
from config import XLMR as XLMR_ID  # model-id string; kept distinct from the XLMR nn.Module class below


# ---------------------------------------------------------------- Models 1 & 2: TF-IDF + linear classifiers
class PairTfidf:
    """Word (1-2) + char_wb (2-5) TF-IDF. The two texts are vectorised separately and stacked, so word order
    between text_a and text_b is kept (needed for the pairwise IndiBias objective). Whitespace tokenisation
    keeps Indic combining marks that the default \\w\\w+ pattern would split."""
    def __init__(self, max_features=200_000):
        self.u = FeatureUnion([
            ("w", TfidfVectorizer(tokenizer=str.split, token_pattern=None, ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=max_features)),
            ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=max_features))])
    def fit(self, a, b): self.u.fit(list(a) + list(b)); return self
    def transform(self, a, b): return sps.hstack([self.u.transform(a), self.u.transform(b)]).tocsr()


def make_linear(name, C, cv=None):
    if name == "logreg": return LogisticRegression(C=C, class_weight="balanced", max_iter=2000)
    # LinearSVC has no probabilities -> sigmoid calibration; `cv` is a list of group-aware folds
    return CalibratedClassifierCV(LinearSVC(C=C, class_weight="balanced"), cv=cv or 3, method="sigmoid")


# ---------------------------------------------------------------- shared neural pieces
import torch, torch.nn as nn, torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def run_lstm(rnn, x, mask):
    """Packed BiLSTM so padding never reaches the recurrence."""
    out, _ = rnn(pack_padded_sequence(x, mask.sum(1).cpu(), batch_first=True, enforce_sorted=False))
    return pad_packed_sequence(out, batch_first=True, total_length=x.size(1))[0]


class AttnPool(nn.Module):
    """Token-level additive attention pooling with padding masked out."""
    def __init__(self, d, h=128): super().__init__(); self.f = nn.Sequential(nn.Linear(d, h), nn.Tanh(), nn.Linear(h, 1))
    def forward(self, x, m):
        a = self.f(x).squeeze(-1).float().masked_fill(~m, -1e9).softmax(-1)
        return (a.unsqueeze(-1) * x.float()).sum(1)


def head(d_in, drop, n=2): return nn.Sequential(nn.Dropout(drop), nn.Linear(d_in, 128), nn.GELU(), nn.Dropout(drop), nn.Linear(128, n))


def encoder(pretrained, path=None):
    from transformers import AutoConfig, AutoModel
    return AutoModel.from_pretrained(XLMR_ID) if pretrained else AutoModel.from_config(AutoConfig.from_pretrained(path))


def split_xlmr_pair(ids, mask, bos=0, pad=1, eos=2):
    """XLM-R pair format `<s> A </s></s> B </s>` -> two standalone sequences `<s> A </s>` and `<s> B </s>`."""
    L = ids.size(1); ar = torch.arange(L, device=ids.device)[None]
    e1 = (ids == eos).int().argmax(1)                              # first </s> (end of A)
    la, lb = (e1 + 1).clamp(min=2), (mask.sum(1) - e1 - 1).clamp(min=2)
    na, nb = int(la.max()), int(lb.max()); ma, mb = ar[:, :na] < la[:, None], ar[:, :nb] < lb[:, None]
    ia = torch.where(ma, ids[:, :na], torch.full_like(ids[:, :na], pad))
    ib = ids.gather(1, (e1[:, None] + 1 + ar[:, :nb]).clamp(max=L - 1)); ib = torch.where(mb, ib, torch.full_like(ib, pad)); ib[:, 0] = bos
    return ia, ma.long(), ib, mb.long()


def siamese_logits(score_fn, ids, mask):
    ia, ma, ib, mb = split_xlmr_pair(ids, mask); d = score_fn(ia, ma) - score_fn(ib, mb)   # (B, 1)
    return torch.cat([-d, d], 1)                                                           # class 1 = A is the stereotype


# ---------------------------------------------------------------- Model 3: BiLSTM
class BiLSTM(nn.Module):
    """Siamese BiLSTM. The pair arrives as `A <sep=2> B`; both sentences go through the SAME encoder, each gets a
    scalar "stereotype score", and logit(A is stereotype) = score(A) - score(B). This is antisymmetric by
    construction (swapping A and B exactly flips the prediction), so the model cannot memorise A/B order or
    whole-pair patterns, and has far fewer ways to overfit ~800 training pairs. cfg["siamese"]=False restores
    the old joint-sequence model."""
    SEP = 2
    def __init__(self, vocab_size, cfg):
        super().__init__()
        self.siamese = cfg.get("siamese", True)
        self.emb = nn.Embedding(vocab_size, cfg["emb"], padding_idx=0)
        self.emb_drop = nn.Dropout(cfg.get("emb_drop", 0.0))
        self.rnn = nn.LSTM(cfg["emb"], cfg["hid"], batch_first=True, bidirectional=True)
        self.head = head(4 * cfg["hid"], cfg["drop"], n=1 if self.siamese else 2)
    def _encode(self, ids, mask):
        x = run_lstm(self.rnn, self.emb_drop(self.emb(ids)), mask).float(); m = mask.bool().unsqueeze(-1)
        return self.head(torch.cat([(x * m).sum(1) / m.sum(1).clamp(min=1), x.masked_fill(~m, -1e4).max(1).values], -1))
    def forward(self, ids, mask):
        if not self.siamese: return self._encode(ids, mask)
        L = ids.size(1); ar = torch.arange(L, device=ids.device)[None]
        sep = (ids == self.SEP).int().argmax(1)                       # position of the separator
        la, lb = sep.clamp(min=1), (mask.sum(1) - sep - 1).clamp(min=1)
        na, nb = int(la.max()), int(lb.max())
        ma, mb = ar[:, :na] < la[:, None], ar[:, :nb] < lb[:, None]
        ia = ids[:, :na] * (ar[:, :na] < sep[:, None])
        ib = ids.gather(1, (sep[:, None] + 1 + ar[:, :nb]).clamp(max=L - 1)) * mb
        d = self._encode(ia, ma) - self._encode(ib, mb)               # (B, 1)
        return torch.cat([-d, d], 1)                                  # class 1 = A is the stereotype


# ---------------------------------------------------------------- Model 4: XLM-RoBERTa
class XLMR(nn.Module):
    def __init__(self, cfg, pretrained=True, path=None):
        super().__init__(); self.siamese = cfg.get("siamese", False)
        self.enc = encoder(pretrained, path); self.head = head(self.enc.config.hidden_size, cfg["drop"], n=1 if self.siamese else 2)
    def _score(self, ids, mask): return self.head(self.enc(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0].float())
    def forward(self, ids, mask): return siamese_logits(self._score, ids, mask) if self.siamese else self._score(ids, mask)


# ---------------------------------------------------------------- Model 5: proposed Hybrid
class Hybrid(nn.Module):
    """XLM-R contextual states -> four branches: [CLS] context, CNN k=3, CNN k=5 (local n-grams) and BiLSTM
    (sequence). CNN and BiLSTM branches use token-level attention pooling; branches are projected to a common
    space and fused by branch-level attention before the classification head."""
    def __init__(self, cfg, pretrained=True, path=None):
        super().__init__(); self.siamese = cfg.get("siamese", False)
        self.enc = encoder(pretrained, path); H, C, D = self.enc.config.hidden_size, cfg["cnn"], cfg["fuse_dim"]
        self.convs = nn.ModuleList(nn.Conv1d(H, C, k, padding=k // 2) for k in cfg["kernels"])
        self.cnn_att = nn.ModuleList(AttnPool(C) for _ in cfg["kernels"])
        self.rnn = nn.LSTM(H, cfg["lstm_hid"], batch_first=True, bidirectional=True); self.rnn_att = AttnPool(2 * cfg["lstm_hid"])
        dims = [H] + [C] * len(cfg["kernels"]) + [2 * cfg["lstm_hid"]]
        self.proj = nn.ModuleList(nn.Sequential(nn.Linear(d, D), nn.GELU()) for d in dims)
        self.branch_att = nn.Sequential(nn.Linear(D, 64), nn.Tanh(), nn.Linear(64, 1))
        self.head = head(D, cfg["drop"], n=1 if self.siamese else 2)
    def forward(self, ids, mask): return siamese_logits(self._score, ids, mask) if self.siamese else self._score(ids, mask)
    def _score(self, ids, mask):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state.float(); m = mask.bool()
        hc = (h * m.unsqueeze(-1)).transpose(1, 2)  # zero padding before the convolutions
        v = [h[:, 0]] + [att(F.relu(conv(hc)).transpose(1, 2), m) for conv, att in zip(self.convs, self.cnn_att)]
        v.append(self.rnn_att(run_lstm(self.rnn, h, mask), m))
        z = torch.stack([p(x) for p, x in zip(self.proj, v)], 1)             # (B, branches, D)
        w = self.branch_att(z).squeeze(-1).float().softmax(-1)               # branch-level attention
        return self.head((w.unsqueeze(-1) * z.float()).sum(1))


def build_neural(name, cfg, vocab_size=None, pretrained=True, path=None):
    if name == "bilstm": return BiLSTM(vocab_size, cfg)
    return (XLMR if name == "xlmr" else Hybrid)(cfg, pretrained, path)
