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
    between text_a and text_b is kept (needed for the pairwise question/answer objective). Whitespace tokenisation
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


# ---------------------------------------------------------------- Model 3: BiLSTM
class BiLSTM(nn.Module):
    def __init__(self, vocab_size, cfg):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, cfg["emb"], padding_idx=0)
        self.rnn = nn.LSTM(cfg["emb"], cfg["hid"], batch_first=True, bidirectional=True)
        self.head = head(4 * cfg["hid"], cfg["drop"])
    def forward(self, ids, mask):
        x = run_lstm(self.rnn, self.emb(ids), mask).float(); m = mask.bool().unsqueeze(-1)
        return self.head(torch.cat([(x * m).sum(1) / m.sum(1), x.masked_fill(~m, -1e4).max(1).values], -1))


# ---------------------------------------------------------------- Model 4: XLM-RoBERTa
class XLMR(nn.Module):
    def __init__(self, cfg, pretrained=True, path=None):
        super().__init__(); self.enc = encoder(pretrained, path); self.head = head(self.enc.config.hidden_size, cfg["drop"])
    def forward(self, ids, mask): return self.head(self.enc(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0].float())


# ---------------------------------------------------------------- Model 5: proposed Hybrid
class Hybrid(nn.Module):
    """XLM-R contextual states -> four branches: [CLS] context, CNN k=3, CNN k=5 (local n-grams) and BiLSTM
    (sequence). CNN and BiLSTM branches use token-level attention pooling; branches are projected to a common
    space and fused by branch-level attention before the classification head."""
    def __init__(self, cfg, pretrained=True, path=None):
        super().__init__()
        self.enc = encoder(pretrained, path); H, C, D = self.enc.config.hidden_size, cfg["cnn"], cfg["fuse_dim"]
        self.convs = nn.ModuleList(nn.Conv1d(H, C, k, padding=k // 2) for k in cfg["kernels"])
        self.cnn_att = nn.ModuleList(AttnPool(C) for _ in cfg["kernels"])
        self.rnn = nn.LSTM(H, cfg["lstm_hid"], batch_first=True, bidirectional=True); self.rnn_att = AttnPool(2 * cfg["lstm_hid"])
        dims = [H] + [C] * len(cfg["kernels"]) + [2 * cfg["lstm_hid"]]
        self.proj = nn.ModuleList(nn.Sequential(nn.Linear(d, D), nn.GELU()) for d in dims)
        self.branch_att = nn.Sequential(nn.Linear(D, 64), nn.Tanh(), nn.Linear(64, 1))
        self.head = head(D, cfg["drop"])
    def forward(self, ids, mask):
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
