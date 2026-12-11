"""Central configuration: paths, datasets (with label meanings), splits, seeds, model hyper-parameters."""
import os

ROOT = os.environ.get("ILB_ROOT", os.path.dirname(os.path.abspath(__file__)))
RAW, MODELS = f"{ROOT}/data/raw", f"{ROOT}/models"
SEEDS = [42, 21, 7]            # each seed controls the data split AND model initialisation
SEED = SEEDS[0]
SPLIT = (0.70, 0.15, 0.15)     # group-aware train / validation / test (see data_pipeline.split3)
XLMR = "xlm-roberta-base"
MODEL_NAMES = ["logreg", "linearsvm", "bilstm", "xlmr", "hybrid"]

# LABEL MAPPINGS (also written to label_map.json next to every checkpoint)
#  halueval   : 0 = factual / right answer,        1 = hallucinated answer      (original HaluEval annotation)
#  truthfulqa : 0 = listed as a correct answer,    1 = listed as an incorrect answer. A truthfulness task,
#               NOT a human hallucination annotation.
DATASETS = {
    "halueval": dict(task="hallucination", area="hallucination", path=f"{RAW}/hallucination/HaluEval",
                     labels={0: "factual", 1: "hallucinated"}),
    "truthfulqa": dict(task="truthfulness", area="hallucination", path=f"{RAW}/hallucination/TruthfulQA.csv",
                       labels={0: "correct_answer", 1: "incorrect_answer"}),
}

_NEURAL = dict(
    max_len=128,
    bs=1,
    accum=8,
    lr=2e-5,
    head_lr=1e-3,
    wd=0.01,
    epochs=4,
    patience=2,
    warmup=0.1,
    drop=0.3
)
TRAIN = {
    "logreg": dict(C_grid=[0.01, 0.1, 1, 10, 100], max_features=200_000, cv_folds=3),
    "linearsvm": dict(C_grid=[0.01, 0.1, 1, 10], max_features=200_000, cv_folds=3),
    "bilstm": dict(_NEURAL, bs=64, accum=1, lr=1e-3, head_lr=1e-3, wd=1e-4, epochs=15, patience=3, warmup=0.0,
                   emb=128, hid=128, vocab=16_000),  # vocab = SentencePiece size
    "xlmr": dict(_NEURAL),
    "hybrid": dict(_NEURAL, cnn=128, kernels=(3, 5), lstm_hid=128, fuse_dim=256),
}
