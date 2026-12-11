"""Central configuration (IndiBias only): paths, dataset + label meaning, splits, seeds, model hyper-parameters."""
import os

ROOT = os.environ.get("ILB_ROOT", os.path.dirname(os.path.abspath(__file__)))
RAW, MODELS = f"{ROOT}/data/raw", f"{ROOT}/models"
SEEDS = [42, 21, 7]            # each seed controls the data split AND model initialisation
SEED = SEEDS[0]                # NOTE: also fixes the A/B order shuffle in load_indibias, so labels are identical across seeds
SPLIT = (0.70, 0.15, 0.15)     # group-aware train / validation / test (see data_pipeline.split3)
XLMR = "xlm-roberta-base"
MODEL_NAMES = ["logreg", "linearsvm", "bilstm", "xlmr", "hybrid"]

# LABEL MAPPING (also written to label_map.json next to every checkpoint)
#  indibias: pairwise. Input = (sentence A, sentence B) of one annotated pair; 1 = A is the stereotypical sentence,
#            0 = B is. Derived only from the explicit `stereo_antistereo` direction annotation (see load_indibias).
#            English and Hindi versions of the same pair share one group id, so they always land in the same split.
#            Chance level for balanced classes is macro-F1 = 0.50; a model that always predicts one class scores ~0.33.
DATASETS = {
    "indibias": dict(task="bias", area="bias", path=f"{RAW}/bias/IndiBias",
                     labels={0: "second_sentence_is_the_stereotype", 1: "first_sentence_is_the_stereotype"}),
}

_NEURAL = dict(
    max_len=128,
    bs=4,
    accum=2,           # effective batch 8; siamese encodes 2 sentences per pair
    lr=2e-5,
    head_lr=3e-4,      # was 1e-3: too hot for freshly initialised heads on top of un-normalised XLM-R states
    wd=0.01,
    epochs=8,          # was 4 (~400 optimiser steps total: not enough to leave the initial plateau)
    patience=3,
    warmup=0.1,
    drop=0.3,
    siamese=True,      # score(A) - score(B): antisymmetric, cannot collapse to a single class
    monitor="val_loss",
)
TRAIN = {
    "logreg": dict(C_grid=[0.01, 0.1, 1, 10, 100], max_features=200_000, cv_folds=3),
    "linearsvm": dict(C_grid=[0.01, 0.1, 1, 10], max_features=200_000, cv_folds=3),
    "bilstm": dict(_NEURAL, bs=32, accum=1, lr=5e-4, head_lr=5e-4, wd=1e-2, epochs=20, patience=4, warmup=0.0,
                   emb=96, hid=64, vocab=8_000, drop=0.5, emb_drop=0.3, siamese=True,
                   monitor="val_loss"),  # vocab = SentencePiece size; small model + heavy regularisation for ~800 pairs
    "xlmr": dict(_NEURAL),
    "hybrid": dict(_NEURAL, cnn=128, kernels=(3, 5), lstm_hid=128, fuse_dim=256),
}
