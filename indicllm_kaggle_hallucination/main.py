"""Entry point:  python main.py --task hallucination --dataset halueval --models all"""
import argparse, logging, sys
from config import DATASETS, MODEL_NAMES, MODELS, ROOT, SEEDS
from data_pipeline import SchemaError, prepare

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOG = logging.getLogger("ilb")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=["hallucination", "truthfulness", "all"])
    ap.add_argument("--dataset", choices=list(DATASETS), help="default: every dataset of the chosen task")
    ap.add_argument("--models", default="all", help="'all' or comma list of: " + ",".join(MODEL_NAMES))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)), help="comma list; each seed gives its own split and initialisation")
    ap.add_argument("--epochs", type=int); ap.add_argument("--batch_size", type=int); ap.add_argument("--lr", type=float); ap.add_argument("--max_len", type=int)
    ap.add_argument("--smoke", type=int, default=0, metavar="N_GROUPS", help="tiny 1-epoch run on N (>=100) groups, saved to models_smoke/")
    ap.add_argument("--inspect", choices=list(DATASETS), help="load one dataset, log label-mapping examples and class counts, then exit")
    ap.add_argument("--final_test", action="store_true", help="after training, evaluate each checkpoint ONCE on the untouched test split")
    ap.add_argument("--force", action="store_true", help="retrain even if a finished checkpoint exists")
    a = ap.parse_args()
    out_root = f"{ROOT}/models_smoke" if a.smoke else MODELS
    if a.inspect:
        try: prepare(a.inspect, SEEDS[0], out_root, a.smoke)
        except SchemaError as e: LOG.error("%s", e); sys.exit(1)
        return
    if not a.task: ap.error("--task is required")
    models = MODEL_NAMES if a.models == "all" else a.models.split(",")
    if [m for m in models if m not in MODEL_NAMES]: ap.error(f"unknown model(s); choose from {MODEL_NAMES}")
    datasets = [d for d, v in DATASETS.items() if a.task in ("all", v["task"]) and a.dataset in (None, d)]
    if not datasets: ap.error(f"dataset '{a.dataset}' does not belong to task '{a.task}' ({DATASETS[a.dataset]['task']})")
    over = {k: v for k, v in dict(epochs=a.epochs, bs=a.batch_size, lr=a.lr, max_len=a.max_len).items() if v is not None}
    if a.smoke: over = {**dict(epochs=1, max_len=64, bs=8), **over}

    import trainer  # imported late so --help works without torch
    failed = []
    for ds in datasets:
        for seed in map(int, a.seeds.split(",")):
            try: tr, va, te, meta = prepare(ds, seed, out_root, a.smoke)  # validates schema, labels, leakage before any training
            except (SchemaError, FileNotFoundError, RuntimeError) as e: LOG.error("%s seed %d: %s", ds, seed, e); failed.append(f"{ds}/{seed}"); break
            LOG.info("%s seed=%d: train=%d val=%d test=%d (test untouched)", ds, seed, len(tr), len(va), len(te))
            for m in models:
                try:
                    o = {k: v for k, v in over.items() if m not in ("logreg", "linearsvm")}
                    best = trainer.train(m, ds, tr, va, out_root, seed, meta, o, a.force)  # the test split is never passed in
                    LOG.info("DONE %s/%s/seed%d val_macro_f1=%.4f val_acc=%.4f", ds, m, seed, best["val_macro_f1"], best["val_acc"])
                    if a.final_test: LOG.info("TEST %s/%s/seed%d %s", ds, m, seed, trainer.final_test(f"{out_root}/{DATASETS[ds]['area']}/{ds}/{m}/seed{seed}", te))
                except Exception:
                    LOG.exception("FAILED %s/%s/seed%d", ds, m, seed); failed.append(f"{ds}/{m}/{seed}")
    if failed: LOG.error("failed: %s", failed); sys.exit(1)


if __name__ == "__main__":
    main()
