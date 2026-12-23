"""Stage 1 - train + evaluate the GMM-HMM recogniser (real run, results saved to results/stage1_statistical.json)."""
import os, sys, time, pickle, json
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np, pandas as pd
from statistical_asr import *
from evaluation import *

DATA = os.path.join(ROOT, "data")
df = pd.read_csv(os.path.join(DATA, "manifest.csv"))
F = pickle.load(open(os.path.join(DATA, "features.pkl"), "rb"))
tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
g = group_by_word([F[p] for p in tr.path], list(tr.word))
Fva, Fte = [F[p] for p in va.path], [F[p] for p in te.path]

grid = []
best = None
for ns in (4, 6, 8):
    for nm in (2, 3):
        t = time.time()
        rec = GMMHMMRecognizer(n_states=ns, n_mix=nm, n_iter=15).fit(g)
        tt = time.time() - t
        r = evaluate(rec, Fva, list(va.word))
        grid.append(dict(n_states=ns, n_mix=nm, val_accuracy=r["accuracy"], train_seconds=tt))
        print(grid[-1], flush=True)
        if best is None or r["accuracy"] > best[0]:
            best = (r["accuracy"], ns, nm, rec)
_, ns, nm, rec = best
print("best config on VALIDATION:", ns, nm)
t = time.time(); r = evaluate(rec, Fte, list(te.word))   # TEST set touched once, after model selection
rec.save(os.path.join(ROOT, "models", "gmm_hmm.pkl"))
out = dict(config=dict(n_states=ns, n_mix=nm, n_iter=15, covariance="diag", topology="left-to-right (self-loop + next state)"),
           grid_search=grid, test_accuracy=r["accuracy"], ms_per_clip=r["ms_per_clip"],
           confusion=r["cm"].tolist(), n_train=len(tr), n_val=len(va), n_test=len(te),
           train_seconds_best=[g_["train_seconds"] for g_ in grid if g_["n_states"] == ns and g_["n_mix"] == nm][0])
pd.DataFrame({"path": te.path, "true": te.word, "pred": r["preds"]}).to_csv(os.path.join(ROOT, "results", "pred_statistical.csv"), index=False)
json.dump(out, open(os.path.join(ROOT, "results", "stage1_statistical.json"), "w"), indent=2)
print("TEST accuracy", r["accuracy"], "ms/clip", r["ms_per_clip"])
