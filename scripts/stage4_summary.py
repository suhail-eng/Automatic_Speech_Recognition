"""Stage 4 - merge stage1-3 results into results/metrics.csv, experiment_results.json and all report figures."""
import os, sys, json
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evaluation import *

R = os.path.join(ROOT, "results")
s1 = json.load(open(os.path.join(R, "stage1_statistical.json")))
s2 = json.load(open(os.path.join(R, "stage2_neural.json")))
s3 = json.load(open(os.path.join(R, "stage3_syntactic.json"), encoding="utf-8"))

ps = pd.read_csv(os.path.join(R, "pred_statistical.csv"))
pn = pd.read_csv(os.path.join(R, "pred_neural.csv")).fillna("")
py = pd.read_csv(os.path.join(R, "pred_syntactic.csv")).fillna("")
pc = pd.read_csv(os.path.join(R, "pred_cnn.csv"))
refs = list(ps.true)

NAMES = {"stat": "Statistical (GMM-HMM)", "neu": "Neural (Wav2Vec2-CTC)", "syn": "Syntactic (Phoneme+CFG)", "cnn": "CNN (bonus)"}
shared = {
    NAMES["stat"]: dict(accuracy=accuracy(refs, list(ps.pred)), wer=wer(refs, list(ps.pred)), ms_per_clip=s1["ms_per_clip"]),
    NAMES["neu"]: dict(accuracy=s2["words"]["accuracy"], wer=s2["words"]["wer"], ms_per_clip=s2["words"]["ms_per_clip"]),
    NAMES["syn"]: dict(accuracy=s3["words"]["accuracy_forced"], wer=s3["words"]["wer"], ms_per_clip=s3["words"]["ms_per_clip"]),
}
cnn = dict(accuracy=s2["cnn"]["accuracy"], wer=s2["cnn"]["wer"], ms_per_clip=s2["cnn"]["ms_per_clip"])

# ---- metrics.csv ----
rows = []
vocab = {NAMES["stat"]: "closed set: 8 words", NAMES["neu"]: "open vocabulary (any English)",
         NAMES["syn"]: "closed grammar: 12 sentences", NAMES["cnn"]: "closed set: 8 words"}
for n, m in list(shared.items()) + [(NAMES["cnn"], cnn)]:
    rows.append({"Approach": n, "Test set": "Speech Commands, 8 words, 800 clips (unseen speakers)",
                 "Accuracy (%)": round(100 * m["accuracy"], 2), "WER (%)": round(100 * m["wer"], 2),
                 "Time per clip (ms)": round(m["ms_per_clip"], 2), "Decoding space": vocab[n]})
rows.append({"Approach": NAMES["neu"], "Test set": "LibriSpeech test-clean sample, 20 utterances (open vocabulary)",
             "Accuracy (%)": "n/a", "WER (%)": round(100 * s2["librispeech"]["wer"], 2),
             "Time per clip (ms)": round(1000 * s2["librispeech"]["total_compute_sec"] / s2["librispeech"]["n_utts"], 1),
             "Decoding space": vocab[NAMES["neu"]]})
rows.append({"Approach": NAMES["neu"], "Test set": "Synthetic joined sentences, 200 clips (SYNTHETIC)",
             "Accuracy (%)": round(100 * s2["sentences"]["sentence_accuracy"], 2), "WER (%)": round(100 * s2["sentences"]["wer"], 2),
             "Time per clip (ms)": "-", "Decoding space": vocab[NAMES["neu"]]})
sg = s3["sentences"]["command grammar (12 sentences)"]
rows.append({"Approach": NAMES["syn"], "Test set": "Synthetic joined sentences, 200 clips (SYNTHETIC)",
             "Accuracy (%)": f"{100*sg['in_grammar_sentence_accuracy']:.1f} (in-grammar sentences only)",
             "WER (%)": round(100 * sg["wer"], 2), "Time per clip (ms)": "-", "Decoding space": vocab[NAMES["syn"]]})
pd.DataFrame(rows).to_csv(os.path.join(R, "metrics.csv"), index=False)

# ---- confusion matrices ----
cms = {NAMES["stat"]: (np.array(s1["confusion"]), WORDS), NAMES["neu"]: (np.array(s2["words"]["confusion"]), s2["words"]["confusion_cols"]),
       NAMES["syn"]: (np.array(s3["words"]["confusion"]), s3["words"]["confusion_cols"]), NAMES["cnn"]: (np.array(s2["cnn"]["confusion"]), s2["cnn"]["confusion_cols"] if "confusion_cols" in s2["cnn"] else WORDS + ["<other>"])}
cms[NAMES["stat"]] = (np.hstack([cms[NAMES["stat"]][0], np.zeros((8, 1), int)]), WORDS + ["<other>"])
fig, axs = plt.subplots(1, 3, figsize=(19, 6.4))
for ax, n in zip(axs, [NAMES["stat"], NAMES["neu"], NAMES["syn"]]):
    cm, cols = cms[n]
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=45, ha="right")
    ax.set_yticks(range(8)); ax.set_yticklabels(WORDS)
    acc = 100 * np.trace(cm[:, :8]) / cm.sum()
    ax.set_title(f"{n}\naccuracy {acc:.1f}%"); ax.set_xlabel("Predicted"); ax.set_ylabel("True word")
    for i in range(8):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8, color="white" if cm[i, j] > 50 else "black")
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(os.path.join(R, "confusion_matrix.png"), dpi=130); plt.close(fig)
for key, n in [("stat", NAMES["stat"]), ("neu", NAMES["neu"]), ("syn", NAMES["syn"]), ("cnn", NAMES["cnn"])]:
    cm, cols = cms[n]
    plot_confusion(cm, cols, f"{n} - confusion matrix", os.path.join(R, f"confusion_{key}.png")); plt.close("all")

# ---- comparison.png ----
plot_comparison(shared, os.path.join(R, "comparison.png")); plt.close("all")
allm = dict(shared); allm[NAMES["cnn"]] = cnn
plot_comparison(allm, os.path.join(R, "comparison_with_cnn.png")); plt.close("all")

# ---- grammar ablation ----
ab = s3["ablation_lexicon_size"]
labels = list(ab)
vals = [100 * ab[k]["accuracy"] for k in labels]
fig, ax = plt.subplots(figsize=(8.2, 4))
bars = ax.bar(range(3), vals, color=["#ea580c", "#fdba74", "#fed7aa"])
ax.set_xticks(range(3)); ax.set_xticklabels([f"{k}\n({ab[k]['n_words']:,} words)" for k in labels], fontsize=8)
ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 100)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}", ha="center")
ax.set_title("Same phoneme front end - effect of grammar / lexicon constraint")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(R, "grammar_ablation.png"), dpi=150); plt.close(fig)

# ---- GMM grid-search + CNN curve ----
g = pd.DataFrame(s1["grid_search"]).pivot(index="n_states", columns="n_mix", values="val_accuracy")
fig, ax = plt.subplots(figsize=(5, 3.4))
im = ax.imshow(g.values * 100, cmap="YlGnBu")
ax.set_xticks(range(len(g.columns))); ax.set_xticklabels(g.columns); ax.set_yticks(range(len(g.index))); ax.set_yticklabels(g.index)
ax.set_xlabel("Gaussian mixtures per state"); ax.set_ylabel("HMM states"); ax.set_title("GMM-HMM validation accuracy (%)")
for i in range(g.shape[0]):
    for j in range(g.shape[1]):
        ax.text(j, i, f"{100*g.values[i,j]:.1f}", ha="center", va="center")
fig.tight_layout(); fig.savefig(os.path.join(R, "gmm_hmm_grid_search.png"), dpi=150); plt.close(fig)

# ---- per-word accuracy ----
pw = {}
for n, preds in [(NAMES["stat"], list(ps.pred)), (NAMES["neu"], list(pn.pred)), (NAMES["syn"], list(py.pred))]:
    pw[n] = [np.mean([p == r for p, r in zip(preds, refs) if r == w]) * 100 for w in WORDS]
fig, ax = plt.subplots(figsize=(9, 3.8))
x = np.arange(8)
for k, (n, v) in enumerate(pw.items()):
    ax.bar(x + (k - 1) * 0.27, v, 0.27, label=n, color=COLORS[n])
ax.set_xticks(x); ax.set_xticklabels(WORDS); ax.set_ylabel("Accuracy (%)"); ax.legend(fontsize=8, loc="lower right")
ax.set_title("Per-word accuracy on the shared test set"); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(R, "per_word_accuracy.png"), dpi=150); plt.close(fig)

# ---- experiment_results.json ----
out = dict(
    dataset=dict(speech_commands="Google Speech Commands v0.02", words=WORDS, train_per_word=300, val_per_word=60, test_per_word=100,
                 note="speaker-independent (official hash-based lists); verified overlap = 0 between train/val/test speakers"),
    shared_test_8_words=shared, bonus_cnn=cnn,
    statistical=s1, neural=s2, syntactic=s3,
    per_word_accuracy_percent={n: dict(zip(WORDS, v)) for n, v in pw.items()},
    notes=["All numbers were produced by scripts/stage1-4 in this repository.",
           "LibriSpeech evaluation uses only 20 utterances (small sample); synthetic sentences are joined real recordings.",
           "Syntactic accuracy is for the closed-set forced decision; rejection-enabled results are listed separately."])
save_json(out)
print(pd.DataFrame(rows).to_string())
print("per-word", json.dumps({n: [round(x) for x in v] for n, v in pw.items()}))
