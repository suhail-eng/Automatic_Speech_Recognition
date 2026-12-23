"""Draw architecture / workflow diagrams with matplotlib -> reports/figures/*.png"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "reports", "figures")
os.makedirs(OUT, exist_ok=True)
BLUE, GREEN, ORANGE, GREY, PURPLE = "#dbeafe", "#dcfce7", "#ffedd5", "#f1f5f9", "#ede9fe"
EDGE = {BLUE: "#2563eb", GREEN: "#16a34a", ORANGE: "#ea580c", GREY: "#64748b", PURPLE: "#7c3aed"}


def box(ax, x, y, w, h, text, color=GREY, fs=10, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color, ec=EDGE[color], lw=1.5))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, color="#334155", lw=1.4))


def canvas(w, h, title=None):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    if title:
        ax.text(w / 2, h - 0.25, title, ha="center", fontsize=13, fontweight="bold")
    return fig, ax


# 1. overall architecture --------------------------------------------------------
fig, ax = canvas(13, 7.2, "Overall system architecture")
box(ax, 0.3, 3.0, 1.9, 1.2, "Audio input\n(upload / mic)\nresample 16 kHz", GREY, 10, True)
box(ax, 2.7, 3.0, 1.9, 1.2, "Shared pre-processing\nload, mono, trim,\nplots", GREY, 10, True)
arrow(ax, 2.2, 3.6, 2.7, 3.6)
rows = [(5.3, BLUE, ["MFCC + delta +\ndelta-delta (39)", "Left-to-right GMM-HMM\nper word (Baum-Welch)", "Forward likelihood\n-> best word"], "1  STATISTICAL"),
        (3.0, GREEN, ["Raw waveform", "Wav2Vec2 (pretrained)\ntransformer + CTC head", "Greedy CTC decode\n-> text"], "2  NEURAL"),
        (0.7, ORANGE, ["Phoneme recogniser\n(pretrained, phonemes only)", "Lexicon (CMUdict)\n+ CFG sentences", "Phoneme edit distance\n-> sentence + parse tree"], "3  SYNTACTIC")]
for y, c, labels, name in rows:
    arrow(ax, 4.6, 3.6, 5.1, y + 0.6)
    ax.text(5.15, y + 1.45, name, fontsize=10, fontweight="bold", color=EDGE[c])
    for i, l in enumerate(labels):
        box(ax, 5.1 + i * 2.55, y, 2.3, 1.2, l, c, 9)
        if i < 2:
            arrow(ax, 5.1 + i * 2.55 + 2.3, y + 0.6, 5.1 + (i + 1) * 2.55, y + 0.6)
fig.savefig(os.path.join(OUT, "architecture_overall.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

# 2. workflow -------------------------------------------------------------------
fig, ax = canvas(13, 3.6, "Project workflow (what the scripts do)")
steps = [("Download\nSpeech Commands\n+ LibriSpeech", GREY), ("Speaker-independent\nsplit 300/60/100\nper word", GREY), ("Train GMM-HMM\n(val grid-search)\n+ small CNN", BLUE),
         ("Run pretrained\nWav2Vec2 and\nphoneme model", GREEN), ("Decode with\nlexicon + CFG", ORANGE), ("Test set metrics\naccuracy, WER,\nconfusion, time", PURPLE), ("Gradio app,\nreport, slides", GREY)]
for i, (t, c) in enumerate(steps):
    box(ax, 0.2 + i * 1.82, 1.1, 1.6, 1.4, t, c, 8.5)
    if i < len(steps) - 1:
        arrow(ax, 1.8 + i * 1.82, 1.8, 2.02 + i * 1.82, 1.8)
fig.savefig(os.path.join(OUT, "workflow.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

# 3. GMM-HMM word model ---------------------------------------------------------
fig, ax = canvas(11, 4.2, "Left-to-right HMM for one word (each state emits from a Gaussian mixture)")
n = 5
for i in range(n):
    ax.add_patch(Circle((1.3 + i * 2.0, 2.2), 0.5, fc=BLUE, ec=EDGE[BLUE], lw=1.6))
    ax.text(1.3 + i * 2.0, 2.2, f"s{i+1}", ha="center", va="center", fontweight="bold")
    ax.text(1.3 + i * 2.0, 0.85, "GMM\n(weights, means,\ncovariances)", ha="center", fontsize=8)
    arrow(ax, 1.3 + i * 2.0, 1.55, 1.3 + i * 2.0, 1.7)
    ax.annotate("", xy=(1.3 + i * 2.0 + 0.2, 2.68), xytext=(1.3 + i * 2.0 - 0.2, 2.68), arrowprops=dict(arrowstyle="-", color="#64748b"))
    ax.text(1.3 + i * 2.0, 3.1, "a(i,i)", ha="center", fontsize=8, color="#475569")
    if i < n - 1:
        arrow(ax, 1.8 + i * 2.0, 2.2, 2.8 + i * 2.0, 2.2)
        ax.text(2.3 + i * 2.0, 2.4, "a(i,i+1)", ha="center", fontsize=8, color="#475569")
ax.text(5.5, 0.2, "No backward arrows: time only moves forward.  Parameters learned by Baum-Welch (EM).", ha="center", fontsize=9)
fig.savefig(os.path.join(OUT, "hmm_left_to_right.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

# 4. statistical pipeline -------------------------------------------------------
fig, ax = canvas(13, 3.4, "Statistical approach: training and recognition")
items = [("Waveform", GREY), ("End-point\ntrim 25 dB", GREY), ("MFCC 13 +\n delta + delta2\n= 39 dims", BLUE), ("CMVN\n(per clip)", BLUE), ("8 word HMMs\nforward algorithm\nlog P(O|word)", BLUE), ("argmax\n-> word", GREEN)]
for i, (t, c) in enumerate(items):
    box(ax, 0.3 + i * 2.1, 1.0, 1.8, 1.3, t, c, 9)
    if i < len(items) - 1:
        arrow(ax, 2.1 + i * 2.1, 1.65, 2.4 + i * 2.1, 1.65)
ax.text(6.5, 0.4, "Training: for every word, Baum-Welch (EM) on its 300 training clips -> transition probs, mixture weights, means, covariances", ha="center", fontsize=9)
fig.savefig(os.path.join(OUT, "statistical_pipeline.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

# 5. wav2vec2 -------------------------------------------------------------------
fig, ax = canvas(13, 3.6, "Neural approach: Wav2Vec2 + CTC")
items = [("Raw waveform\n16 kHz", GREY), ("CNN feature\nencoder\n(20 ms frames)", GREEN), ("Transformer\ncontext network\n(12 layers)", GREEN), ("Linear + softmax\n32 characters\n+ blank", GREEN), ("Greedy CTC:\nargmax, merge\nrepeats, drop blank", ORANGE), ("Text", GREY)]
for i, (t, c) in enumerate(items):
    box(ax, 0.3 + i * 2.1, 1.1, 1.8, 1.4, t, c, 9)
    if i < len(items) - 1:
        arrow(ax, 2.1 + i * 2.1, 1.8, 2.4 + i * 2.1, 1.8)
ax.text(6.5, 0.45, "Pretrained (self-supervised on LibriSpeech audio, fine-tuned with CTC on 960 h) - used as-is, not trained by us", ha="center", fontsize=9)
fig.savefig(os.path.join(OUT, "neural_pipeline.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

# 6. syntactic ------------------------------------------------------------------
fig, ax = canvas(13, 5.0, "Syntactic approach: Audio -> Phonemes -> Lexicon -> CFG -> Sentence")
box(ax, 0.2, 2.6, 1.6, 1.2, "Audio", GREY, 10, True)
box(ax, 2.2, 2.6, 2.4, 1.2, "Phoneme recogniser\n(pretrained wav2vec2,\nIPA output only)", ORANGE, 9)
box(ax, 5.0, 2.6, 2.0, 1.2, "Heard phonemes\ng oʊ l ɛ f t", GREY, 9)
box(ax, 7.4, 2.6, 2.5, 1.2, "Phoneme edit distance\nto each candidate", ORANGE, 9)
box(ax, 10.3, 2.6, 2.4, 1.2, "Best valid sentence\nor REJECT\n+ parse tree", GREEN, 9, True)
for x1, x2 in [(1.8, 2.2), (4.6, 5.0), (7.0, 7.4), (9.9, 10.3)]:
    arrow(ax, x1, 3.2, x2, 3.2)
box(ax, 2.2, 0.5, 2.4, 1.2, "CFG\nS -> CMD | GO DIR ...", BLUE, 9)
box(ax, 5.0, 0.5, 2.4, 1.2, "Valid sentences\n(12 generated)", BLUE, 9)
box(ax, 7.8, 0.5, 2.4, 1.2, "Lexicon (CMUdict)\nword -> phonemes", BLUE, 9)
arrow(ax, 4.6, 1.1, 5.0, 1.1); arrow(ax, 7.8, 1.1, 7.4, 1.1); arrow(ax, 6.2, 1.7, 8.6, 2.6)
ax.text(6.5, 4.4, "Only the phoneme recogniser is neural/pretrained; word and sentence decisions come from the lexicon + grammar", ha="center", fontsize=9)
fig.savefig(os.path.join(OUT, "syntactic_pipeline.png"), dpi=150, bbox_inches="tight"); plt.close(fig)
print("diagrams done:", os.listdir(OUT))
