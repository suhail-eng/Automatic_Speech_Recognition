"""Extra assets: legible thumbnails for the flowchart slide + dark parse trees (STOP and 'go left'). Real STOP clip data."""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import librosa
from nltk.tree import Tree
from audio_processing import load_audio, SR, N_FFT, HOP, N_MELS
import syntactic_asr as syn

OUT = os.path.join(ROOT, "presentation", "assets")
BG, PANEL, LBLUE, TXT, ACC, GREEN, RED, GREY, ORANGE = "#0b1220", "#12203a", "#93c5fd", "#e2e8f0", "#fbbf24", "#22c55e", "#f87171", "#94a3b8", "#fb923c"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": "#334155", "text.color": TXT, "axes.labelcolor": TXT, "xtick.color": TXT, "ytick.color": TXT, "font.size": 20, "savefig.facecolor": BG})
y = load_audio(os.path.join(ROOT, "app", "examples", "real2__stop.wav")); t = np.arange(len(y)) / SR
a, b = librosa.effects.trim(y, top_db=25)[1]; yt = y[a:b]


def save(fig, n):
    fig.savefig(os.path.join(OUT, n), dpi=150, bbox_inches="tight"); plt.close(fig); print("saved", n)


fig, ax = plt.subplots(figsize=(5, 3.2)); ax.plot(t, y, color=LBLUE, lw=0.8); ax.set_yticks([]); ax.set_xlabel("time (s)"); ax.set_title("Audio: STOP", fontsize=22, color=ACC, fontweight="bold"); save(fig, "thumb_1_waveform.png")
fig, ax = plt.subplots(figsize=(5, 3.2)); ax.plot(t, y, color=LBLUE, lw=0.8); ax.axvspan(0, a / SR, color=RED, alpha=0.4); ax.axvspan(b / SR, 1, color=RED, alpha=0.4); ax.axvspan(a / SR, b / SR, color=GREEN, alpha=0.25)
ax.set_yticks([]); ax.set_xlabel("time (s)"); ax.set_title("Trim silence", fontsize=22, color=ACC, fontweight="bold"); save(fig, "thumb_2_trim.png")
raw = librosa.feature.mfcc(y=yt, sr=SR, n_mfcc=13, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS); z = (raw - raw.mean(1, keepdims=True)) / (raw.std(1, keepdims=True) + 1e-8)
fig, ax = plt.subplots(figsize=(5, 3.2)); ax.imshow(z, origin="lower", aspect="auto", cmap="coolwarm"); ax.set_yticks([0, 6, 12]); ax.set_yticklabels(["c0", "c6", "c12"]); ax.set_xlabel("frame"); ax.set_title("13 MFCC per frame", fontsize=22, color=ACC, fontweight="bold"); save(fig, "thumb_3_mfcc.png")
d1 = librosa.feature.delta(raw, order=1, width=5); d2 = librosa.feature.delta(raw, order=2, width=5)
stack = np.vstack([raw, d1, d2]); zs = (stack - stack.mean(1, keepdims=True)) / (stack.std(1, keepdims=True) + 1e-8)
fig, ax = plt.subplots(figsize=(5, 3.2)); ax.imshow(zs, origin="lower", aspect="auto", cmap="coolwarm"); ax.axhline(12.5, color="w", lw=1.5); ax.axhline(25.5, color="w", lw=1.5)
ax.set_yticks([6, 19, 32]); ax.set_yticklabels(["MFCC", "Δ", "ΔΔ"]); ax.set_xlabel("frame"); ax.set_title("39 features per frame", fontsize=22, color=ACC, fontweight="bold"); save(fig, "thumb_4_features39.png")


def draw_dark_tree(tree, title, name, figsize):
    pos, ctr = {}, [0]

    def lay(t_, d):
        if not isinstance(t_, Tree):
            x = ctr[0]; ctr[0] += 1; pos[id(t_)] = (x, -d); return x
        xs = [lay(c, d + 1) for c in t_]; x = float(np.mean(xs)); pos[id(t_)] = (x, -d); return x
    lay(tree, 0); depth = max(-v[1] for v in pos.values())
    fig, ax = plt.subplots(figsize=figsize); ax.axis("off")

    def draw(t_):
        x, yy = pos[id(t_)]
        if isinstance(t_, Tree):
            for c in t_:
                cx, cy = pos[id(c)]; ax.plot([x, cx], [yy - 0.22, cy + 0.22], color=GREY, lw=2.2)
            ax.text(x, yy, t_.label(), ha="center", va="center", fontsize=24, fontweight="bold", color="#082f49", bbox=dict(boxstyle="round,pad=0.4", fc="#bae6fd", ec="none"))
            for c in t_: draw(c)
        else:
            ax.text(x, yy, f"'{t_}'", ha="center", va="center", fontsize=24, fontweight="bold", color="#052e16", bbox=dict(boxstyle="round,pad=0.4", fc="#86efac", ec="none"))
    draw(tree); ax.set_xlim(-0.8, ctr[0] - 0.2); ax.set_ylim(-depth - 0.6, 0.6); ax.set_title(title, fontsize=22, color=TXT, fontweight="bold")
    save(fig, name)


draw_dark_tree(syn.parse_sentence(syn.COMMAND_GRAMMAR, ["stop"]), "Parse tree of  “stop”", "15_parse_tree_stop.png", (3.6, 5.4))
draw_dark_tree(syn.parse_sentence(syn.COMMAND_GRAMMAR, ["go", "left"]), "Parse tree of  “go left”", "15b_parse_tree_go_left.png", (6.2, 5.4))
