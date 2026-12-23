"""
Generate every diagram used in presentation/ASR_CAT2_Visual_Presentation.pptx  ->  presentation/assets/*.png
All data-driven plots use the REAL "stop" test clip (app/examples/real2__stop.wav), the REAL trained GMM-HMM
(models/gmm_hmm.pkl), the REAL Wav2Vec2 / phoneme model outputs and the REAL experiment results in results/*.json.
Pure concept drawings (speaker, GMM-HMM concept) are labelled as such.
Run with:  NLTK_DATA=<folder containing corpora/cmudict>  python scripts/make_visual_assets.py
"""
import os, sys, json
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Arc, Rectangle, Polygon
import librosa
from audio_processing import load_audio, extract_mfcc, trim_silence, SR, N_FFT, HOP, N_MELS
import statistical_asr as stat
import neural_asr as neu
import syntactic_asr as syn

OUT = os.path.join(ROOT, "presentation", "assets"); os.makedirs(OUT, exist_ok=True)
R = os.path.join(ROOT, "results")
BG, PANEL, BLUE, LBLUE, TXT, ACC, GREEN, RED, GREY, ORANGE = "#0b1220", "#12203a", "#2563eb", "#93c5fd", "#e2e8f0", "#fbbf24", "#22c55e", "#f87171", "#94a3b8", "#fb923c"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": GREY, "axes.labelcolor": TXT, "text.color": TXT,
                     "xtick.color": TXT, "ytick.color": TXT, "font.size": 15, "axes.titlesize": 18, "axes.titleweight": "bold",
                     "savefig.facecolor": BG, "axes.grid": False, "font.family": "DejaVu Sans"})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=170, bbox_inches="tight"); plt.close(fig); print("  saved", name)


def clean(ax):
    for s in ax.spines.values():
        s.set_color("#334155")


y = load_audio(os.path.join(ROOT, "app", "examples", "real2__stop.wav"))
t = np.arange(len(y)) / SR
a, b = librosa.effects.trim(y, top_db=25)[1]
s1 = json.load(open(os.path.join(R, "stage1_statistical.json"))); s2 = json.load(open(os.path.join(R, "stage2_neural.json")))
s3 = json.load(open(os.path.join(R, "stage3_syntactic.json"), encoding="utf-8"))

# ------------------------------------------------------------------------- A1 speaker -> mic -> waveform
fig = plt.figure(figsize=(15, 5.2)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 15); ax.set_ylim(0, 5.2); ax.axis("off")
ax.add_patch(Circle((1.4, 3.3), 0.65, fc="#cbd5e1", ec="none")); ax.add_patch(Polygon([[0.4, 0.3], [2.4, 0.3], [2.1, 2.4], [0.7, 2.4]], fc=BLUE, ec="none"))
ax.add_patch(Circle((1.6, 3.3), 0.09, fc=BG)); ax.add_patch(Arc((1.75, 3.1), 0.35, 0.25, theta1=200, theta2=340, color=BG, lw=3))
ax.text(1.4, 4.6, "A person speaks", ha="center", fontsize=17, color=LBLUE)
for r in (0.7, 1.2, 1.7):
    ax.add_patch(Arc((2.3, 3.1), r * 1.4, r * 2, theta1=-40, theta2=40, color=ACC, lw=3))
ax.text(3.9, 3.9, "“STOP”", fontsize=34, fontweight="bold", color=ACC, ha="center")
ax.text(3.9, 1.3, "sound pressure\nvariations in air", ha="center", fontsize=14, color=GREY)
ax.add_patch(FancyBboxPatch((5.7, 2.7), 0.7, 1.4, boxstyle="round,pad=0.05,rounding_size=0.3", fc="#475569", ec=TXT, lw=2)); ax.plot([6.05, 6.05], [2.7, 1.7], color=TXT, lw=4); ax.plot([5.6, 6.5], [1.7, 1.7], color=TXT, lw=4)
ax.text(6.05, 4.6, "Microphone", ha="center", fontsize=17, color=LBLUE)
ax.annotate("", xy=(7.5, 3.4), xytext=(6.8, 3.4), arrowprops=dict(arrowstyle="-|>", color=TXT, lw=3))
ax.add_patch(FancyBboxPatch((7.6, 2.6), 1.9, 1.6, boxstyle="round,pad=0.05,rounding_size=0.2", fc=BLUE, ec=LBLUE, lw=2)); ax.text(8.55, 3.4, "Sampling\n16,000 per\nsecond", ha="center", va="center", fontsize=14, fontweight="bold")
ax.annotate("", xy=(10.2, 3.4), xytext=(9.6, 3.4), arrowprops=dict(arrowstyle="-|>", color=TXT, lw=3))
wa = fig.add_axes([0.69, 0.3, 0.29, 0.5]); wa.plot(t, y, color=LBLUE, lw=0.8); wa.set_xlabel("time (s)"); wa.set_yticks([]); wa.set_title("Digital waveform", fontsize=16); clean(wa)
ax.text(12.4, 0.3, "= a list of 16,000 numbers per second", ha="center", fontsize=14, color=GREY)
save(fig, "01_speaker_to_waveform.png")

# ------------------------------------------------------------------------- A2 computer sees numbers
fig = plt.figure(figsize=(15, 5.4)); g = fig.add_gridspec(1, 2, width_ratios=[1.25, 1])
ax = fig.add_subplot(g[0]); ax.plot(t, y, color=LBLUE, lw=0.8); z0 = int(np.argmax(np.abs(y))) - 20; zl = 40
ax.axvspan(z0 / SR, (z0 + zl) / SR, color=ACC, alpha=0.5); ax.set_title("The recording of “STOP”"); ax.set_xlabel("time (s)"); ax.set_yticks([]); clean(ax)
ax.annotate("zoom here", xy=((z0 + 20) / SR, y[z0:z0 + zl].max()), xytext=(0.62, y.max() * 0.7), color=ACC, fontsize=15, arrowprops=dict(arrowstyle="->", color=ACC, lw=2))
ax2 = fig.add_subplot(g[1]); seg = y[z0:z0 + zl]
ax2.stem(np.arange(zl), seg, linefmt=LBLUE, markerfmt="o", basefmt=GREY); ax2.set_title("Zoom: 40 samples = 2.5 ms"); ax2.set_xlabel("sample number"); ax2.set_yticks([]); clean(ax2)
txt = "  ".join(f"{v:+.3f}" for v in seg[:6]) + "  …"
ax2.text(0.5, -0.38, "The computer only receives numbers:\n" + txt, transform=ax2.transAxes, ha="center", fontsize=14, color=ACC)
save(fig, "02_computer_sees_numbers.png")

# ------------------------------------------------------------------------- A3 preprocessing
pre = np.append(y[0], y[1:] - 0.97 * y[:-1])
fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
k0, k1 = 4400, 4400 + 160
axs[0].plot(np.arange(k0, k1) / SR * 1000, y[k0:k1], "o-", color=LBLUE, ms=3, lw=1); axs[0].set_title("1  Sampling: 16 kHz"); axs[0].set_xlabel("time (ms)"); axs[0].set_yticks([])
axs[0].text(0.5, 0.06, "16,000 dots every second", transform=axs[0].transAxes, ha="center", color=ACC, fontsize=14)
axs[1].plot(t, y, color=LBLUE, lw=0.7); axs[1].set_title("2  Mono + 16 kHz + normalise"); axs[1].set_xlabel("time (s)"); axs[1].set_yticks([])
axs[1].text(0.5, 0.06, "every file → same format", transform=axs[1].transAxes, ha="center", color=ACC, fontsize=14)
axs[2].plot(t, y, color=GREY, lw=0.6, label="before"); axs[2].plot(t, pre, color=ORANGE, lw=0.6, label="after pre-emphasis"); axs[2].set_title("3  Pre-emphasis (concept)"); axs[2].set_xlabel("time (s)"); axs[2].set_yticks([]); axs[2].legend(loc="upper right", fontsize=12, facecolor=PANEL, labelcolor=TXT)
axs[2].text(0.5, 0.06, "boosts high frequencies\n(not used in our code)", transform=axs[2].transAxes, ha="center", color=ACC, fontsize=13)
for a_ in axs: clean(a_)
fig.tight_layout(); save(fig, "03_preprocessing.png")

# ------------------------------------------------------------------------- A4 silence trimming
fig, axs = plt.subplots(2, 1, figsize=(14, 6.4), gridspec_kw={"height_ratios": [1, 1]})
axs[0].plot(t, y, color=LBLUE, lw=0.8); axs[0].axvspan(0, a / SR, color=RED, alpha=0.35); axs[0].axvspan(b / SR, 1.0, color=RED, alpha=0.35); axs[0].axvspan(a / SR, b / SR, color=GREEN, alpha=0.2)
axs[0].set_title("Before: 1.00 s recording", pad=26); axs[0].set_yticks([]); axs[0].set_xlim(0, 1); axs[0].set_ylim(y.min() * 1.1, y.max() * 1.3)
axs[0].text(a / SR / 2, y.max() * 0.7, "silence", ha="center", color=RED, fontsize=15, fontweight="bold"); axs[0].text((b + (SR - b) / 2) / SR, y.max() * 0.7, "silence", ha="center", color=RED, fontsize=15, fontweight="bold")
axs[0].text((a + b) / 2 / SR, y.max() * 1.12, "speech “STOP”", ha="center", color=GREEN, fontsize=15, fontweight="bold")
yt = y[a:b]; axs[1].plot(np.arange(len(yt)) / SR, yt, color=GREEN, lw=0.8); axs[1].set_title(f"After trimming (25 dB threshold): {len(yt)/SR:.2f} s of speech kept"); axs[1].set_xlabel("time (s)"); axs[1].set_yticks([]); axs[1].set_xlim(0, len(yt) / SR)
for a_ in axs: clean(a_)
fig.tight_layout(); save(fig, "04_silence_trimming.png")

# ------------------------------------------------------------------------- A5 MFCC heatmap (real)
raw = librosa.feature.mfcc(y=yt, sr=SR, n_mfcc=13, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)          # (13, T)
S = librosa.power_to_db(librosa.feature.melspectrogram(y=yt, sr=SR, n_fft=512, hop_length=HOP, n_mels=64), ref=np.max)
fig, axs = plt.subplots(1, 2, figsize=(16, 5.2), gridspec_kw={"width_ratios": [1, 1.1]})
im = axs[0].imshow(S, origin="lower", aspect="auto", cmap="magma", extent=[0, len(yt) / SR, 0, 8000]); axs[0].set_title("Spectrogram (mel scale)"); axs[0].set_xlabel("time (s)"); axs[0].set_ylabel("frequency (Hz)")
rawz = (raw - raw.mean(1, keepdims=True)) / (raw.std(1, keepdims=True) + 1e-8)
im = axs[1].imshow(rawz, origin="lower", aspect="auto", cmap="coolwarm", extent=[0, len(yt) / SR, -0.5, 12.5]); axs[1].set_title("13 MFCC coefficients over time\n(each row scaled to be visible)", fontsize=16); axs[1].set_xlabel("time (s)")
axs[1].set_yticks(range(13)); axs[1].set_yticklabels([f"c{i}" for i in range(13)], fontsize=11); fig.colorbar(im, ax=axs[1], fraction=0.04)
for a_ in axs: clean(a_)
fig.tight_layout(); save(fig, "05_mfcc_heatmap.png")

# ------------------------------------------------------------------------- A6 delta / delta-delta (real)
d1 = librosa.feature.delta(raw, order=1, width=5); d2 = librosa.feature.delta(raw, order=2, width=5); tt = np.arange(raw.shape[1]) * HOP / SR
fig, axs = plt.subplots(3, 1, figsize=(10, 6.6), sharex=True)
for ax_, d, lab, c in zip(axs, [raw[1], d1[1], d2[1]], ["MFCC c1  (the sound)", "Delta of c1  (how fast it changes)", "Delta-Delta of c1  (how the change changes)"], [LBLUE, GREEN, ORANGE]):
    ax_.plot(tt, d, color=c, lw=3); ax_.set_ylabel(""); ax_.set_title(lab, fontsize=15, loc="left"); ax_.set_yticks([]); ax_.axhline(0, color=GREY, lw=0.8, ls="--"); clean(ax_)
axs[-1].set_xlabel("time (s)")
fig.tight_layout(); save(fig, "06_delta_curves.png")

# ------------------------------------------------------------------------- A7 GMM (real data, one coefficient of "stop")
import pickle, pandas as pd
from sklearn.mixture import GaussianMixture
df = pd.read_csv(os.path.join(ROOT, "data", "manifest.csv")); F = pickle.load(open(os.path.join(ROOT, "data", "features.pkl"), "rb"))
stop_tr = df[(df.split == "train") & (df.word == "stop")].path
vals = np.concatenate([F[p][:, 1] for p in stop_tr])                      # MFCC c1 (normalised) of all frames, 300 'stop' clips
gm = GaussianMixture(3, random_state=0).fit(vals.reshape(-1, 1)); xs = np.linspace(vals.min(), vals.max(), 500)
fig, ax = plt.subplots(figsize=(11, 5.6)); ax.hist(vals, bins=70, density=True, color="#334155", alpha=0.9, label="real data: c1 of 300 “stop” training clips")
tot = np.zeros_like(xs)
for i, (w_, m_, v_) in enumerate(zip(gm.weights_, gm.means_.ravel(), gm.covariances_.ravel())):
    c = np.exp(-(xs - m_) ** 2 / (2 * v_)) / np.sqrt(2 * np.pi * v_) * w_; tot += c
    ax.plot(xs, c, lw=3, color=[GREEN, ORANGE, "#c084fc"][i], label=f"Gaussian {i+1} (weight {w_:.2f})")
ax.plot(xs, tot, color=ACC, lw=4, label="GMM = sum of Gaussians"); ax.set_xlabel("value of one MFCC feature"); ax.set_ylabel("probability density"); ax.set_yticks([])
ax.legend(fontsize=12, facecolor=PANEL, labelcolor=TXT, loc="upper left"); ax.set_title("A Gaussian Mixture Model fitted to real feature values"); clean(ax)
save(fig, "07_gmm.png")

# ------------------------------------------------------------------------- A8 HMM state diagram (real transition probabilities of the trained 'stop' model)
rec = stat.GMMHMMRecognizer.load(os.path.join(ROOT, "models", "gmm_hmm.pkl")); hm = rec.models["stop"].model; A = hm.transmat_; n = A.shape[0]
fig = plt.figure(figsize=(16, 4.6)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 16); ax.set_ylim(0, 4.6); ax.axis("off")
xs_ = np.linspace(1.2, 14.8, n)
for i, x in enumerate(xs_):
    ax.add_patch(Circle((x, 2.0), 0.55, fc=BLUE, ec=LBLUE, lw=2.5)); ax.text(x, 2.0, f"S{i+1}", ha="center", va="center", fontsize=19, fontweight="bold")
    ax.add_patch(Arc((x, 2.6), 0.7, 0.9, theta1=-20, theta2=200, color=GREY, lw=2)); ax.text(x, 3.55, f"{A[i,i]:.2f}", ha="center", fontsize=13, color=GREY)
    if i < n - 1:
        ax.add_patch(FancyArrowPatch((x + 0.58, 2.0), (xs_[i + 1] - 0.58, 2.0), arrowstyle="-|>", mutation_scale=22, color=TXT, lw=2.5)); ax.text((x + xs_[i + 1]) / 2, 2.25, f"{A[i,i+1]:.2f}", ha="center", fontsize=13, color=ACC)
ax.text(0.15, 2.0, "start", fontsize=14, color=GREEN, va="center", ha="left")
ax.text(8, 0.85, "Hidden states S1 … S8 of the trained “STOP” model (not letters – just stages of the sound)", ha="center", fontsize=16, color=LBLUE)
ax.text(8, 0.25, "yellow = probability of moving forward   grey (above) = probability of staying in the same state   (learned values)", ha="center", fontsize=13, color=GREY)
ax.annotate("", xy=(1.2 - 0.0, 2.0), xytext=(0.9, 2.0)); save(fig, "08_hmm_states.png")

# ------------------------------------------------------------------------- A9 Viterbi alignment (real)
feats = stat.frontend(y); lp, path = rec.models["stop"].viterbi(feats); path = np.array(path)
tf_ = np.arange(len(path)) * HOP / SR
fig, axs = plt.subplots(2, 1, figsize=(13, 6.4), sharex=True, gridspec_kw={"height_ratios": [1, 1.1]})
cols = plt.cm.cool(np.linspace(0.1, 0.95, n))
axs[0].plot(np.arange(len(yt)) / SR, yt, color=GREY, lw=0.6)
for s_ in range(n):
    idx = np.where(path == s_)[0]
    if len(idx): axs[0].axvspan(idx[0] * HOP / SR, (idx[-1] + 1) * HOP / SR, color=cols[s_], alpha=0.5); axs[0].text((idx[0] + idx[-1] + 1) / 2 * HOP / SR, yt.max() * 0.8, f"S{s_+1}", ha="center", fontsize=13, fontweight="bold")
axs[0].set_yticks([]); axs[0].set_title("Real alignment: which hidden state explains which part of “STOP”"); clean(axs[0])
axs[1].step(tf_, path + 1, where="post", color=ACC, lw=3); axs[1].set_yticks(range(1, n + 1)); axs[1].set_yticklabels([f"S{i}" for i in range(1, n + 1)]); axs[1].set_ylabel("state"); axs[1].set_xlabel("time (s)"); clean(axs[1])
fig.tight_layout(); save(fig, "09_viterbi_alignment.png")

# ------------------------------------------------------------------------- A10 GMM + HMM concept
fig = plt.figure(figsize=(16, 5.6)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 16); ax.set_ylim(0, 5.6); ax.axis("off")
heads = [("HMM", "models the SEQUENCE\nof hidden states", BLUE, 2.7), ("GMM", "models the PROBABILITY\nof the features in a state", "#15803d", 8.0), ("GMM-HMM", "both together:\nsequence + feature probabilities", "#b45309", 13.3)]
for h, sub, c, x in heads:
    ax.add_patch(FancyBboxPatch((x - 2.3, 3.9), 4.6, 1.5, boxstyle="round,pad=0.05,rounding_size=0.25", fc=c, ec=TXT, lw=2)); ax.text(x, 4.95, h, ha="center", fontsize=24, fontweight="bold"); ax.text(x, 4.3, sub, ha="center", va="center", fontsize=14)
for xx, sy in ((5.3, "+"), (10.65, "=")):
    ax.text(xx, 4.65, sy, fontsize=44, ha="center", va="center", color=ACC)
for i in range(3):                                                 # HMM picture
    x = 1.1 + i * 1.6; ax.add_patch(Circle((x, 2.2), 0.45, fc=BLUE, ec=LBLUE, lw=2)); ax.text(x, 2.2, f"S{i+1}", ha="center", va="center", fontsize=15, fontweight="bold")
    if i < 2: ax.add_patch(FancyArrowPatch((x + 0.5, 2.2), (x + 1.1, 2.2), arrowstyle="-|>", mutation_scale=18, color=TXT, lw=2))
ax.text(2.7, 1.0, "S1 → S2 → S3 …\nforward in time", ha="center", fontsize=14, color=GREY)
gx = np.linspace(-3, 3, 200); ga = fig.add_axes([7.9 / 16 - 0.1, 0.14, 0.2, 0.3]); ga.axis("off")
for m_, c in ((-1, GREEN), (1, ORANGE)): ga.plot(gx, np.exp(-(gx - m_) ** 2 / 0.9), color=c, lw=3)
ga.plot(gx, np.exp(-(gx + 1) ** 2 / 0.9) + np.exp(-(gx - 1) ** 2 / 0.9), color=ACC, lw=3); ax.text(8.0, 0.45, "several bell curves\n= one state's sound", ha="center", fontsize=14, color=GREY)
for i in range(3):
    x = 11.9 + i * 1.5; ax.add_patch(Circle((x, 2.5), 0.42, fc=BLUE, ec=LBLUE, lw=2)); ax.text(x, 2.5, f"S{i+1}", ha="center", va="center", fontsize=14, fontweight="bold")
    ga2 = fig.add_axes([(x - 0.45) / 16, 0.14, 0.055, 0.2]); ga2.axis("off"); ga2.plot(gx, np.exp(-(gx - 1) ** 2 / 0.9) + 0.7 * np.exp(-(gx + 1.2) ** 2 / 0.5), color=ACC, lw=2)
    ax.plot([x, x], [2.05, 1.95], color=GREY, lw=1.5)
    if i < 2: ax.add_patch(FancyArrowPatch((x + 0.47, 2.5), (x + 1.03, 2.5), arrowstyle="-|>", mutation_scale=16, color=TXT, lw=2))
ax.text(13.3, 0.1, "each state has its own Gaussian mixture", ha="center", fontsize=14, color=GREY)
save(fig, "10_gmm_hmm_concept.png")

# ------------------------------------------------------------------------- A11 likelihood comparison (real scores for this clip)
word, ll, conf = rec.predict_audio(y); adv = ll - ll.min(); order = np.argsort(-ll)
fig, ax = plt.subplots(figsize=(12, 5.6)); names = [rec.words[i].upper() for i in order]
bars = ax.barh(names[::-1], adv[order][::-1], color=[ACC if nme == "STOP" else "#3b82f6" for nme in names[::-1]])
for b_, i in zip(bars, order[::-1]): ax.text(adv[i] + 6, b_.get_y() + b_.get_height() / 2, f"log-likelihood {ll[i]:.0f}" + ("   <- highest" if i == order[0] else ""), va="center", fontsize=14, color=ACC if i == order[0] else TXT, fontweight="bold" if i == order[0] else "normal")
ax.set_xlabel("score advantage over the weakest model (longer bar = more likely)"); ax.set_title("Real scores of the 8 trained word models for this STOP clip"); ax.set_xlim(0, adv.max() * 1.55); ax.set_xticks([]); clean(ax)
save(fig, "11_likelihood_scores.png")

# ------------------------------------------------------------------------- A12 CTC on the real clip
r = neu.transcribe(y); lpn = r["log_probs"]; proc, _, _ = neu.load_wav2vec2(); id2 = {v: k for k, v in proc.tokenizer.get_vocab().items()}; blank = proc.tokenizer.pad_token_id
P_ = lpn.exp().numpy(); best = P_.argmax(1); used = [blank] + [i for i in dict.fromkeys(best.tolist()) if i != blank]
lab = lambda i: "blank" if i == blank else ("space" if id2[i] == "|" else id2[i])
fig = plt.figure(figsize=(16, 5.8)); g = fig.add_gridspec(2, 1, height_ratios=[3, 1.15], hspace=0.35)
ax = fig.add_subplot(g[0]); im = ax.imshow(P_[:, used].T, aspect="auto", cmap="viridis", vmin=0, vmax=1); ax.set_yticks(range(len(used))); ax.set_yticklabels([lab(i) for i in used], fontsize=15)
ax.set_xlabel("frame number (one frame = 20 ms)"); ax.set_title("Wav2Vec2 output: probability of each character in every frame (real)"); fig.colorbar(im, ax=ax, fraction=0.03); clean(ax)
bpl = ["_" if i == blank else id2[i].replace("|", ".") for i in best]; bp = " ".join(bpl[:25]) + "\n" + " ".join(bpl[25:])
ax2 = fig.add_subplot(g[1]); ax2.axis("off"); ax2.set_facecolor(BG)
ax2.text(0.0, 1.0, "best character per frame:\n" + bp, fontsize=15, family="monospace", va="top")
ax2.text(0.0, -0.5, "merge repeats, delete blanks (_)   →   “" + r["text"] + "”", fontsize=18, color=ACC, fontweight="bold")
save(fig, "12_ctc_real.png")

# ------------------------------------------------------------------------- A13 syntactic: phonemes heard -> ranking (real)
heard, _ = syn.recognise_phonemes(y); dec = syn.SyntacticDecoder(syn.COMMAND_GRAMMAR, reject_threshold=0.65); res = dec.decode(heard); top = res["ranking"][:7]
fig, ax = plt.subplots(figsize=(13, 5.6)); labs = [f"{x['sentence']}   [{' '.join(x['phonemes'])}]" for x in top]; ds = [x["distance"] for x in top]
bars = ax.barh(labs[::-1], [max(d, 0.12) for d in ds[::-1]], color=[GREEN if l.startswith("stop ") else "#3b82f6" for l in labs[::-1]])
for b_, d in zip(bars, ds[::-1]): ax.text(max(d, 0.12) + 0.08, b_.get_y() + b_.get_height() / 2, (f"{d:.0f} edits" if d else "0 edits - best match"), va="center", fontsize=14, color=GREEN if d == 0 else TXT, fontweight="bold" if d == 0 else "normal")
ax.set_xlabel("phoneme edit distance to what was heard  (smaller = closer)"); ax.set_xlim(0, max(ds) + 1.2); ax.set_title(f"Heard: [ {' '.join(heard)} ]   →   closest valid sentence: “{res['sentence']}”"); clean(ax)
save(fig, "13_syntactic_ranking.png")

# ------------------------------------------------------------------------- A14 grammar + lexicon card
fig = plt.figure(figsize=(16, 5.8)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 16); ax.set_ylim(0, 5.8); ax.axis("off")
def card(x, w, title, lines, c):
    ax.add_patch(FancyBboxPatch((x, 0.2), w, 5.3, boxstyle="round,pad=0.04,rounding_size=0.25", fc=PANEL, ec=c, lw=2.5)); ax.text(x + w / 2, 5.0, title, ha="center", fontsize=19, fontweight="bold", color=c)
    for i, l in enumerate(lines): ax.text(x + 0.3, 4.3 - i * 0.52, l, fontsize=14.5, family="monospace", va="center")
card(0.2, 5.0, "Lexicon (CMU dictionary)", [f"{w:<6}→ {' '.join(syn.word_to_phonemes(w))}" for w in stat.WORDS], LBLUE)
card(5.5, 5.2, "Grammar (CFG rules)", ["S    → CMD | MOVE", "MOVE → GO DIR", "CMD  → yes | no | up | down", "       left | right | stop | go", "DIR  → up | down | left | right", "GO   → 'go'"], ORANGE)
card(11.0, 4.8, "12 valid sentences", ["yes   no   up   down", "left  right  stop  go", "go up    go down", "go left  go right", "", "anything else = REJECT"], GREEN)
save(fig, "14_lexicon_grammar.png")

# ------------------------------------------------------------------------- A15 parse tree (stop) dark
tree = syn.parse_sentence(syn.COMMAND_GRAMMAR, ["stop"])
fig, ax = plt.subplots(figsize=(4.6, 5.2)); ax.axis("off"); ax.set_facecolor(BG)
pos = {}; lv = []; node = tree; y_ = 0
def walk(tr, d, x):
    pos[id(tr)] = (x, -d)
    if hasattr(tr, "label"):
        for c in tr: walk(c, d + 1, x)
walk(tree, 0, 0)
items = []; node = tree
while hasattr(node, "label"):
    items.append((node.label(), False)); node = node[0]
items.append((f"'{node}'", True))
for i, (tx, leaf) in enumerate(items):
    ax.text(0, -i, tx, ha="center", va="center", fontsize=20, fontweight="bold", color="#052e16" if leaf else "#082f49", bbox=dict(boxstyle="round,pad=0.4", fc="#86efac" if leaf else "#bae6fd", ec="none"))
    if i: ax.annotate("", xy=(0, -i + 0.28), xytext=(0, -(i - 1) - 0.28), arrowprops=dict(arrowstyle="-", color=GREY, lw=2))
ax.set_xlim(-1, 1); ax.set_ylim(-len(items) + 0.5, 0.6); ax.set_title("Parse tree of “stop”", fontsize=17)
save(fig, "15_parse_tree_stop.png")

# ------------------------------------------------------------------------- A16 result charts (dark, real numbers)
shared = {"GMM-HMM": (s1["test_accuracy"], s1["ms_per_clip"], "#3b82f6"), "Wav2Vec2": (s2["words"]["accuracy"], s2["words"]["ms_per_clip"], GREEN), "Syntactic": (s3["words"]["accuracy_forced"], s3["words"]["ms_per_clip"], ORANGE), "CNN (bonus)": (s2["cnn"]["accuracy"], s2["cnn"]["ms_per_clip"], "#a78bfa")}
fig, axs = plt.subplots(1, 2, figsize=(15, 5.4))
nm = list(shared); axs[0].bar(nm, [100 * shared[k][0] for k in nm], color=[shared[k][2] for k in nm]); axs[0].set_ylim(0, 105); axs[0].set_title("Accuracy on 800 unseen-speaker clips (%)")
for i, k in enumerate(nm): axs[0].text(i, 100 * shared[k][0] + 1.5, f"{100*shared[k][0]:.2f}%", ha="center", fontsize=15, fontweight="bold")
axs[1].bar(nm, [shared[k][1] for k in nm], color=[shared[k][2] for k in nm]); axs[1].set_yscale("log"); axs[1].set_ylim(0.2, 600); axs[1].set_title("Time per clip (ms, log scale, CPU)")
for i, k in enumerate(nm): axs[1].text(i, shared[k][1] * 1.15, f"{shared[k][1]:.1f}", ha="center", fontsize=15, fontweight="bold")
for a_ in axs: clean(a_); a_.tick_params(axis="x", labelsize=13)
fig.tight_layout(); save(fig, "16_results_comparison.png")

from matplotlib.colors import LinearSegmentedColormap
def cm_fig(cm, cols, title, name, cmap):
    cm = np.array(cm); fig, ax = plt.subplots(figsize=(7.2, 6.2)); ax.imshow(cm, cmap=LinearSegmentedColormap.from_list("d", ["#0f1b33", cmap]), vmin=0, vmax=100)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=12); ax.set_yticks(range(8)); ax.set_yticklabels(stat.WORDS, fontsize=13)
    for i in range(8):
        for j in range(cm.shape[1]): ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=11, color="white" if cm[i, j] < 60 else "black", fontweight="bold" if cm[i, j] >= 60 else "normal")
    ax.set_xlabel("predicted"); ax.set_ylabel("true word"); ax.set_title(title, fontsize=16); save(fig, name)
cm1 = np.hstack([np.array(s1["confusion"]), np.zeros((8, 1), int)])
cm_fig(cm1, stat.WORDS + ["other"], f"GMM-HMM  {100*s1['test_accuracy']:.2f}%", "17_confusion_gmmhmm.png", "#60a5fa")
cm_fig(s2["words"]["confusion"], s2["words"]["confusion_cols"], f"Wav2Vec2  {100*s2['words']['accuracy']:.2f}%", "18_confusion_wav2vec2.png", "#4ade80")
cm_fig(s3["words"]["confusion"], s3["words"]["confusion_cols"], f"Syntactic  {100*s3['words']['accuracy_forced']:.1f}%", "19_confusion_syntactic.png", "#fb923c")

ab = s3["ablation_lexicon_size"]; fig, ax = plt.subplots(figsize=(10, 5.2)); ks = list(ab); lab_ = ["8-word\ngrammar", "5,000 words,\nno grammar", "115,533 words,\nno grammar"]
bb = ax.bar(lab_, [100 * ab[k]["accuracy"] for k in ks], color=[ORANGE, "#c2410c", "#9a3412"]); ax.set_ylim(0, 105); ax.set_title("Same phoneme front end: effect of the grammar (%)")
for b_, k in zip(bb, ks): ax.text(b_.get_x() + b_.get_width() / 2, 100 * ab[k]["accuracy"] + 1.5, f"{100*ab[k]['accuracy']:.1f}%", ha="center", fontsize=16, fontweight="bold")
clean(ax); save(fig, "20_grammar_ablation.png")

pw = json.load(open(os.path.join(R, "experiment_results.json")))["per_word_accuracy_percent"]
fig, ax = plt.subplots(figsize=(13, 5)); xw = np.arange(8)
for k, (nme, c) in enumerate([("Statistical (GMM-HMM)", "#3b82f6"), ("Neural (Wav2Vec2-CTC)", GREEN), ("Syntactic (Phoneme+CFG)", ORANGE)]):
    ax.bar(xw + (k - 1) * 0.27, [pw[nme][w] for w in stat.WORDS], 0.27, color=c, label=nme.split(" (")[0])
ax.set_xticks(xw); ax.set_xticklabels([w.upper() for w in stat.WORDS]); ax.set_ylabel("accuracy (%)"); ax.legend(facecolor=PANEL, labelcolor=TXT, fontsize=13, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.28)); ax.set_title("Per-word accuracy on the test set"); clean(ax)
save(fig, "21_per_word_accuracy.png")

# ------------------------------------------------------------------------- A17 "STOP through three systems" strip
fig = plt.figure(figsize=(16, 5.4)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 16); ax.set_ylim(0, 5.4); ax.axis("off")
rows = [("Statistical", "#2563eb", ["MFCC numbers", "8 word models", "highest likelihood"], "STOP"), ("Neural", "#15803d", ["raw waveform", "letters per 20 ms", "merge + delete blanks"], "stop"),
        ("Syntactic", "#c2410c", ["phonemes  s t ɑ p", "lexicon + grammar", "0 edits → best sentence"], "stop")]
for i, (nme, c, steps, out) in enumerate(rows):
    yy = 4.2 - i * 1.7
    ax.add_patch(FancyBboxPatch((0.2, yy - 0.5), 2.4, 1.0, boxstyle="round,pad=0.04,rounding_size=0.2", fc=c, ec=TXT, lw=2)); ax.text(1.4, yy, nme, ha="center", va="center", fontsize=17, fontweight="bold")
    for j, s in enumerate(steps):
        x = 3.2 + j * 3.6; ax.add_patch(FancyBboxPatch((x, yy - 0.5), 3.1, 1.0, boxstyle="round,pad=0.04,rounding_size=0.2", fc=PANEL, ec=c, lw=2)); ax.text(x + 1.55, yy, s, ha="center", va="center", fontsize=16.5)
        ax.add_patch(FancyArrowPatch((x - 0.55, yy), (x - 0.05, yy), arrowstyle="-|>", mutation_scale=18, color=TXT, lw=2))
    ax.add_patch(FancyArrowPatch((13.9, yy), (14.3, yy), arrowstyle="-|>", mutation_scale=18, color=TXT, lw=2)); ax.text(15.0, yy, out, ha="center", va="center", fontsize=22, fontweight="bold", color=ACC)
save(fig, "22_stop_three_ways.png")
print("assets:", len(os.listdir(OUT)))
