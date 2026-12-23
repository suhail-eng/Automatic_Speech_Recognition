"""Stage 2 - Wav2Vec2-CTC evaluation (shared test set, sentences, LibriSpeech) + bonus CNN."""
import os, sys, time, json
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np, pandas as pd, torch, torch.nn as nn
from neural_asr import *
from audio_processing import load_audio, fix_length
from evaluation import *
DATA = os.path.join(ROOT, "data")
df = pd.read_csv(os.path.join(DATA, "manifest.csv"))
te = df[df.split == "test"]
res = {}

# ---------- 1) Wav2Vec2 on the shared 8-word test set ----------
transcribe(load_audio(os.path.join(DATA, te.path.iloc[0])))          # warm-up (model load excluded from timing)
hyps, confs, secs = [], [], []
for p in te.path:
    y = load_audio(os.path.join(DATA, p))
    r = transcribe(y)
    hyps.append(r["text"]); confs.append(r["confidence"]); secs.append(r["seconds"])
refs = list(te.word)
res["words"] = dict(accuracy=accuracy(refs, hyps), wer=wer(refs, hyps), ms_per_clip=1000 * float(np.mean(secs)),
                    mean_confidence=float(np.mean(confs)),
                    n_empty_outputs=int(sum(h == "" for h in hyps)))
cm, cols = confusion(refs, hyps)
res["words"]["confusion"] = cm.tolist(); res["words"]["confusion_cols"] = cols
errs = pd.DataFrame({"true": refs, "pred": hyps})
errs = errs[errs.true != errs.pred]
res["words"]["top_errors"] = errs.value_counts().head(15).reset_index().values.tolist()
pd.DataFrame({"path": te.path, "true": refs, "pred": hyps, "confidence": confs}).to_csv(os.path.join(ROOT, "results", "pred_neural.csv"), index=False)
print("words", {k: v for k, v in res["words"].items() if k not in ("confusion",)}, flush=True)

# ---------- 2) Synthetic joined sentences ----------
sd = pd.read_csv(os.path.join(DATA, "sentences.csv"))
sh = [transcribe(load_audio(os.path.join(DATA, p)))["text"] for p in sd.path]
res["sentences"] = dict(wer=wer(list(sd.text), sh),
                        wer_in_grammar=wer(list(sd.text[sd.in_grammar]), [h for h, g in zip(sh, sd.in_grammar) if g]),
                        sentence_accuracy=accuracy(list(sd.text), sh))
pd.DataFrame({"path": sd.path, "true": sd.text, "pred": sh}).to_csv(os.path.join(ROOT, "results", "pred_neural_sentences.csv"), index=False)
print("sentences", res["sentences"], flush=True)

# ---------- 3) LibriSpeech test-clean sample (open vocabulary) ----------
ld = pd.read_csv(os.path.join(DATA, "librispeech.csv"))
lh, lsec = [], []
for p in ld.path:
    r = transcribe(load_audio(os.path.join(DATA, p))); lh.append(r["text"]); lsec.append(r["seconds"])
res["librispeech"] = dict(n_utts=len(ld), wer=wer(list(ld.reference), lh), total_audio_sec=float(ld.seconds.sum()),
                          total_compute_sec=float(sum(lsec)), rtf=float(sum(lsec) / ld.seconds.sum()))
pd.DataFrame({"id": ld.id, "reference": ld.reference, "hypothesis": lh}).to_csv(os.path.join(ROOT, "results", "pred_neural_librispeech.csv"), index=False)
print("libri", res["librispeech"], flush=True)

# ---------- 4) Verify our hand-written greedy CTC decoder == Hugging Face decoder ----------
chk = te.sample(50, random_state=0)
same = sum(transcribe(load_audio(os.path.join(DATA, p)))["text"] == transcribe_hf(load_audio(os.path.join(DATA, p))) for p in chk.path)
res["greedy_decoder_matches_hf"] = f"{same}/50"

# ---------- 5) Bonus CNN ----------
torch.manual_seed(180); np.random.seed(180)
def feats(sub): return np.stack([logmel(load_audio(os.path.join(DATA, p))) for p in sub.path])
tr, va = df[df.split == "train"], df[df.split == "val"]
Xtr, Xva, Xte = feats(tr), feats(va), feats(te)
w2i = {w: i for i, w in enumerate(WORDS)}
ytr, yva, yte = (torch.tensor([w2i[w] for w in s.word]) for s in (tr, va, te))
tt = lambda X: torch.tensor(X).unsqueeze(1)
Xtr_t, Xva_t, Xte_t = tt(Xtr), tt(Xva), tt(Xte)
net = CommandCNN(8); opt = torch.optim.Adam(net.parameters(), 2e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 30); lossf = nn.CrossEntropyLoss()
best, best_state, hist = 0, None, []
t0 = time.time()
for ep in range(30):
    net.train(); perm = torch.randperm(len(Xtr_t))
    for i in range(0, len(perm), 64):
        idx = perm[i:i + 64]
        xb = Xtr_t[idx]
        shift = np.random.randint(-8, 9); xb = torch.roll(xb, shift, dims=3)        # time-shift augmentation
        opt.zero_grad(); l = lossf(net(xb), ytr[idx]); l.backward(); opt.step()
    sched.step(); net.eval()
    with torch.no_grad(): va_acc = (net(Xva_t).argmax(1) == yva).float().mean().item()
    hist.append(va_acc)
    if va_acc > best: best, best_state = va_acc, {k: v.clone() for k, v in net.state_dict().items()}
train_sec = time.time() - t0
net.load_state_dict(best_state); net.eval()
t1 = time.time()
with torch.no_grad(): pred = net(Xte_t).argmax(1)
cnn_ms = 1000 * (time.time() - t1) / len(Xte_t)
cpred = [WORDS[i] for i in pred.tolist()]
cm, cols = confusion(refs, cpred)
res["cnn"] = dict(accuracy=accuracy(refs, cpred), wer=wer(refs, cpred), ms_per_clip=cnn_ms, best_val_accuracy=best,
                  train_seconds=train_sec, params=sum(p.numel() for p in net.parameters()), confusion=cm.tolist(), val_curve=hist)
torch.save(best_state, os.path.join(ROOT, "models", "command_cnn.pt"))
pd.DataFrame({"path": te.path, "true": refs, "pred": cpred}).to_csv(os.path.join(ROOT, "results", "pred_cnn.csv"), index=False)
print("cnn", {k: v for k, v in res["cnn"].items() if k not in ("confusion", "val_curve")})
json.dump(res, open(os.path.join(ROOT, "results", "stage2_neural.json"), "w"), indent=2, ensure_ascii=False)
