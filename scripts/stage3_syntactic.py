"""Stage 3 - syntactic ASR: phoneme front-end -> lexicon + CFG decoding. Includes ablations (grammar vs no grammar)."""
import os, sys, time, json, pickle
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np, pandas as pd
from syntactic_asr import *
from audio_processing import load_audio
from evaluation import *
DATA = os.path.join(ROOT, "data")
CACHE = os.path.join(DATA, "phonemes.pkl")
df = pd.read_csv(os.path.join(DATA, "manifest.csv"))
sd = pd.read_csv(os.path.join(DATA, "sentences.csv"))
paths = list(df.path) + list(sd.path)

# ---- 1) pretrained phoneme front end over every clip (cached) ----
if os.path.exists(CACHE):
    C = pickle.load(open(CACHE, "rb"))
else:
    recognise_phonemes(load_audio(os.path.join(DATA, paths[0])))           # warm-up
    C = {}
    for i, p in enumerate(paths):
        t = time.perf_counter()
        ph, _ = recognise_phonemes(load_audio(os.path.join(DATA, p)))
        C[p] = (ph, time.perf_counter() - t)
        if i % 200 == 0:
            print(i, len(paths), flush=True)
    pickle.dump(C, open(CACHE, "wb"))
front_ms = 1000 * float(np.mean([C[p][1] for p in df[df.split == "test"].path]))


def part(s):
    return df[df.split == s]


va, te, ova, ote = part("val"), part("test"), part("oov_val"), part("oov_test")
res = dict(frontend_ms_per_clip=front_ms)


def run(dec, sub):
    t = time.perf_counter()
    out = [dec.decode(C[p][0]) for p in sub.path]
    return out, 1000 * (time.perf_counter() - t) / len(sub)


# ---- 2) choose phoneme-distance type on VALIDATION ----
choice = {}
for weighted in (False, True):
    dec = SyntacticDecoder(COMMAND_GRAMMAR, weighted=weighted, reject_threshold=None)
    out, _ = run(dec, va)
    choice[weighted] = accuracy(list(va.word), [o["best_guess"] for o in out])
best_w = max(choice, key=choice.get)
res["val_accuracy_plain_vs_weighted"] = {"plain": choice[False], "weighted": choice[True],
                                         "chosen": "weighted" if best_w else "plain"}
print(res["val_accuracy_plain_vs_weighted"])

# ---- 3) choose rejection threshold on VALIDATION (in-vocab val vs OOV val) ----
dec = SyntacticDecoder(COMMAND_GRAMMAR, weighted=best_w, reject_threshold=None)
iv, _ = run(dec, va)
oo, _ = run(dec, ova)
best_t, best_score, curve = 1.0, -1, []
for t in np.arange(0.2, 1.01, 0.05):
    acc_iv = np.mean([(o["norm"] <= t) and (o["best_guess"] == w) for o, w in zip(iv, va.word)])
    rej_oov = np.mean([o["norm"] > t for o in oo])
    score = 0.5 * (acc_iv + rej_oov)
    curve.append(dict(threshold=float(t), val_inv_correct_accept=float(acc_iv), val_oov_reject=float(rej_oov), score=float(score)))
    if score > best_score:
        best_score, best_t = score, float(t)
res["reject_threshold"] = best_t
res["threshold_curve"] = curve
print("threshold", best_t)

# ---- 4) TEST: closed-set (no rejection) and with rejection ----
dec = SyntacticDecoder(COMMAND_GRAMMAR, weighted=best_w, reject_threshold=best_t)
out, dec_ms = run(dec, te)
refs = list(te.word)
forced = [o["best_guess"] for o in out]
final = [o["sentence"] or "" for o in out]
res["words"] = dict(accuracy_forced=accuracy(refs, forced), accuracy_with_rejection=accuracy(refs, final),
                    wer=wer(refs, forced), wer_with_rejection=wer(refs, final),
                    ms_per_clip=front_ms + dec_ms, decode_ms=dec_ms,
                    rejected_in_vocab=int(sum(o["rejected"] for o in out)))
cm, cols = confusion(refs, forced)
res["words"]["confusion"] = cm.tolist()
res["words"]["confusion_cols"] = cols
errs = pd.DataFrame({"true": refs, "pred": forced, "heard": [" ".join(C[p][0]) for p in te.path]})
res["words"]["top_errors"] = errs[errs.true != errs.pred].value_counts().head(15).reset_index().values.tolist()
pd.DataFrame({"path": list(te.path), "true": refs, "pred": forced, "pred_with_reject": final, "heard": list(errs.heard),
              "norm_dist": [o["norm"] for o in out]}).to_csv(os.path.join(ROOT, "results", "pred_syntactic.csv"), index=False)
print("words", {k: v for k, v in res["words"].items() if k not in ("confusion",)}, flush=True)

# OOV words: rejection rate (test)
oo_t, _ = run(dec, ote)
res["oov_rejection"] = dict(n=len(ote), rejection_rate=float(np.mean([o["rejected"] for o in oo_t])),
                            example=[(w, o["best_guess"], round(o["norm"], 2)) for w, o in list(zip(ote.word, oo_t))[::12]])
print("oov", res["oov_rejection"]["rejection_rate"])

# ---- 5) ABLATION: what does the grammar buy us?  (isolated-word test set) ----
import nltk
from nltk.corpus import brown
try:
    brown.words()[:1]
except LookupError:
    nltk.download("brown", quiet=True)
from collections import Counter
freq = Counter(w.lower() for w in brown.words() if w.isalpha())
cm_ = cmudict()
ranked = [w for w, _ in freq.most_common() if w in cm_]
rset = set(ranked)
rest = sorted(w for w in cm_ if w.isalpha() and w not in rset)
abl = {"8-word grammar (words only)": dict(n_words=8, accuracy=accuracy(refs, forced), wer=wer(refs, forced))}
for name, words in [("5,000-word lexicon, no grammar", ranked[:5000]),
                    ("full CMUdict lexicon, no grammar", ranked + rest)]:
    u = UnconstrainedLexiconDecoder(words)
    t = time.perf_counter()
    pr = [u.decode(C[p][0])[0] for p in te.path]
    ms = 1000 * (time.perf_counter() - t) / len(te)
    abl[name] = dict(n_words=len(words), accuracy=accuracy(refs, pr), wer=wer(refs, pr), decode_ms=ms)
    print(name, abl[name], flush=True)
res["ablation_lexicon_size"] = abl

# ---- 6) Sentences (synthetic joined) ----
fullg = SyntacticDecoder(COMMAND_GRAMMAR, weighted=best_w, reject_threshold=best_t)
strict = SyntacticDecoder(STRICT_GRAMMAR, weighted=best_w, reject_threshold=best_t)
sres = {}
for gname, d in [("command grammar (12 sentences)", fullg), ("strict grammar (7 sentences)", strict)]:
    o, _ = run(d, sd)
    ing = sd.in_grammar.values
    pred = [x["sentence"] or "" for x in o]
    in_gram_ok = np.mean([p == t for p, t, g in zip(pred, sd.text, ing) if g])
    oog_rej = np.mean([x["rejected"] for x, g in zip(o, ing) if not g])
    sres[gname] = dict(in_grammar_sentence_accuracy=float(in_gram_ok), out_of_grammar_rejection_rate=float(oog_rej),
                       wer=wer(list(sd.text), pred))
res["sentences"] = sres
# the strict grammar vs the isolated words (up/down/left/right become illegal alone)
o, _ = run(strict, te)
res["strict_grammar_on_isolated_words"] = dict(
    accuracy_forced=accuracy(refs, [x["best_guess"] for x in o]),
    per_word=[(w, accuracy([r for r in refs if r == w], [x["best_guess"] for x, r in zip(o, refs) if r == w])) for w in WORDS])
o2, _ = run(fullg, sd)
pd.DataFrame({"path": sd.path, "true": sd.text, "in_grammar": sd.in_grammar,
              "heard": [" ".join(C[p][0]) for p in sd.path],
              "pred": [x["sentence"] or "<REJECTED>" for x in o2], "best_guess": [x["best_guess"] for x in o2],
              "norm_dist": [x["norm"] for x in o2]}).to_csv(os.path.join(ROOT, "results", "pred_syntactic_sentences.csv"), index=False)
print("sentences", json.dumps(sres, indent=1))

# ---- 7) Example: ranking table + parse tree figure ----
ex = None
for _, cand in sd[sd.text == "go left"].iterrows():      # first go-left clip that is recognised correctly
    r = fullg.decode(C[cand.path][0])
    if r["sentence"] == "go left":
        ex = cand
        break
res["example"] = dict(clip=ex.path, heard=r["heard"], best=r["sentence"],
                      ranking=[(x["sentence"], x["distance"], round(x["norm"], 2)) for x in r["ranking"]])
fig = draw_tree(r["tree"], "Parse tree of the recognised sentence: 'go left'")
fig.savefig(os.path.join(ROOT, "results", "parse_tree_go_left.png"), dpi=150)
res["lexicon_example"] = {w: " ".join(word_to_phonemes(w)) for w in WORDS}
res["grammar_sentences"] = [" ".join(s) for s in fullg.sentences]
json.dump(res, open(os.path.join(ROOT, "results", "stage3_syntactic.json"), "w"), indent=2, ensure_ascii=False)
print("DONE")
