"""Generate the four notebooks, then EXECUTE them (nbclient) so that every output in them is real."""
import os, sys
import nbformat as nbf
from nbclient import NotebookClient

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
NB = os.path.join(ROOT, "notebooks")
SETUP = '''import os, sys, pickle, json, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.abspath("..")
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.join(ROOT, "data")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
%matplotlib inline
from audio_processing import *
from evaluation import *'''


def nb(cells, name):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell(c[1]) if c[0] == "m" else nbf.v4.new_code_cell(c[1]) for c in cells]
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    path = os.path.join(NB, name)
    NotebookClient(n, timeout=1800, kernel_name="python3", resources={"metadata": {"path": NB}}).execute()
    nbf.write(n, path)
    print("executed + saved", name)


# ------------------------------------------------------------------ 1
nb([
("m", "# 01 - Statistical ASR: MFCC + left-to-right GMM-HMM\n**CAT-2 | RRN 180**\n\nOne HMM per word. Every state emits MFCC vectors from a Gaussian Mixture. Parameters are learned with **Baum-Welch (EM)**. Recognition = forward-algorithm likelihood, highest wins."),
("c", SETUP + "\nimport statistical_asr as stat\ndf = pd.read_csv(os.path.join(DATA, 'manifest.csv'))\nprint(df[df.split.isin(['train','val','test'])].groupby(['split','word']).size().unstack(0))\nsp = {s:set(df[df.split==s].speaker) for s in ['train','val','test']}\nprint('speaker overlap train/val/test:', len(sp['train']&sp['val']), len(sp['train']&sp['test']), len(sp['val']&sp['test']))"),
("m", "## 1. Features: MFCC + delta + delta-delta (39 per 10 ms frame)"),
("c", "p = df[(df.split=='test')&(df.word=='left')].path.iloc[0]\ny = load_audio(os.path.join(DATA,p))\nplot_waveform(y,title='\"left\"'); plot_spectrogram(y); plot_mfcc(trim_silence(y,25))\nplt.show()\nprint('feature matrix shape (frames x 39):', stat.frontend(y).shape)"),
("m", "## 2. Left-to-right topology\nFrom state *i* the model can only stay or move to *i+1*; zeros in the transition matrix stay zero during EM."),
("c", "sp0, tm = stat.left_to_right_matrices(5)\nprint('start probabilities:', sp0)\nprint(np.round(tm,2))"),
("m", "## 3. Training (Baum-Welch)\nThe trained model is stored in `models/gmm_hmm.pkl` (made by `scripts/stage1_statistical.py`, which also ran the validation grid-search). Set `RETRAIN=True` to train again here (~25 s)."),
("c", "RETRAIN = False\nF = pickle.load(open(os.path.join(DATA,'features.pkl'),'rb'))\ntr,va,te = (df[df.split==s] for s in ('train','val','test'))\nif RETRAIN:\n    g = stat.group_by_word([F[p] for p in tr.path], list(tr.word))\n    rec = stat.GMMHMMRecognizer(n_states=8, n_mix=3, n_iter=15).fit(g)\nelse:\n    rec = stat.GMMHMMRecognizer.load(os.path.join(ROOT,'models','gmm_hmm.pkl'))\nprint('states per word:', rec.cfg['n_states'], '| mixtures per state:', rec.cfg['n_mix'])\nm = rec.models['yes'].model\nprint('learned transition matrix of the word \"yes\":'); print(np.round(m.transmat_,2))"),
("c", "s1 = json.load(open(os.path.join(ROOT,'results','stage1_statistical.json')))\nprint(pd.DataFrame(s1['grid_search']).round(3).to_string(index=False))\nImage = __import__('IPython.display').display.Image\nImage(filename=os.path.join(ROOT,'results','gmm_hmm_grid_search.png'))"),
("m", "## 4. Recognition: forward-algorithm likelihoods"),
("c", "y = load_audio(os.path.join(DATA,p))\nword, ll, conf = rec.predict_audio(y)\nprint('predicted:', word, '| confidence', round(conf,2))\nprint(pd.Series(ll, index=rec.words).round(1).sort_values(ascending=False))\nvl, path = rec.models[word].viterbi(stat.frontend(y))\nprint('Viterbi state path (frame -> state):', path.tolist())"),
("m", "## 5. Test-set evaluation (800 clips, speakers never seen in training)"),
("c", "Fte = [F[q] for q in te.path]\nr = stat.evaluate(rec, Fte, list(te.word))\nprint('TEST accuracy: %.2f%%   WER: %.2f%%   %.1f ms/clip' % (100*r['accuracy'], 100*wer(list(te.word), r['preds']), r['ms_per_clip']))\nplot_confusion(r['cm'], WORDS, 'GMM-HMM confusion matrix (test)'); plt.show()\nprint(pd.crosstab(pd.Series(list(te.word),name='true'), pd.Series(r['preds'],name='pred')).loc[WORDS, WORDS])"),
], "01_statistical_gmm_hmm.ipynb")

# ------------------------------------------------------------------ 2
nb([
("m", "# 02 - Neural ASR: Wav2Vec2 + CTC\n**Pretrained** `facebook/wav2vec2-base-960h` (we do not train it). Raw waveform -> 20 ms frames -> character probabilities -> greedy CTC decoding -> text."),
("c", SETUP + "\nimport neural_asr as neu\nimport torch\ndf = pd.read_csv(os.path.join(DATA,'manifest.csv')); te = df[df.split=='test']"),
("m", "## 1. From waveform to character probabilities"),
("c", "p = te[te.word=='stop'].path.iloc[0]; y = load_audio(os.path.join(DATA,p))\nr = neu.transcribe(y)\nlp = r['log_probs']\nprint('samples:', len(y), '-> frames:', lp.shape[0], '| vocabulary size:', lp.shape[1])\nproc,_,_ = neu.load_wav2vec2(); id2 = {v:k for k,v in proc.tokenizer.get_vocab().items()}\nbest = lp.argmax(-1).tolist()\nprint('best path per frame:', ' '.join(id2[i] if i!=proc.tokenizer.pad_token_id else '_' for i in best))\nplt.figure(figsize=(8,3)); plt.imshow(lp.exp().T.numpy(), aspect='auto', origin='lower'); plt.xlabel('frame (20 ms)'); plt.ylabel('token id'); plt.title('CTC output probabilities'); plt.show()"),
("m", "## 2. Greedy CTC decoding (our own implementation)\n1. argmax per frame  2. merge repeated tokens  3. delete blanks  4. `|` -> space.  We check that it equals the Hugging Face decoder."),
("c", "print('ours :', r['text']); print('HF    :', neu.transcribe_hf(y))\nchk = te.sample(30, random_state=0)\nprint('identical on 30 random clips:', sum(neu.transcribe(load_audio(os.path.join(DATA,q)))['text']==neu.transcribe_hf(load_audio(os.path.join(DATA,q))) for q in chk.path), '/ 30')"),
("m", "## 3. Shared 8-word test set (results of `scripts/stage2_neural.py`, 800 clips)"),
("c", "s2 = json.load(open(os.path.join(ROOT,'results','stage2_neural.json')))\nw = s2['words']\nprint('accuracy %.2f%% | WER %.2f%% | %.1f ms/clip | empty outputs: %d' % (100*w['accuracy'],100*w['wer'],w['ms_per_clip'],w['n_empty_outputs']))\nprint('most frequent errors (true, predicted, count):')\nfor e in w['top_errors'][:10]: print('  ', e)\nplot_confusion(np.array(w['confusion']), w['confusion_cols'], 'Wav2Vec2 confusion matrix (test)'); plt.show()"),
("m", "## 4. Open vocabulary: LibriSpeech test-clean sample (20 utterances)"),
("c", "ld = pd.read_csv(os.path.join(ROOT,'results','pred_neural_librispeech.csv')).fillna('')\nprint('WER = %.2f%%' % (100*wer(list(ld.reference), list(ld.hypothesis))))\nfor _,row in ld.head(4).iterrows(): print('REF:',row.reference,'\\nHYP:',row.hypothesis,'\\n')"),
("m", "## 5. Synthetic joined sentences (SYNTHETIC: real single-word recordings glued together)"),
("c", "sd = pd.read_csv(os.path.join(ROOT,'results','pred_neural_sentences.csv')).fillna('')\nprint('WER %.1f%%' % (100*wer(list(sd.true), list(sd.pred))))\nprint(sd.assign(correct=sd.true==sd.pred).groupby('true').correct.mean().round(2))"),
("m", "## 6. Bonus: small CNN on log-mel spectrograms (24k parameters, trained from scratch)"),
("c", "c = s2['cnn']\nprint('CNN test accuracy %.2f%% | best val %.2f%% | %d params | train %.0f s' % (100*c['accuracy'],100*c['best_val_accuracy'],c['params'],c['train_seconds']))\nplt.plot(c['val_curve']); plt.xlabel('epoch'); plt.ylabel('validation accuracy'); plt.show()"),
], "02_neural_wav2vec2.ipynb")

# ------------------------------------------------------------------ 3
nb([
("m", "# 03 - Syntactic ASR: phonemes -> lexicon -> CFG -> best valid sentence\n\n**Pipeline:** audio -> *phoneme recogniser* -> phoneme sequence -> *lexicon* + *context-free grammar* -> phoneme edit distance -> best valid sentence -> parse tree.\n\n**Pretrained part (honest):** the phoneme recogniser is `vitouphy/wav2vec2-xls-r-300m-timit-phoneme` (outputs phonemes only, never words). Lexicon = CMUdict (NLTK). Grammar, candidate generation, edit distance, rejection and parse tree are our code."),
("c", SETUP + "\nimport syntactic_asr as syn\ndf = pd.read_csv(os.path.join(DATA,'manifest.csv'))\nC = pickle.load(open(os.path.join(DATA,'phonemes.pkl'),'rb'))   # phoneme sequences cached by scripts/stage3_syntactic.py"),
("m", "## 1. Lexicon (word -> phonemes)"),
("c", "for w in WORDS: print(f'{w:6s}', ' '.join(syn.word_to_phonemes(w)))"),
("m", "## 2. Context-free grammar and the sentences it can generate"),
("c", "print(syn.COMMAND_GRAMMAR)\ndec = syn.SyntacticDecoder(syn.COMMAND_GRAMMAR, weighted=False, reject_threshold=0.65)\nprint(len(dec.sentences), 'valid sentences:'); print([' '.join(s) for s in dec.sentences])"),
("m", "## 3. Step by step on one recording\n(a) pretrained phoneme front end (b) edit distance to every valid sentence (c) choose best (d) parse tree"),
("c", "sd = pd.read_csv(os.path.join(DATA,'sentences.csv'))\nclip = sd[sd.text=='go left'].path.iloc[1]\nheard = C[clip][0]\nprint('heard phonemes:', ' '.join(heard))\nres = dec.decode(heard)\nprint(pd.DataFrame([dict(sentence=x['sentence'], phonemes=' '.join(x['phonemes']), edit_distance=x['distance'], normalised=round(x['norm'],2)) for x in res['ranking']]).to_string(index=False))\nprint('\\nRECOGNISED:', res['sentence'])\nprint(res['tree'])\nsyn.draw_tree(res['tree']); plt.show()"),
("m", "## 4. Phoneme edit distance by hand"),
("c", "a = syn.word_to_phonemes('left'); b = ['l','ɛ','f']\nprint(a, 'vs', b, '-> distance', syn.phoneme_edit_distance(a,b))"),
("m", "## 5. Evaluation on the shared 800-clip test set"),
("c", "s3 = json.load(open(os.path.join(ROOT,'results','stage3_syntactic.json'), encoding='utf-8'))\nw = s3['words']\nprint('validation: plain vs weighted distance', s3['val_accuracy_plain_vs_weighted'])\nprint('rejection threshold (chosen on validation):', round(s3['reject_threshold'],2))\nprint('accuracy (forced choice) %.2f%% | with rejection %.2f%% | front-end+decode %.1f ms/clip' % (100*w['accuracy_forced'],100*w['accuracy_with_rejection'],w['ms_per_clip']))\nplot_confusion(np.array(w['confusion']), w['confusion_cols'], 'Syntactic ASR confusion matrix (test)'); plt.show()\nprint('most frequent errors (true, predicted, heard phonemes, count):')\nfor e in w['top_errors'][:8]: print('  ', e)"),
("m", "## 6. How the grammar constrains recognition\n**(a) Same phoneme front end, different lexicon:** with no grammar the decoder picks the nearest word of a big dictionary - many more wrong words are possible.\n**(b) Out-of-vocabulary words** (on, off, cat, dog ...) should be rejected.\n**(c) A stricter grammar** makes bare 'up/down/left/right' illegal."),
("c", "ab = s3['ablation_lexicon_size']\nfor k,v in ab.items(): print(f\"{k:36s} words={v['n_words']:>7,}  accuracy={100*v['accuracy']:.1f}%\")\nprint('\\nOOV words rejected:', round(100*s3['oov_rejection']['rejection_rate'],1), 'percent, n =', s3['oov_rejection']['n'])\nprint('\\nstrict grammar on ISOLATED words, accuracy per word:'); print({k: round(100*v) for k,v in s3['strict_grammar_on_isolated_words']['per_word']})\nImage = __import__('IPython.display').display.Image\nImage(filename=os.path.join(ROOT,'results','grammar_ablation.png'))"),
("c", "ps = pd.read_csv(os.path.join(ROOT,'results','pred_syntactic_sentences.csv'))\nprint(json.dumps(s3['sentences'], indent=1))\nprint(ps.assign(correct=ps.pred==ps.true, rejected=ps.pred=='<REJECTED>').groupby('true')[['correct','rejected']].mean().round(2))"),
], "03_syntactic_asr.ipynb")

# ------------------------------------------------------------------ 4
nb([
("m", "# 04 - Demo and evaluation: all three approaches side by side\nEverything below is read from real experiment outputs in `results/` (nothing typed in by hand)."),
("c", SETUP + "\nfrom IPython.display import Image, display\nR = os.path.join(ROOT,'results')\nm = pd.read_csv(os.path.join(R,'metrics.csv')); m"),
("m", "## Shared test set: accuracy, WER, time"),
("c", "display(Image(filename=os.path.join(R,'comparison.png')))\ndisplay(Image(filename=os.path.join(R,'confusion_matrix.png')))\ndisplay(Image(filename=os.path.join(R,'per_word_accuracy.png')))"),
("m", "## Disagreements: where do the approaches differ?"),
("c", "ps=pd.read_csv(os.path.join(R,'pred_statistical.csv')); pn=pd.read_csv(os.path.join(R,'pred_neural.csv')).fillna(''); py=pd.read_csv(os.path.join(R,'pred_syntactic.csv')).fillna('')\nd = pd.DataFrame({'true':ps.true,'GMM-HMM':ps.pred,'Wav2Vec2':pn.pred,'Syntactic':py.pred})\nok = pd.DataFrame({'GMM-HMM':d['GMM-HMM']==d.true,'Wav2Vec2':d['Wav2Vec2']==d.true,'Syntactic':d['Syntactic']==d.true})\nprint('all three correct :', ok.all(axis=1).sum(), '/ 800')\nprint('all three wrong   :', (~ok).all(axis=1).sum(), '/ 800')\nprint('at least one right:', ok.any(axis=1).sum(), '/ 800')\nprint('\\nexamples where they disagree:'); d[~(ok.all(axis=1))].head(12)"),
("m", "## Open-vocabulary and sentence experiments"),
("c", "s2=json.load(open(os.path.join(R,'stage2_neural.json'))); s3=json.load(open(os.path.join(R,'stage3_syntactic.json'),encoding='utf-8'))\nprint('LibriSpeech (20 utt) Wav2Vec2 WER: %.2f%%  (GMM-HMM and syntactic cannot do this: closed vocabulary)' % (100*s2['librispeech']['wer']))\nprint('Synthetic sentences - Wav2Vec2 WER %.1f%%' % (100*s2['sentences']['wer']))\nprint('Synthetic sentences - Syntactic', json.dumps(s3['sentences']))"),
("c", "display(Image(filename=os.path.join(R,'grammar_ablation.png')))\ndisplay(Image(filename=os.path.join(R,'parse_tree_go_left.png')))"),
("m", "## Live demo\nRun the Gradio app from a terminal:\n```\npython app/app.py\n```\nScreenshots of the real app are stored in `screenshots/`."),
("c", "display(Image(filename=os.path.join(ROOT,'screenshots','app_synthetic_go_left.png'), width=700))"),
], "04_demo_and_evaluation.ipynb")
