# ASR_CAT2_RRN180 - Automatic Speech Recognition: Statistical vs Neural vs Syntactic

CAT 2 case study, RRN 180. Three genuinely different ASR approaches, implemented, trained/run and evaluated on the same data, with an integrated Gradio app, report, slides and viva notes.

## Quick start

```bash
pip install -r requirements.txt
python app/app.py            # then open http://127.0.0.1:7860
```
(The app takes 30-60 s to start because it loads the models. Models/data needed by the app are already in `models/` and `data/`.
Wav2Vec2 weights are downloaded from Hugging Face on first run and cached in your user folder - internet needed once.)

## The three approaches

| | Approach | Core algorithm | Trained here? |
|---|---|---|---|
| 1 | Statistical | MFCC(+delta,+delta-delta) -> left-to-right **GMM-HMM** per word, Baum-Welch, forward-algorithm scoring (`src/statistical_asr.py`) | Yes |
| 2 | Neural | pretrained **Wav2Vec2 + CTC**, own greedy CTC decoder (`src/neural_asr.py`) | No (pretrained: facebook/wav2vec2-base-960h) |
| 3 | Syntactic | pretrained **phoneme recogniser** -> **CMUdict lexicon** -> **CFG** (NLTK) -> **phoneme edit distance** -> parse tree, with rejection (`src/syntactic_asr.py`) | Grammar/decoder are ours; phoneme model pretrained (vitouphy/wav2vec2-xls-r-300m-timit-phoneme) |

## Measured results (real runs; 800-clip speaker-independent test set, 8 words)

| Approach | Accuracy | WER | Time / clip (CPU) |
|---|---|---|---|
| Statistical GMM-HMM | 85.75% | 14.25% | 6.4 ms |
| Neural Wav2Vec2-CTC | 70.88% | 30.00% | 62.2 ms |
| Syntactic phoneme+CFG | 91.00% | 9.00% | 148.6 ms |
| CNN (bonus) | 82.75% | 17.25% | 0.35 ms |

* Wav2Vec2 on 20 LibriSpeech test-clean utterances (open vocabulary, evaluated separately): **WER 1.84%**.
* Syntactic: 97.9% of out-of-vocabulary words rejected; without the grammar the same phoneme front end gets 69.5% (5,000-word lexicon) / 66.6% (full dictionary).
* Synthetic joined sentences (200 clips, **SYNTHETIC**): Wav2Vec2 WER 34.5%; syntactic recognised 72% of in-grammar sentences exactly but rejected only 16% of out-of-grammar ones.

Full tables, confusion matrices and discussion are in `reports/ASR_Case_Study.pdf` and `results/`.
Honest notes: small samples, single run, synthetic sentence clips, pretrained components clearly labelled; microphone recording in the app was not tested automatically (file upload was).

## Folder map

```
app/app.py                    Gradio application (run this)
app/examples/                 real example clips for the demo
src/                          audio_processing, statistical_asr, neural_asr, syntactic_asr, evaluation, data_prep
scripts/                      stage1-4 experiment scripts, run_all.py, report / slide / diagram / screenshot builders
notebooks/                    01..04 notebooks (executed, outputs included)
data/                         manifest.csv, speech_commands/ (2,400+480+800 clips + OOV), sentences/, librispeech/, cached features
models/                       gmm_hmm.pkl, command_cnn.pt
results/                      metrics.csv, comparison.png, confusion_matrix.png, experiment_results.json, per-stage JSON/CSV, extra charts
reports/                      ASR_Case_Study.docx / .pdf (+ figures/)
presentation/                 ASR_CAT2_Presentation.pptx (18 slides)
viva/                         viva_questions.md, presentation_script.md
screenshots/                  real screenshots of the running app
```

## Reproduce everything

```bash
python scripts/run_all.py     # data prep, features, GMM-HMM training, neural + syntactic evaluation, summary, notebooks, report, slides (~25 min on CPU)
```
(`data/raw/` holds the 2.4 GB Speech Commands archive and the LibriSpeech archive; delete them if you need disk space - they are only used by `src/data_prep.py`.)

## Notes
* Pretrained models are *used*, not claimed as ours - see report Appendix A.
* Neural and syntactic systems use different pretrained networks, so their comparison also reflects those models' training data.
* No eSpeak/phonemizer was needed: lexicon phonemes come from CMUdict converted to the IPA symbols of the phoneme model.
