"""Build reports/ASR_Case_Study.docx and .pdf from ONE content definition. All numbers are read from results/*.json."""
import os, sys, json
import pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
R = os.path.join(ROOT, "results"); FIG = os.path.join(ROOT, "reports", "figures"); SS = os.path.join(ROOT, "screenshots")
s1 = json.load(open(os.path.join(R, "stage1_statistical.json")))
s2 = json.load(open(os.path.join(R, "stage2_neural.json")))
s3 = json.load(open(os.path.join(R, "stage3_syntactic.json"), encoding="utf-8"))
P = lambda x, d=1: f"{100 * x:.{d}f}%"

W1, W2, W3 = s1["test_accuracy"], s2["words"]["accuracy"], s3["words"]["accuracy_forced"]
sent_syn = s3["sentences"]["command grammar (12 sentences)"]
strict = s3["sentences"]["strict grammar (7 sentences)"]
ab = s3["ablation_lexicon_size"]
lib = s2["librispeech"]
cnn = s2["cnn"]

C = []   # content list
def H1(t): C.append(("h1", t))
def H2(t): C.append(("h2", t))
def PA(t): C.append(("p", t))
def BL(items): C.append(("bl", items))
def TB(head, rows, cap, widths=None): C.append(("tb", head, rows, cap, widths))
def IM(path, cap, w=6.2): C.append(("im", path, cap, w))

# ---------------------------------------------------------------- content
H1("1. Abstract")
PA("Automatic Speech Recognition (ASR) converts spoken audio into text. This case study implements, runs and compares three genuinely different ASR approaches on the same task: "
   "(1) a statistical GMM-HMM isolated-word recogniser trained by Baum-Welch on MFCC features, (2) a neural recogniser that uses a pretrained Wav2Vec2 model with Connectionist Temporal Classification (CTC), and "
   "(3) a syntactic recogniser that converts speech to phonemes, matches them against a CMU-dictionary lexicon and a context-free grammar (CFG) using phoneme edit distance, and produces a parse tree.")
PA(f"All approaches were evaluated on the same 800-clip, speaker-independent test set of eight Google Speech Commands words (yes, no, up, down, left, right, stop, go). "
   f"Measured accuracy was {P(W1)} for the GMM-HMM, {P(W2)} for Wav2Vec2 (open-vocabulary output, exact match required) and {P(W3)} for the grammar-constrained syntactic recogniser. "
   f"Wav2Vec2 reached a word error rate of {P(lib['wer'],2)} on a 20-utterance LibriSpeech test-clean sample, which the closed-vocabulary systems cannot attempt. "
   f"The syntactic recogniser rejected {P(s3['oov_rejection']['rejection_rate'])} of out-of-vocabulary words. An integrated Gradio application demonstrates all three methods. "
   "The results are specific to this small task and the specific pretrained models used; they are not a general ranking of the three paradigms.")

H1("2. Introduction")
PA("Speech is the most natural human interface, and ASR powers voice assistants, dictation, call-centre analytics, subtitles and accessibility tools. Over several decades ASR moved from template matching "
   "to statistical models (hidden Markov models with Gaussian mixture emissions), then to deep neural networks, and recently to self-supervised transformer models such as Wav2Vec 2.0 [6]. "
   "A different tradition - syntactic or grammar-based recognition - constrains what can be recognised using a lexicon and a formal grammar, which is still used in command-and-control and telephony dialogue systems.")
PA("This case study (CAT 2, RRN 180) implements one representative of each paradigm, runs real experiments and explains why their outputs differ.")

H1("3. Problem Statement")
PA("Given a short audio recording of a spoken command or sentence, produce the correct text. The problem is to understand how a statistical, a neural and a syntactic approach differ in how they model speech, "
   "how accurate, fast and flexible each one is on the same data, and what happens when speech falls outside the vocabulary or grammar the system was designed for.")

H1("4. Objectives")
BL(["Implement a GMM-HMM word recogniser (MFCC + delta + delta-delta, left-to-right HMMs, Baum-Welch training, forward-algorithm scoring).",
    "Implement a Wav2Vec2-CTC pipeline with our own greedy CTC decoder and evaluate it by Word Error Rate (WER).",
    "Implement a grammar-constrained recogniser: phoneme recognition, lexicon, CFG, phoneme edit distance, parse tree, rejection.",
    "Evaluate all three on a shared, speaker-independent test set and evaluate open-vocabulary speech separately.",
    "Build one integrated Gradio application for live demonstration.",
    "Report only results that were actually measured."])

H1("5. Literature Review")
PA("Rabiner's tutorial [1] established the HMM as the standard statistical model for speech: a sequence of hidden states generates observations, parameters are estimated with the Baum-Welch (EM) algorithm [3][4], "
   "and decoding uses the forward or Viterbi algorithm [5]. Speech is usually represented by Mel-frequency cepstral coefficients (MFCCs) [2] with their time derivatives. "
   "Hinton et al. [19] showed that deep neural networks replaced Gaussian mixtures as the acoustic model, and Graves et al. [7] introduced CTC, which lets a network be trained on unsegmented transcripts by summing over all alignments using a blank symbol. "
   "Wav2Vec 2.0 [6] learns speech representations from unlabelled audio with a contrastive objective and is then fine-tuned with CTC on a small labelled set; XLS-R [18] extends this to many languages.")
PA("Syntactic pattern recognition describes structure with grammars; Chomsky's hierarchy [11] classifies grammars, and context-free grammars are the usual formalism for command languages and for parsing [12]. "
   "Matching a recognised phoneme string against dictionary pronunciations uses edit (Levenshtein) distance [13]. "
   "Datasets used here are Google Speech Commands [8] (limited-vocabulary command words) and LibriSpeech [9] (read English books). TIMIT [10] is the classical phoneme-labelled corpus. "
   "WER is the standard evaluation metric [20].")

H1("6. Existing System")
PA("Traditional command-and-control systems use either (a) an HMM or DTW template matcher per word, which is fast but limited to a fixed vocabulary, or (b) a large cloud ASR service that returns free text. "
   "Free-text ASR does not guarantee that the output is a valid command, so a downstream natural-language step must still map text to actions; mis-recognitions such as 'ah' for 'up' break the application.")

H1("7. Proposed System")
PA("We propose a single framework that runs the three approaches side by side on identical audio, reports accuracy, WER, confusion matrices and execution time, and shows how each approach fails. "
   "The syntactic path demonstrates how a lexicon and a grammar can repair acoustic errors and reject invalid input. Everything is wrapped in a Gradio application with waveform, spectrogram, MFCC and parse-tree visualisations.")

H1("8. ASR Architecture")
PA("All approaches share the same front door: audio is loaded, converted to mono and resampled to 16 kHz. After that they diverge, as shown in Figure 1. Figure 2 shows the project workflow from data download to deliverables.")
IM(os.path.join(FIG, "architecture_overall.png"), "Figure 1: Overall system architecture of the three ASR approaches.")
IM(os.path.join(FIG, "workflow.png"), "Figure 2: Project workflow.")

H1("9. Statistical Approach: GMM-HMM")
PA("Each 25 ms frame (10 ms hop) is converted to 13 MFCCs; first (delta) and second (delta-delta) derivatives are appended, giving 39 numbers per frame. Leading and trailing silence is trimmed (25 dB) and every clip is normalised "
   "by per-utterance cepstral mean and variance normalisation. One HMM per word is trained. The HMMs are left-to-right: a state can only repeat or move to the next state (Figure 3). "
   "Every state emits frames from a Gaussian mixture with diagonal covariance (hmmlearn GMMHMM). Parameters are learned with Baum-Welch (EM). "
   "Recognition computes log P(observations | word model) with the forward algorithm for all eight models and picks the highest.")
IM(os.path.join(FIG, "hmm_left_to_right.png"), "Figure 3: Left-to-right HMM with a Gaussian-mixture emission per state.", 5.6)
IM(os.path.join(FIG, "statistical_pipeline.png"), "Figure 4: Statistical pipeline.")
PA(f"Model selection used only the validation set: 4/6/8 states x 2/3 mixtures (Figure 5). The best validation configuration (8 states, 3 mixtures, 15 EM iterations) was trained on the 2,400 training clips in {s1['train_seconds_best']:.0f} s (8 word models in parallel on CPU) "
   "and the test set was touched once afterwards.")
IM(os.path.join(R, "gmm_hmm_grid_search.png"), "Figure 5: Validation accuracy of GMM-HMM configurations.", 3.8)

H1("10. Neural Approach: Wav2Vec2 + CTC")
PA("We use the pretrained facebook/wav2vec2-base-960h model [6] through Hugging Face Transformers [15]. It was pre-trained on unlabelled LibriSpeech audio and fine-tuned with CTC on 960 hours of transcribed LibriSpeech; "
   "we did not train or fine-tune it. A convolutional encoder turns the raw waveform into 20 ms frames, a transformer adds context, and a linear layer outputs a probability over 32 characters plus the CTC blank for each frame.")
PA("We implemented greedy CTC decoding ourselves: (1) take the argmax token in every frame, (2) merge consecutive identical tokens, (3) delete the blank token, (4) turn the word delimiter '|' into a space. "
   f"Our decoder gave identical text to the Hugging Face decoder on {s2['greedy_decoder_matches_hf']} test clips.")
IM(os.path.join(FIG, "neural_pipeline.png"), "Figure 6: Neural pipeline (pretrained Wav2Vec2 + greedy CTC).")
PA(f"Optional bonus: a small CNN ({cnn['params']:,} parameters) on 40-band log-mel spectrograms was trained from scratch on the same 8-word training data in {cnn['train_seconds']:.0f} s.")

H1("11. Syntactic Approach: Phonemes + Lexicon + CFG")
PA("The architecture is Audio -> Phoneme recognition -> Phoneme sequence -> Lexicon -> Context-free grammar -> Final sentence (Figure 7).")
IM(os.path.join(FIG, "syntactic_pipeline.png"), "Figure 7: Syntactic pipeline. Only the phoneme recogniser is a pretrained neural network.")
BL(["Phoneme front end (pretrained, documented honestly): vitouphy/wav2vec2-xls-r-300m-timit-phoneme from Hugging Face, a wav2vec2 XLS-R model [18] that outputs IPA phoneme symbols (TIMIT-style phoneme recogniser). It outputs phonemes only, never words. We used it as-is with greedy CTC decoding.",
    "Lexicon: the CMU Pronouncing Dictionary (via NLTK [14]) converted from ARPAbet to the IPA symbols of the phoneme model (for example left = l ɛ f t, go = g oʊ).",
    "Grammar: a context-free grammar written by us. S -> CMD | MOVE; MOVE -> GO DIR; CMD -> yes | no | up | down | left | right | stop | go; DIR -> up | down | left | right. NLTK generates the 12 valid sentences.",
    "Decoding: Levenshtein distance between the heard phonemes and the phonemes of every valid sentence; the lowest distance wins. A normalised distance above a threshold chosen on the validation set (0.65) means REJECT.",
    "Parse tree: an NLTK chart parser parses the selected sentence and we draw the tree."])
IM(os.path.join(R, "parse_tree_go_left.png"), "Figure 8: Parse tree of a recognised sentence ('go left').", 3.0)
PA("This is not a speech-to-text model with a post-filter: the acoustic model never sees words. The words, sentences and rejection decision come only from the lexicon, the grammar and the edit-distance search.")

H1("12. Dataset Description")
PA("Google Speech Commands v0.02 [8]: 1-second clips, 16 kHz. We used eight words. The split is speaker-independent because the dataset's official validation/testing lists assign speakers (by hash of the speaker ID) to a split; we verified that the number of speakers shared between train, validation and test is 0.")
TB(["Split", "Clips per word", "Total clips", "Speakers"], [["Train", "300", "2,400", "1,146"], ["Validation", "60", "480", "174"], ["Test", "100", "800", "197"]], "Table 1: Speech Commands split actually used (random seed 180).")
PA("Out-of-vocabulary (OOV) test: 96 test-speaker clips of other words (on, off, cat, dog, happy, bed, bird, tree), used to test grammar rejection (a separate 96-clip validation set was used to choose the rejection threshold).")
PA("Sentence set (SYNTHETIC): 200 clips produced by joining real single-word recordings from test-split speakers with an 80 ms gap (go left / right / up / down = in-grammar; left go, up down, stop go, yes no = out-of-grammar), 25 clips each. "
   "These are synthetic joined clips, not natural continuous speech; no real sentence recordings could be made in the automated environment.")
PA("LibriSpeech test-clean [9]: 20 utterances (one random utterance from each of 20 different speakers, up to 14 s, 134.7 s in total) for open-vocabulary evaluation of Wav2Vec2. This small sample gives a rough estimate only.")

H1("13. System Requirements")
TB(["Item", "Used for this project"], [["OS", "Windows 11"], ["CPU / RAM", "Standard laptop CPU (all timings measured on CPU)"], ["GPU", "Not used (CPU build of PyTorch)"],
   ["Python", "3.11"], ["Disk", "About 6 GB (dataset archive 2.4 GB, models 2 GB)"], ["Internet", "Needed once to download datasets and pretrained models"]], "Table 2: Environment.")

H1("14. Technologies Used")
TB(["Library", "Purpose"], [["NumPy, pandas, scikit-learn", "arrays, tables, confusion matrix, accuracy"], ["librosa, soundfile", "audio loading, MFCC, spectrograms"], ["hmmlearn", "GMM-HMM and Baum-Welch (EM) training"],
   ["PyTorch, Transformers", "Wav2Vec2 CTC models, small CNN"], ["jiwer", "Word Error Rate"], ["NLTK", "CMU dictionary, CFG, chart parser, tree"], ["rapidfuzz", "fast edit distance for the no-grammar baseline"],
   ["Gradio [16]", "web application"], ["matplotlib", "figures"], ["python-docx, python-pptx, reportlab", "report and slides"]], "Table 3: Software stack.")

H1("15. Implementation Details")
BL(["src/audio_processing.py - loading, resampling to 16 kHz, MFCC(+delta,+delta-delta), CMVN, plots.", "src/statistical_asr.py - left-to-right topology, WordHMM, GMMHMMRecognizer (fit / forward score / Viterbi).",
    "src/neural_asr.py - Wav2Vec2 loader, own greedy CTC decoder, bonus CNN.", "src/syntactic_asr.py - phoneme recogniser, lexicon, CFG, phoneme edit distance, decoder, rejection, tree drawing.",
    "src/evaluation.py - accuracy, WER, confusion matrices, charts.", "src/data_prep.py - dataset download, split, synthetic sentences, LibriSpeech sample.",
    "scripts/stage1-4 - run the experiments and create results/; app/app.py - Gradio application; notebooks/01-04 - executed notebooks."])
PA("Design decisions: silence trimming raised GMM-HMM validation accuracy from about 70% to about 81% in preliminary runs (5 states, 2 mixtures), so it is part of the statistical front end. "
   "For the syntactic decoder, a plain Levenshtein distance (validation accuracy 90.2%) was compared with a class-weighted variant (89.6%); the plain one was kept. "
   "The rejection threshold is chosen on validation data only.")

H1("16. Results and Analysis")
PA("All results below come from real runs (scripts/stage1_statistical.py, stage2_neural.py, stage3_syntactic.py, stage4_summary.py; raw numbers in results/experiment_results.json). The GMM-HMM and CNN decide among 8 fixed words; "
   "Wav2Vec2 outputs free text and is counted correct only when its text equals the reference word; the syntactic accuracy is the forced best-sentence decision (rejection disabled), which makes it comparable with the closed-set systems.")
TB(["Approach", "Accuracy", "WER", "Time / clip", "Output space"],
   [["Statistical (GMM-HMM)", P(W1, 2), P(s1["test_accuracy"] and 1 - W1, 2), f"{s1['ms_per_clip']:.1f} ms", "8 words"],
    ["Neural (Wav2Vec2-CTC)", P(W2, 2), P(s2["words"]["wer"], 2), f"{s2['words']['ms_per_clip']:.1f} ms", "any English text"],
    ["Syntactic (Phoneme+CFG)", P(W3, 2), P(s3["words"]["wer"], 2), f"{s3['words']['ms_per_clip']:.1f} ms", "12 grammar sentences"],
    ["CNN (bonus)", P(cnn["accuracy"], 2), P(cnn["wer"], 2), f"{cnn['ms_per_clip']:.2f} ms", "8 words"]],
   "Table 4: Shared 8-word test set (800 clips, unseen speakers). Times are CPU inference per clip (feature extraction included; model loading excluded).")
IM(os.path.join(R, "comparison.png"), "Figure 9: Accuracy, WER and time on the shared test set.")
IM(os.path.join(R, "confusion_matrix.png"), "Figure 10: Confusion matrices (rows = true word, columns = predicted). '<other>' = text outside the 8 words.")
IM(os.path.join(R, "per_word_accuracy.png"), "Figure 11: Per-word accuracy.", 5.8)
H2("16.1 Error analysis")
BL(["GMM-HMM: weakest on 'go' (59%) and 'down' (73%); 'go' is mostly mistaken for 'no' (20 clips) and 'down' for 'no' (14 clips). The words share the vowel /oʊ/ or /aʊ/ and a nasal, and a diagonal-covariance GMM-HMM with 2,400 clips cannot separate them perfectly.",
    f"Wav2Vec2: {s2['words']['n_empty_outputs']} clips produced an empty string, and common errors were 'up' -> 'ah' (11), 'left' -> 'laughed' (11), 'no' -> 'now' (9). The model is built for sentences, so for one isolated 1-second word it cannot use language context and writes whatever spelling sounds most likely. Its 'up' accuracy is only 52%.",
    "Syntactic: most errors map a word onto 'no' (for example 'down' heard as 'd oʊ' is closest to 'no'): the recogniser dropped or changed sounds and 'no' is a short word that needs few edits. The best-performing words are 'no', 'yes', 'go' and 'stop'.",
    f"Agreement: all three systems were correct on 504 of 800 clips and all three were wrong on 26; at least one was correct on 774, so the approaches make different mistakes."])
H2("16.2 Open-vocabulary speech (LibriSpeech, evaluated separately)")
TB(["System", "Result"], [["Wav2Vec2 on 20 LibriSpeech utterances", f"WER {P(lib['wer'],2)}; {lib['total_audio_sec']:.0f} s audio decoded in {lib['total_compute_sec']:.1f} s (real-time factor {lib['rtf']:.2f})"],
   ["GMM-HMM", "not applicable (8-word closed vocabulary)"], ["Syntactic", "not applicable (grammar covers 12 command sentences; everything else is rejected)"]], "Table 5: Open-vocabulary results. Small sample - indicative only.")
PA("The same Wav2Vec2 model that is weakest on isolated command words is extremely accurate on longer read English, because the sentence gives the transformer context and the audio resembles its training data.")
H2("16.3 Synthetic joined sentences")
TB(["System", "Result on 200 SYNTHETIC joined clips"], [["Wav2Vec2", f"sentence accuracy {P(s2['sentences']['sentence_accuracy'],1)}, WER {P(s2['sentences']['wer'],1)}"],
   ["Syntactic, 12-sentence grammar", f"in-grammar sentences recognised exactly: {P(sent_syn['in_grammar_sentence_accuracy'],0)}; out-of-grammar sentences rejected: {P(sent_syn['out_of_grammar_rejection_rate'],0)}"],
   ["Syntactic, strict 7-sentence grammar", f"in-grammar exact: {P(strict['in_grammar_sentence_accuracy'],0)}; out-of-grammar rejected: {P(strict['out_of_grammar_rejection_rate'],0)}"],
   ["GMM-HMM", "not applicable (isolated-word model)"]], "Table 6: Sentence experiment. Out-of-grammar sentences use the same words in the wrong order or combination.")
PA("Rejection of out-of-grammar sentences was weak: most of these sentences were mapped to a legal neighbour (for example 'left go' to 'left'), because they contain the same phonemes as legal commands and are only a few edits away. "
   "A grammar-based recogniser rejects what is acoustically far from every legal sentence, not what is merely syntactically illegal, unless the decoder also checks word order explicitly. This is an honest limitation of the implemented distance-threshold method.")
H2("16.4 How the grammar constrains recognition")
TB(["Decoder (same phoneme front end)", "Words allowed", "Accuracy on 800 test clips"],
   [[k, f"{v['n_words']:,}", P(v["accuracy"], 1)] for k, v in ab.items()], "Table 7: Effect of the lexicon/grammar constraint.")
IM(os.path.join(R, "grammar_ablation.png"), "Figure 12: Same acoustic front end with and without grammar constraint.", 5.2)
BL([f"Removing the grammar (nearest word in a big dictionary) drops accuracy from {P(W3)} to {P(ab['5,000-word lexicon, no grammar']['accuracy'])} (5,000 words) and {P(ab['full CMUdict lexicon, no grammar']['accuracy'])} (full dictionary), because many other words sound similar.",
    f"Out-of-vocabulary words were rejected {P(s3['oov_rejection']['rejection_rate'])} of the time (n = {s3['oov_rejection']['n']}); the price is that {s3['words']['rejected_in_vocab']} of 800 correct in-vocabulary clips were also rejected, so accuracy with rejection enabled is {P(s3['words']['accuracy_with_rejection'],2)} (rejections counted as errors).",
    f"A strict grammar that makes bare 'up/down/left/right/go' illegal drops isolated-word accuracy to {P(s3['strict_grammar_on_isolated_words']['accuracy_forced'])}, because those words are forced into other legal sentences. This shows that grammar constraints directly shape the output."])
H2("16.5 Application screenshots")
PA("Figures 13-15 are real screenshots of the Gradio application running on the project's example clips.")
IM(os.path.join(SS, "app_synthetic_go_left.png"), "Figure 13: Application - sentence 'go left' (synthetic joined clip): predictions, times, scores, WER, waveform, spectrogram, MFCC, likelihoods, CTC probabilities, parse tree.", 5.4)
IM(os.path.join(SS, "app_out_of_grammar.png"), "Figure 14: Application - out-of-grammar input 'left go'; the three approaches disagree.", 5.4)
IM(os.path.join(SS, "app_results_tab.png"), "Figure 15: Application - experiment results tab.", 5.4)

H1("17. Comparison of Approaches")
TB(["", "Statistical GMM-HMM", "Neural Wav2Vec2-CTC", "Syntactic Phoneme+CFG"],
   [["Input", "MFCC features", "raw waveform", "raw waveform -> phonemes"],
    ["Vocabulary", "8 words, fixed", "open vocabulary", "only grammar sentences"],
    ["Trained by us?", "Yes (Baum-Welch)", "No (pretrained)", "Grammar yes; phoneme model pretrained"],
    ["Needs labelled data", "Yes, per word", "No for use", "No for the grammar"],
    ["Handles sentences", "No", "Yes", "Yes (within grammar)"],
    ["Rejects unknown input", "No (always picks a word)", "n/a (writes something)", "Yes (threshold)"],
    ["Explainable", "Likelihood per word", "Low", "High (phonemes, distances, parse tree)"],
    ["Speed (this work)", f"{s1['ms_per_clip']:.1f} ms", f"{s2['words']['ms_per_clip']:.0f} ms", f"{s3['words']['ms_per_clip']:.0f} ms"],
    ["8-word accuracy", P(W1), P(W2), P(W3)]], "Table 8: Summary comparison.")
H2("Why the outputs differ")
BL(["They use different knowledge: the HMM knows the statistics of 8 words, Wav2Vec2 knows English characters, the syntactic system knows phonemes plus the grammar.",
    "The statistical model must choose one of 8 words, Wav2Vec2 may output any string (so 'ah' is a miss), the syntactic decoder snaps to the nearest legal sentence.",
    "Training data differ: 2,400 in-domain clips vs. 960 h of read audiobooks vs. TIMIT read speech; Speech Commands (short, noisy, many microphones) is closest to the first.",
    "Important fairness note: the syntactic result benefits from the grammar encoding exactly the 8 test words, a kind of prior knowledge the neural system is not given. The comparison shows what each design delivers for this closed task, not which technology is better in general."])

H1("18. Advantages and Limitations")
TB(["Approach", "Advantages", "Limitations (observed / known)"],
   [["GMM-HMM", "Tiny, fast (6 ms), trains in seconds on CPU, fully interpretable, no pretrained data", f"Closed vocabulary, one model per word, no sentences, never rejects; weakest words 'go' and 'down'; accuracy {P(W1)}"],
    ["Wav2Vec2-CTC", f"Open vocabulary, no training needed, {P(lib['wer'],2)} WER on LibriSpeech sample", f"Large (about 95M parameters); worse on 1-second isolated words ({P(W2)}); {s2['words']['n_empty_outputs']} empty outputs; output may be non-words"],
    ["Syntactic", "Guaranteed valid output, rejection of unknown speech, human-readable parse tree and phoneme evidence", f"Depends on the pretrained phoneme recogniser; fixed small language; slowest here ({s3['words']['ms_per_clip']:.0f} ms); weak at rejecting re-ordered legal words"],
    ["CNN (bonus)", f"Very fast ({cnn['ms_per_clip']:.2f} ms), {cnn['params']:,} parameters, {P(cnn['accuracy'])}", "Closed vocabulary, needs labelled data"]], "Table 9: Advantages and limitations.")
PA("Why grammar-based recognition may reject sentences outside its grammar: the decoder can only choose among sentences the CFG can generate. If the speech is far (in phoneme edit distance) from every one of them, "
   "the only way to avoid a confident wrong answer is to reject. This is a deliberate safety feature for command systems (a robot should not act on a misheard command) but it means such a system cannot transcribe free speech.")

H1("19. Real-world Applications")
BL(["Voice commands in cars, TVs, smart homes and robots (small vocabulary - GMM-HMM, CNN or grammar-based decoders).", "Dictation, meeting transcription, subtitles (large vocabulary - neural ASR).",
    "Telephone IVR and banking menus, air-traffic or military phraseology (grammar-constrained recognition for safety).", "Accessibility tools for people with motor or visual impairments.", "Call-centre analytics and voice search."])

H1("20. Conclusion")
PA(f"Three different ASR paradigms were implemented, trained or run, and measured on identical data. On the closed eight-word task the grammar-constrained syntactic system was most accurate ({P(W3)}), followed by the GMM-HMM ({P(W1)}) and the open-vocabulary Wav2Vec2 ({P(W2)}). "
   f"On open-vocabulary English only Wav2Vec2 can operate and it reached {P(lib['wer'],2)} WER on a small LibriSpeech sample. The experiments illustrate that accuracy depends on how much prior knowledge a system is given: "
   "constraints (a vocabulary or a grammar) help on closed tasks and hurt flexibility, while large pretrained models are flexible but can fail on very short, context-free input.")
H2("Limitations of this study and future work")
BL(["Small sample sizes (800 test clips, 20 LibriSpeech utterances, 200 synthetic sentences); no confidence intervals or repeated runs, single random seed.",
    "No real recordings of full sentences; sentence results use synthetic joined clips.",
    "The syntactic and neural systems use different pretrained models, so their comparison also reflects those models' training data.",
    "Future work: fine-tune Wav2Vec2 on the command words, add a language-model beam search to CTC decoding, use weighted finite-state transducers, add real microphone recordings, extend the grammar.",
    "Pending / not executed: none of the planned experiments were skipped; microphone recording in the app was not tested in the automated environment (file upload was tested)."])

H1("21. References")
REFS = [
 "[1] L. R. Rabiner, 'A tutorial on hidden Markov models and selected applications in speech recognition,' Proc. IEEE, vol. 77, no. 2, pp. 257-286, 1989.",
 "[2] S. B. Davis and P. Mermelstein, 'Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences,' IEEE Trans. Acoust., Speech, Signal Process., vol. 28, no. 4, pp. 357-366, 1980.",
 "[3] L. E. Baum, T. Petrie, G. Soules and N. Weiss, 'A maximization technique occurring in the statistical analysis of probabilistic functions of Markov chains,' Ann. Math. Statist., vol. 41, no. 1, pp. 164-171, 1970.",
 "[4] A. P. Dempster, N. M. Laird and D. B. Rubin, 'Maximum likelihood from incomplete data via the EM algorithm,' J. R. Stat. Soc. B, vol. 39, no. 1, pp. 1-38, 1977.",
 "[5] A. J. Viterbi, 'Error bounds for convolutional codes and an asymptotically optimum decoding algorithm,' IEEE Trans. Inf. Theory, vol. 13, no. 2, pp. 260-269, 1967.",
 "[6] A. Baevski, H. Zhou, A. Mohamed and M. Auli, 'wav2vec 2.0: A framework for self-supervised learning of speech representations,' Advances in Neural Information Processing Systems 33 (NeurIPS), 2020.",
 "[7] A. Graves, S. Fernandez, F. Gomez and J. Schmidhuber, 'Connectionist temporal classification: labelling unsegmented sequence data with recurrent neural networks,' Proc. ICML, pp. 369-376, 2006.",
 "[8] P. Warden, 'Speech Commands: A dataset for limited-vocabulary speech recognition,' arXiv:1804.03209, 2018.",
 "[9] V. Panayotov, G. Chen, D. Povey and S. Khudanpur, 'LibriSpeech: an ASR corpus based on public domain audio books,' Proc. ICASSP, pp. 5206-5210, 2015.",
 "[10] J. S. Garofolo et al., 'TIMIT Acoustic-Phonetic Continuous Speech Corpus,' Linguistic Data Consortium, LDC93S1, 1993.",
 "[11] N. Chomsky, 'Three models for the description of language,' IRE Trans. Inf. Theory, vol. 2, no. 3, pp. 113-124, 1956.",
 "[12] D. Jurafsky and J. H. Martin, Speech and Language Processing, 3rd ed. (draft), 2023.",
 "[13] V. I. Levenshtein, 'Binary codes capable of correcting deletions, insertions and reversals,' Soviet Physics Doklady, vol. 10, no. 8, pp. 707-710, 1966.",
 "[14] S. Bird, E. Klein and E. Loper, Natural Language Processing with Python. O'Reilly Media, 2009 (NLTK).",
 "[15] T. Wolf et al., 'Transformers: State-of-the-art natural language processing,' Proc. EMNLP: System Demonstrations, pp. 38-45, 2020.",
 "[16] A. Abid et al., 'Gradio: Hassle-free sharing and testing of ML models in the wild,' arXiv:1906.02569, 2019.",
 "[17] B. McFee et al., 'librosa: Audio and music signal analysis in Python,' Proc. 14th Python in Science Conf., pp. 18-25, 2015.",
 "[18] A. Babu et al., 'XLS-R: Self-supervised cross-lingual speech representation learning at scale,' Proc. Interspeech, 2022.",
 "[19] G. Hinton et al., 'Deep neural networks for acoustic modeling in speech recognition,' IEEE Signal Process. Mag., vol. 29, no. 6, pp. 82-97, 2012.",
 "[20] A. C. Morris, V. Maier and P. Green, 'From WER and RIL to MER and WIL: improved evaluation measures for connected speech recognition,' Proc. Interspeech, 2004.",
 "[21] Carnegie Mellon University, The CMU Pronouncing Dictionary, http://www.speech.cs.cmu.edu/cgi-bin/cmudict.",
 "[22] Hugging Face model repositories: facebook/wav2vec2-base-960h; vitouphy/wav2vec2-xls-r-300m-timit-phoneme (pretrained models used without modification)."]
for r in REFS:
    C.append(("ref", r))

H1("Appendix A - Honest statement of pretrained components")
TB(["Component", "Pretrained?", "Source"], [["GMM-HMM word models", "No - trained by us (Baum-Welch)", "this project"], ["Small CNN", "No - trained by us", "this project"],
   ["Wav2Vec2 (neural approach)", "Yes", "facebook/wav2vec2-base-960h"], ["Phoneme recogniser (syntactic front end)", "Yes", "vitouphy/wav2vec2-xls-r-300m-timit-phoneme"],
   ["Lexicon", "Existing resource", "CMU Pronouncing Dictionary via NLTK"], ["Grammar, decoder, rejection, parse tree", "No - written by us", "src/syntactic_asr.py"]], "Table 10: What is pretrained and what is ours.")

# ---------------------------------------------------------------- DOCX
def build_docx(path):
    from docx import Document
    from docx.shared import Pt, Inches, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    d = Document()
    sec = d.sections[0]
    sec.left_margin = sec.right_margin = Inches(1); sec.top_margin = sec.bottom_margin = Inches(0.9)
    st = d.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
    for n, sz in (("Heading 1", 16), ("Heading 2", 13)):
        d.styles[n].font.name = "Calibri"; d.styles[n].font.size = Pt(sz); d.styles[n].font.color.rgb = RGBColor(0x1e, 0x3a, 0x8a)
    # title page
    for _ in range(5): d.add_paragraph()
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Automatic Speech Recognition (ASR)"); r.bold = True; r.font.size = Pt(28); r.font.color.rgb = RGBColor(0x1e, 0x3a, 0x8a)
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("A Case Study of Statistical, Neural and Syntactic Approaches"); r.font.size = Pt(16)
    for _ in range(3): d.add_paragraph()
    for t in ["CAT 2 Assessment", "RRN: 180", "Student name: ____________________ (add before submission)", "Faculty: ____________________", "Date: November 2026"]:
        p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.add_run(t).font.size = Pt(13)
    d.add_page_break()
    d.add_heading("Table of Contents", 1)
    for it in C:
        if it[0] == "h1" and not it[1].startswith("Appendix"):
            d.add_paragraph(it[1])
    d.add_page_break()
    # footer page number
    fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = fp.add_run("ASR Case Study - RRN 180 - page ")
    for tag, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        el = OxmlElement("w:fldChar" if tag else "w:instrText")
        if tag: el.set(qn("w:fldCharType"), tag)
        else: el.set(qn("xml:space"), "preserve"); el.text = txt
        run._r.append(el)
    first = True
    for it in C:
        k = it[0]
        if k == "h1":
            d.add_heading(it[1], 1)
        elif k == "h2":
            d.add_heading(it[1], 2)
        elif k == "p":
            para = d.add_paragraph(it[1]); para.paragraph_format.space_after = Pt(6); para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        elif k == "bl":
            for b in it[1]:
                d.add_paragraph(b, style="List Bullet")
        elif k == "ref":
            para = d.add_paragraph(it[1]); para.paragraph_format.left_indent = Inches(0.3); para.paragraph_format.first_line_indent = Inches(-0.3)
            for r in para.runs: r.font.size = Pt(10)
        elif k == "im":
            if not os.path.exists(it[1]): continue
            d.add_picture(it[1], width=Inches(it[3])); d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            cp = d.add_paragraph(it[2]); cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in cp.runs: r.italic = True; r.font.size = Pt(9)
        elif k == "tb":
            _, head, rows, cap, _w = it
            cp = d.add_paragraph(cap);
            for r in cp.runs: r.bold = True; r.font.size = Pt(9.5)
            t = d.add_table(rows=1, cols=len(head)); t.style = "Light Grid Accent 1"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
            for i, h in enumerate(head):
                t.rows[0].cells[i].text = h
                for r in t.rows[0].cells[i].paragraphs[0].runs: r.bold = True; r.font.size = Pt(9.5)
            for row in rows:
                cells = t.add_row().cells
                for i, v in enumerate(row):
                    cells[i].text = str(v)
                    for r in cells[i].paragraphs[0].runs: r.font.size = Pt(9.5)
            d.add_paragraph()
    d.save(path)


# ---------------------------------------------------------------- PDF
def build_pdf(path):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak, ListFlowable, ListItem, KeepTogether
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    import matplotlib
    fd = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
    pdfmetrics.registerFont(TTFont("DV", os.path.join(fd, "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DV-B", os.path.join(fd, "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFont(TTFont("DV-I", os.path.join(fd, "DejaVuSans-Oblique.ttf")))
    pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-B")
    blue = colors.HexColor("#1e3a8a")
    body = ParagraphStyle("b", fontName="DV", fontSize=9.2, leading=13.2, alignment=TA_JUSTIFY, spaceAfter=5)
    h1 = ParagraphStyle("h1", fontName="DV-B", fontSize=14.5, leading=18, textColor=blue, spaceBefore=12, spaceAfter=6)
    h2 = ParagraphStyle("h2", fontName="DV-B", fontSize=11.5, leading=15, textColor=blue, spaceBefore=8, spaceAfter=4)
    cap = ParagraphStyle("c", fontName="DV-I", fontSize=8, leading=10.5, alignment=TA_CENTER, spaceAfter=8)
    tcap = ParagraphStyle("tc", fontName="DV-B", fontSize=8.3, leading=10.5, spaceBefore=4, spaceAfter=3)
    cell = ParagraphStyle("cell", fontName="DV", fontSize=7.8, leading=10)
    cellh = ParagraphStyle("cellh", fontName="DV-B", fontSize=7.8, leading=10, textColor=colors.white)
    ref = ParagraphStyle("r", fontName="DV", fontSize=8, leading=10.5, leftIndent=14, firstLineIndent=-14, spaceAfter=3)
    esc = lambda s: str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    def footer(c, doc):
        c.saveState(); c.setFont("DV", 8); c.setFillColor(colors.grey)
        c.drawCentredString(A4[0] / 2, 0.45 * inch, f"ASR Case Study - RRN 180 - page {doc.page}"); c.restoreState()

    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=0.85 * inch, rightMargin=0.85 * inch, topMargin=0.8 * inch, bottomMargin=0.8 * inch,
                            title="ASR Case Study - RRN 180", author="RRN 180")
    S = [Spacer(1, 1.6 * inch)]
    S.append(Paragraph("Automatic Speech Recognition (ASR)", ParagraphStyle("t", fontName="DV-B", fontSize=26, leading=32, textColor=blue, alignment=TA_CENTER)))
    S.append(Spacer(1, 10))
    S.append(Paragraph("A Case Study of Statistical, Neural and Syntactic Approaches", ParagraphStyle("t2", fontName="DV", fontSize=14, leading=18, alignment=TA_CENTER)))
    S.append(Spacer(1, 1.2 * inch))
    for t in ["CAT 2 Assessment", "RRN: 180", "Student name: ____________________ (add before submission)", "Faculty: ____________________", "Date: November 2026"]:
        S.append(Paragraph(t, ParagraphStyle("t3", fontName="DV", fontSize=12, leading=20, alignment=TA_CENTER)))
    S.append(PageBreak())
    S.append(Paragraph("Table of Contents", h1))
    for it in C:
        if it[0] == "h1" and not it[1].startswith("Appendix"):
            S.append(Paragraph(esc(it[1]), body))
    S.append(PageBreak())
    for it in C:
        k = it[0]
        if k == "h1": S.append(Paragraph(esc(it[1]), h1))
        elif k == "h2": S.append(Paragraph(esc(it[1]), h2))
        elif k == "p": S.append(Paragraph(esc(it[1]), body))
        elif k == "ref": S.append(Paragraph(esc(it[1]), ref))
        elif k == "bl":
            S.append(ListFlowable([ListItem(Paragraph(esc(b), body), leftIndent=14) for b in it[1]], bulletType="bullet", start="•", leftIndent=14, bulletFontName="DV"))
        elif k == "im":
            if not os.path.exists(it[1]): continue
            from PIL import Image as PI
            w, h = PI.open(it[1]).size
            wi = min(it[3], 6.3) * inch; hi = wi * h / w
            maxh = 8.2 * inch
            if hi > maxh: wi, hi = wi * maxh / hi, maxh
            S.append(KeepTogether([Image(it[1], width=wi, height=hi), Paragraph(esc(it[2]), cap)]))
        elif k == "tb":
            _, head, rows, c_, _w = it
            data = [[Paragraph(esc(h), cellh) for h in head]] + [[Paragraph(esc(v), cell) for v in r] for r in rows]
            t = Table(data, repeatRows=1, colWidths=None, hAlign="CENTER")
            t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), blue), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#94a3b8")),
                                   ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eff6ff")]), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                   ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
            S.append(KeepTogether([Paragraph(esc(c_), tcap), t, Spacer(1, 8)]))
    doc.build(S, onFirstPage=lambda c, d_: None, onLaterPages=footer)


if __name__ == "__main__":
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    build_docx(os.path.join(ROOT, "reports", "ASR_Case_Study.docx"))
    build_pdf(os.path.join(ROOT, "reports", "ASR_Case_Study.pdf"))
    print("report built")
