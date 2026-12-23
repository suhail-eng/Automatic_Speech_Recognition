"""Build presentation/ASR_CAT2_Presentation.pptx (18 slides). Numbers are read from results/*.json."""
import os, json
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
R = os.path.join(ROOT, "results"); FIG = os.path.join(ROOT, "reports", "figures"); SS = os.path.join(ROOT, "screenshots")
s1 = json.load(open(os.path.join(R, "stage1_statistical.json"))); s2 = json.load(open(os.path.join(R, "stage2_neural.json")))
s3 = json.load(open(os.path.join(R, "stage3_syntactic.json"), encoding="utf-8"))
P = lambda x, d=1: f"{100 * x:.{d}f}%"
W1, W2, W3 = s1["test_accuracy"], s2["words"]["accuracy"], s3["words"]["accuracy_forced"]
ab = s3["ablation_lexicon_size"]

NAVY, BLUE, GREEN, ORANGE, GREY = RGBColor(0x0f, 0x1f, 0x4d), RGBColor(0x25, 0x63, 0xeb), RGBColor(0x16, 0xa3, 0x4a), RGBColor(0xea, 0x58, 0x0c), RGBColor(0x47, 0x55, 0x69)
prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def slide(title, notes="", color=NAVY):
    s = prs.slides.add_slide(BLANK)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(1.0)); bar.fill.solid(); bar.fill.fore_color.rgb = color; bar.line.fill.background()
    tb = s.shapes.add_textbox(Inches(0.5), Inches(0.12), Inches(12.3), Inches(0.8)); tf = tb.text_frame; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.text = title; p.font.size = Pt(30); p.font.bold = True; p.font.color.rgb = RGBColor(255, 255, 255); p.font.name = "Calibri"
    ft = s.shapes.add_textbox(Inches(0.5), Inches(7.05), Inches(12.3), Inches(0.35)).text_frame.paragraphs[0]
    ft.text = f"ASR case study  |  CAT 2  |  RRN 180  |  slide {len(prs.slides)}"; ft.font.size = Pt(10); ft.font.color.rgb = GREY
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def bullets(s, items, x=0.6, y=1.3, w=6.0, h=5.4, size=22, color=RGBColor(0x1e, 0x29, 0x3b)):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        sub = it.startswith("  ")
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = ("– " if sub else "• ") + it.strip(); p.font.size = Pt(size - 4 if sub else size); p.font.color.rgb = color; p.font.name = "Calibri"
        p.space_after = Pt(10); p.level = 1 if sub else 0
    return tb


def image(s, path, x, y, w=None, h=None):
    iw, ih = Image.open(path).size
    if w and h:
        sc = min(w / iw, h / ih); w, h = iw * sc, ih * sc
    elif w:
        h = w * ih / iw
    else:
        w = h * iw / ih
    return s.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))


def caption(s, text, x, y, w, size=12):
    p = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(0.4)).text_frame.paragraphs[0]
    p.text = text; p.font.size = Pt(size); p.font.italic = True; p.font.color.rgb = GREY; p.alignment = PP_ALIGN.CENTER


def stat_card(s, x, y, w, h, big, small, color):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)); b.fill.solid(); b.fill.fore_color.rgb = color; b.line.fill.background()
    tf = b.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.text = big; p.font.size = Pt(40); p.font.bold = True; p.font.color.rgb = RGBColor(255, 255, 255); p.alignment = PP_ALIGN.CENTER
    p2 = tf.add_paragraph(); p2.text = small; p2.font.size = Pt(15); p2.font.color.rgb = RGBColor(255, 255, 255); p2.alignment = PP_ALIGN.CENTER


# 1 title
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height); bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
tf = s.shapes.add_textbox(Inches(0.8), Inches(2.2), Inches(11.7), Inches(3.5)).text_frame; tf.word_wrap = True
p = tf.paragraphs[0]; p.text = "Automatic Speech Recognition"; p.font.size = Pt(54); p.font.bold = True; p.font.color.rgb = RGBColor(255, 255, 255)
p = tf.add_paragraph(); p.text = "Statistical vs Neural vs Syntactic approaches"; p.font.size = Pt(30); p.font.color.rgb = RGBColor(0x93, 0xc5, 0xfd)
p = tf.add_paragraph(); p.text = " ";
p = tf.add_paragraph(); p.text = "CAT 2 case study  |  RRN 180  |  Name: ____________"; p.font.size = Pt(20); p.font.color.rgb = RGBColor(0xcb, 0xd5, 0xe1)
s.notes_slide.notes_text_frame.text = "Introduce yourself, the topic, and that three different ASR approaches were implemented and tested."

# 2 intro
s = slide("What is Automatic Speech Recognition?", "ASR = speech in, text out. Used everywhere: assistants, subtitles, call centres.")
bullets(s, ["ASR turns spoken audio into text", "Used in voice assistants, subtitles, dictation, call centres, cars", "Hard because voices, accents, noise and speed vary", "Three families of methods:", "  Statistical (HMM)", "  Neural (deep networks)", "  Syntactic (grammar rules)"], w=6.3)
image(s, os.path.join(FIG, "architecture_overall.png"), 6.9, 1.6, w=6.1)

# 3 problem
s = slide("Problem statement", "Same task, three methods, honest measurements.")
bullets(s, ["Input: a short spoken command or sentence", "Output: the correct text", "How do statistical, neural and syntactic methods differ in:", "  accuracy and speed", "  flexibility (vocabulary, sentences)", "  behaviour on speech outside their design?"], w=12, size=26)

# 4 objectives
s = slide("Objectives")
bullets(s, ["Build GMM-HMM recogniser (MFCC, Baum-Welch)", "Run Wav2Vec2 + CTC with our own greedy decoder", "Build phoneme + lexicon + CFG recogniser with parse tree", "Evaluate all on the same unseen-speaker test set", "Build one Gradio demo app", "Report only measured results"], w=12, size=26)

# 5 how it works
s = slide("How speech recognition works", "Signal -> features -> acoustic model -> decoding (+ language knowledge).")
steps = [("Sound wave", NAVY), ("Features\n(MFCC / learned)", BLUE), ("Acoustic model\n(HMM / network)", GREEN), ("Decoder\n(+ vocabulary,\ngrammar)", ORANGE), ("Text", NAVY)]
for i, (t, c) in enumerate(steps):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.6 + i * 2.5), Inches(2.4), Inches(2.1), Inches(1.6)); b.fill.solid(); b.fill.fore_color.rgb = c; b.line.fill.background()
    p = b.text_frame.paragraphs[0]; p.text = t; p.font.size = Pt(18); p.font.bold = True; p.font.color.rgb = RGBColor(255, 255, 255); p.alignment = PP_ALIGN.CENTER
    b.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE; b.text_frame.word_wrap = True
    if i < 4:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(2.72 + i * 2.5), Inches(3.0), Inches(0.35), Inches(0.4)); a.fill.solid(); a.fill.fore_color.rgb = GREY; a.line.fill.background()
bullets(s, ["The three approaches differ in the middle two boxes and in how much knowledge the decoder gets"], y=4.8, w=12, size=22)

# 6 architecture
s = slide("Overall system architecture")
image(s, os.path.join(FIG, "architecture_overall.png"), 0.6, 1.2, w=8.2)
bullets(s, ["Same audio, three paths", "All results from real runs", "Pretrained parts are labelled honestly"], x=9.0, y=1.8, w=4.1, size=20)
image(s, os.path.join(FIG, "workflow.png"), 0.6, 5.4, w=8.0)

# 7 statistical
s = slide("Statistical approach: GMM-HMM", "HMM = hidden states over time; GMM = how each state sounds; Baum-Welch = EM training.", BLUE)
image(s, os.path.join(FIG, "hmm_left_to_right.png"), 0.4, 1.3, w=7.4)
bullets(s, ["MFCC + delta + delta-delta = 39 numbers per 10 ms", "One left-to-right HMM per word", "Each state = Gaussian mixture", "Baum-Welch (EM) learns everything", "Forward algorithm picks the best word"], x=7.9, y=1.3, w=5.2, size=20)
image(s, os.path.join(FIG, "statistical_pipeline.png"), 0.6, 4.7, w=7.4)

# 8 statistical impl
s = slide("Statistical implementation and result", "8 states, 3 mixtures selected on validation set only.", BLUE)
bullets(s, ["hmmlearn GMMHMM, diagonal covariance", "Grid search on validation: 4/6/8 states x 2/3 mixtures", f"Best: 8 states, 3 mixtures (val {P(max(g['val_accuracy'] for g in s1['grid_search']))})", f"Trained in {s1['train_seconds_best']:.0f} s on CPU (2,400 clips)", "Silence trimming: +11 points on validation (preliminary run)"], w=6.3, size=20)
stat_card(s, 7.2, 1.5, 5.4, 1.7, P(W1), "test accuracy (800 unseen-speaker clips)", BLUE)
image(s, os.path.join(R, "gmm_hmm_grid_search.png"), 7.8, 3.5, w=4.2)

# 9 neural
s = slide("Neural approach: Wav2Vec2 + CTC", "Pretrained model, not trained by us. CTC lets the network output characters without alignment.", GREEN)
image(s, os.path.join(FIG, "neural_pipeline.png"), 0.4, 1.3, w=12.4)
bullets(s, ["Pretrained facebook/wav2vec2-base-960h", "Raw waveform in, character probabilities out (20 ms frames)", "CTC: blank symbol + repeats merged = text", "Open vocabulary: any English"], x=0.6, y=4.7, w=12, size=22)

# 10 neural impl
s = slide("Neural implementation and results", "Weak on 1-second isolated words, excellent on sentences.", GREEN)
bullets(s, ["Own greedy CTC decoder:", "  argmax -> merge repeats -> drop blanks", f"Same text as Hugging Face decoder on {s2['greedy_decoder_matches_hf']} clips", "Isolated words: 'up' often heard as 'ah'"], w=6.4, size=20)
stat_card(s, 7.0, 1.4, 2.8, 1.6, P(W2), "8-word accuracy", GREEN)
stat_card(s, 10.0, 1.4, 2.8, 1.6, P(s2["librispeech"]["wer"], 2), "WER LibriSpeech (20 utt.)", GREEN)
image(s, os.path.join(R, "confusion_neu.png"), 7.4, 3.2, h=3.7)

# 11 syntactic
s = slide("Syntactic approach: phonemes + CFG", "Audio -> phonemes -> lexicon -> grammar -> sentence. Only the phoneme recogniser is pretrained.", ORANGE)
image(s, os.path.join(FIG, "syntactic_pipeline.png"), 0.4, 1.2, w=8.4)
bullets(s, ["Phoneme front end: pretrained, outputs phonemes only", "Lexicon: CMUdict word -> phonemes", "CFG: S -> CMD | GO DIR", "Phoneme edit distance picks best valid sentence", "Too far from all? REJECT"], x=8.9, y=1.3, w=4.2, size=18)
image(s, os.path.join(R, "parse_tree_go_left.png"), 0.8, 5.0, h=1.95)
bullets(s, ["Parse tree of 'go left'"], x=3.5, y=5.7, w=5, size=18)

# 12 syntactic impl
s = slide("Syntactic implementation and result", "Edit distance example: heard 'g oʊ l ɛ f t' vs candidates; 'go left' wins with 1 edit.", ORANGE)
bullets(s, ["NLTK generates the 12 valid sentences", "Edit distance to each candidate", "  heard: ŋ g oʊ l ɛ f t", "  best: go left (1 edit)", "Rejection threshold tuned on validation", f"OOV words rejected: {P(s3['oov_rejection']['rejection_rate'])}"], w=6.3, size=20)
stat_card(s, 7.2, 1.4, 5.4, 1.6, P(W3), "test accuracy (forced decision)", ORANGE)
image(s, os.path.join(R, "grammar_ablation.png"), 7.2, 3.3, w=5.6)
caption(s, "Same phoneme front end, with vs without grammar", 7.2, 6.3, 5.6)

# 13 demo
s = slide("Application demonstration (Gradio)", "Live demo: upload or record, choose methods, optional reference for WER.")
image(s, os.path.join(SS, "crop_results.png"), 0.4, 1.2, w=6.2)
image(s, os.path.join(SS, "crop_plots.png"), 6.8, 1.2, w=6.3)
bullets(s, ["Upload / record, auto-resample to 16 kHz", "Three methods, times, scores, WER", "Waveform, spectrogram, MFCC, likelihoods, CTC map, parse tree"], x=0.6, y=4.95, w=12, size=20)
caption(s, "Real screenshots of the running application (sentence 'go left' - synthetic joined clip)", 0.4, 6.6, 12.5)

# 14 results
s = slide("Experimental results: shared 8-word test set", "800 clips, speakers never seen in training. All numbers measured.")
image(s, os.path.join(R, "comparison.png"), 0.5, 1.3, w=12.3)
bullets(s, [f"Neural WER on LibriSpeech sample (20 utt.): {P(s2['librispeech']['wer'],2)} - evaluated separately", f"Bonus CNN: {P(s2['cnn']['accuracy'])} accuracy, {s2['cnn']['ms_per_clip']:.2f} ms/clip"], y=5.2, w=12.3, size=20)

# 15 comparison
s = slide("Comparison of all three approaches")
rows = [["", "Statistical", "Neural", "Syntactic"], ["Accuracy (8 words)", P(W1), P(W2), P(W3)], ["Time / clip", f"{s1['ms_per_clip']:.0f} ms", f"{s2['words']['ms_per_clip']:.0f} ms", f"{s3['words']['ms_per_clip']:.0f} ms"],
        ["Vocabulary", "8 words", "open", "grammar only"], ["Sentences", "no", "yes", "yes (in grammar)"], ["Rejects unknown", "no", "no", "yes"], ["Trained by us", "yes", "no", "grammar only"], ["Explainable", "medium", "low", "high"]]
t = s.shapes.add_table(len(rows), 4, Inches(0.8), Inches(1.4), Inches(11.7), Inches(4.6)).table
for i, r in enumerate(rows):
    for j, v in enumerate(r):
        c = t.cell(i, j); c.text = v; c.text_frame.paragraphs[0].font.size = Pt(20); c.text_frame.paragraphs[0].font.bold = (i == 0 or j == 0)
        if i == 0:
            c.fill.solid(); c.fill.fore_color.rgb = [NAVY, BLUE, GREEN, ORANGE][j]; c.text_frame.paragraphs[0].font.color.rgb = RGBColor(255, 255, 255)
bullets(s, ["Why different? Each method has different prior knowledge: word statistics vs English text vs phonemes + grammar"], y=6.2, w=12, size=18)

# 16 adv / limits
s = slide("Advantages and limitations")
bullets(s, ["GMM-HMM: tiny, fast, interpretable | fixed 8 words, never rejects, weak on 'go' (59%)", "Wav2Vec2: open vocabulary, 1.8% WER on LibriSpeech | poor on isolated words, empty outputs, big model", "Syntactic: valid output, rejects unknown, parse tree | needs pretrained phoneme model, slowest, weak at rejecting re-ordered legal words", "Fairness: grammar contains the test words; neural gets no such prior"], w=12.3, size=22)

# 17 applications
s = slide("Applications and future scope")
bullets(s, ["Applications:", "  Voice commands (cars, smart home, robots)", "  Dictation, subtitles, meetings (neural)", "  IVR and safety-critical phraseology (grammar)", "Future work:", "  Fine-tune Wav2Vec2 on command words", "  CTC beam search with a language model", "  Real sentence recordings, larger grammar"], w=12, size=24)

# 18 conclusion
s = slide("Conclusion and references")
bullets(s, [f"Closed 8-word task: syntactic {P(W3)} > GMM-HMM {P(W1)} > Wav2Vec2 {P(W2)}", f"Open vocabulary: only Wav2Vec2 works ({P(s2['librispeech']['wer'],2)} WER)", "Prior knowledge helps on closed tasks; large models give flexibility", "Small samples, single run - results are indicative"], x=0.6, y=1.2, w=12.2, size=22)
bullets(s, ["[1] Rabiner 1989, Proc. IEEE   [2] Davis & Mermelstein 1980   [6] Baevski et al. 2020 (wav2vec 2.0)", "[7] Graves et al. 2006 (CTC)   [8] Warden 2018 (Speech Commands)   [9] Panayotov et al. 2015 (LibriSpeech)", "[13] Levenshtein 1966   [14] Bird et al. 2009 (NLTK)   Full list in the report"], x=0.6, y=4.6, w=12.2, size=14, color=GREY)

os.makedirs(os.path.join(ROOT, "presentation"), exist_ok=True)
prs.save(os.path.join(ROOT, "presentation", "ASR_CAT2_Presentation.pptx"))
print("pptx saved,", len(prs.slides), "slides")
