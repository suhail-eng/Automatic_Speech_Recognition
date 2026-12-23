"""
Build presentation/ASR_CAT2_Visual_Presentation.pptx  (dark, visual, STOP-centred) + presentation/Speaker_Guide.md
Flowcharts are NATIVE, editable PowerPoint shapes with real connectors. Diagrams come from presentation/assets/.
All numbers are read from results/*.json.
"""
import os, json
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.oxml.ns import qn
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
A = os.path.join(ROOT, "presentation", "assets"); R = os.path.join(ROOT, "results"); SS = os.path.join(ROOT, "screenshots")
s1 = json.load(open(os.path.join(R, "stage1_statistical.json"))); s2 = json.load(open(os.path.join(R, "stage2_neural.json")))
s3 = json.load(open(os.path.join(R, "stage3_syntactic.json"), encoding="utf-8"))
pc = lambda x, d=1: f"{100 * x:.{d}f}%"
ACC1, ACC2, ACC3 = s1["test_accuracy"], s2["words"]["accuracy"], s3["words"]["accuracy_forced"]
lib = s2["librispeech"]; cnn = s2["cnn"]

rgb = lambda h: RGBColor.from_string(h.lstrip("#").upper())
BG, PANEL, BLUE, BLUE2, LBLUE, TXT, MUTED, YEL, GREEN, ORANGE, RED = "0B1220", "12203A", "2563EB", "1D4ED8", "93C5FD", "E2E8F0", "94A3B8", "FBBF24", "16A34A", "EA580C", "F87171"
FONT = "Calibri"

prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
GUIDE = []     # (title, notes)


# ------------------------------------------------------------------ helpers
def new_slide(title, tag=None, tagcolor=BLUE, notes=""):
    s = prs.slides.add_slide(BLANK)
    bg = s.background.fill; bg.solid(); bg.fore_color.rgb = rgb(BG)
    if tag:
        chip(s, 0.5, 0.28, 5.2, 0.38, tag, tagcolor, 12)
    t = s.shapes.add_textbox(Inches(0.5), Inches(0.62), Inches(12.3), Inches(0.8)); tf = t.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = title; p.font.size = Pt(32); p.font.bold = True; p.font.color.rgb = rgb(TXT); p.font.name = FONT
    ft = s.shapes.add_textbox(Inches(0.5), Inches(7.08), Inches(12.3), Inches(0.3)).text_frame.paragraphs[0]
    ft.text = f"ASR case study  |  CAT 2  |  RRN 180                                                                                                                               {len(prs.slides)}"
    ft.font.size = Pt(10); ft.font.color.rgb = rgb(MUTED); ft.font.name = FONT
    s.notes_slide.notes_text_frame.text = notes
    GUIDE.append((len(prs.slides), title, notes))
    return s


def text(s, x, y, w, h, t, size=20, color=TXT, bold=False, align=PP_ALIGN.LEFT, italic=False, anchor=MSO_ANCHOR.TOP):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    for i, line in enumerate(t.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line; p.alignment = align; p.font.size = Pt(size); p.font.bold = bold; p.font.italic = italic; p.font.color.rgb = rgb(color); p.font.name = FONT
    return tb


def bullets(s, x, y, w, items, size=22, gap=10, color=TXT, h=5):
    h = min(h, 7.0 - y)
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = "•  " + it; p.font.size = Pt(size); p.font.color.rgb = rgb(color); p.font.name = FONT; p.space_after = Pt(gap)
    return tb


def box(s, x, y, w, h, t, fill=BLUE, size=18, color="FFFFFF", bold=True, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, lw=2):
    b = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    b.fill.solid(); b.fill.fore_color.rgb = rgb(fill)
    if line: b.line.color.rgb = rgb(line); b.line.width = Pt(lw)
    else: b.line.fill.background()
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE: b.adjustments[0] = 0.18
    b.shadow.inherit = False
    tf = b.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.08); tf.margin_top = tf.margin_bottom = Inches(0.03)
    for i, line_ in enumerate(t.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line_; p.alignment = PP_ALIGN.CENTER; p.font.size = Pt(size if i == 0 else max(size - 3, 11)); p.font.bold = bold and i == 0; p.font.color.rgb = rgb(color); p.font.name = FONT
    return b


def chip(s, x, y, w, h, t, fill, size=14, color="FFFFFF"):
    return box(s, x, y, w, h, t, fill, size, color, True)


def arrow(s, a, b, sa=3, sb=1, color=LBLUE, width=2.75):
    """Real connector glued to connection sites (0 top, 1 left, 2 bottom, 3 right) with an arrow head."""
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, 0, 0, 0, 0)
    c.begin_connect(a, sa); c.end_connect(b, sb)
    c.line.color.rgb = rgb(color); c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    return c


def pic(s, name, x, y, w=None, h=None, folder=A):
    path = name if os.path.isabs(name) else os.path.join(folder, name)
    iw, ih = Image.open(path).size
    if w and h:
        sc = min(w / iw, h / ih); w, h = iw * sc, ih * sc
    elif w: h = w * ih / iw
    else: w = h * iw / ih
    return s.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h)), w, h


def card(s, x, y, w, h, big, small, fill=BLUE):
    b = box(s, x, y, w, h, big, fill, 34, "FFFFFF", True)
    tf = b.text_frame; p = tf.add_paragraph(); p.text = small; p.alignment = PP_ALIGN.CENTER; p.font.size = Pt(14); p.font.color.rgb = rgb("E2E8F0"); p.font.name = FONT
    return b


def panel(s, x, y, w, h, line=BLUE):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)); b.adjustments[0] = 0.04
    b.fill.solid(); b.fill.fore_color.rgb = rgb(PANEL); b.line.color.rgb = rgb(line); b.line.width = Pt(1.5); b.shadow.inherit = False
    return b


def strengths_limits(s, x, y, w, good, bad, h=2.7, size=17):
    panel(s, x, y, w / 2 - 0.1, h, GREEN); panel(s, x + w / 2 + 0.1, y, w / 2 - 0.1, h, RED)
    text(s, x + 0.15, y + 0.05, w / 2 - 0.4, 0.4, "Strengths", 18, "4ADE80", True)
    text(s, x + w / 2 + 0.25, y + 0.05, w / 2 - 0.4, 0.4, "Limitations", 18, RED, True)
    bullets(s, x + 0.15, y + 0.5, w / 2 - 0.4, good, size, 5, h=h - 0.5)
    bullets(s, x + w / 2 + 0.25, y + 0.5, w / 2 - 0.4, bad, size, 5, h=h - 0.5)


# ================================================================== 1 TITLE
s = prs.slides.add_slide(BLANK); s.background.fill.solid(); s.background.fill.fore_color.rgb = rgb(BG)
text(s, 0.8, 0.9, 11.7, 1.0, "How does a computer understand", 34, LBLUE, False)
text(s, 0.8, 1.5, 11.7, 1.5, "“STOP” ?", 72, YEL, True)
text(s, 0.8, 3.0, 11.7, 0.8, "Automatic Speech Recognition – statistical, neural and syntactic approaches", 24, TXT)
pic(s, "01_speaker_to_waveform.png", 0.8, 3.75, w=8.2, h=2.9)
text(s, 0.8, 6.75, 11.7, 0.4, "CAT 2 case study   |   RRN 180   |   Name: ______________________", 16, MUTED)
n = "Open with the question: when you say STOP into a microphone, what does the computer actually get? We follow this one word through three different recognisers."
s.notes_slide.notes_text_frame.text = n; GUIDE.append((1, "Title: How does a computer understand STOP?", n))

# ================================================================== 2 RUNNING EXAMPLE
s = new_slide("Our running example: someone says “STOP”", "THE BIG IDEA",
              notes="Speech is air pressure. The microphone turns it into voltage and the computer samples it 16,000 times per second. The result is just a long list of numbers; nothing in it says 'stop' yet. All three recognisers start from this same list of numbers.")
pic(s, "01_speaker_to_waveform.png", 0.5, 1.6, w=12.3)
chip(s, 0.8, 5.5, 3.6, 0.7, "air pressure → voltage", BLUE2, 18); chip(s, 4.85, 5.5, 3.6, 0.7, "16,000 samples / second", BLUE2, 18); chip(s, 8.9, 5.5, 3.6, 0.7, "just numbers – no meaning yet", "B45309", 18)
text(s, 0.8, 6.4, 11.8, 0.5, "The recogniser’s job: turn that list of numbers into the word  STOP.", 22, YEL, True, PP_ALIGN.CENTER)

# ================================================================== 3 THREE WAYS
s = new_slide("Three different ways to recognise the same word", "OVERVIEW",
              notes="This is the map of the whole project. Statistical: hand-designed features plus one probability model per word. Neural: a big pretrained network that reads raw audio and writes letters. Syntactic: a network that only writes down sounds (phonemes), then a dictionary and a grammar decide the sentence. These are three different mechanisms - they are not the same method with different names.")
pic(s, "22_stop_three_ways.png", 0.6, 1.5, w=12.1, h=4.1)
text(s, 0.6, 5.85, 12.1, 1.1, "Same audio  →  three different mechanisms\nStatistical = probability models  |  Neural = learned letters  |  Syntactic = sounds + dictionary + grammar", 18, TXT, False, PP_ALIGN.CENTER)

# ================================================================== 4 DATA
s = new_slide("What we tested on", "PROJECT AT A GLANCE",
              notes="Google Speech Commands, eight words. 300 training, 60 validation and 100 test clips per word. The split is speaker-independent: the dataset's official lists place each speaker in only one split and we checked that no speaker appears in two splits. Wav2Vec2 is additionally tested on 20 LibriSpeech sentences. The sentence clips are synthetic, made by joining real single-word recordings.")
for i, (big, small) in enumerate([("8 words", "yes · no · up · down\nleft · right · stop · go"), ("2,400", "training clips\n(300 per word)"), ("480", "validation clips\n(model selection only)"), ("800", "test clips\n(unseen speakers)")]):
    card(s, 0.6 + i * 3.1, 1.7, 2.9, 1.9, big, small, [BLUE, BLUE2, BLUE2, "B45309"][i])
bullets(s, 0.8, 4.0, 11.8, ["Speaker-independent split – overlap between train / validation / test speakers = 0", "Open vocabulary test: 20 LibriSpeech test-clean sentences (Wav2Vec2 only)", "Sentence test: 200 SYNTHETIC clips made by joining real single-word recordings", "Everything on the next slides is a real measurement from our experiment scripts"], 22, 12)

# ================================================================== 5 FLOWCHART 1/2
s = new_slide("Statistical flowchart (1/2): from sound to 39 numbers", "1  STATISTICAL  ·  MFCC + GMM-HMM", BLUE,
              notes="Walk down the chain. Audio input: the STOP recording. Preprocessing: convert to mono 16 kHz. Silence trimming removes the quiet start and end. MFCC feature extraction converts each 25 ms slice of sound into 13 numbers that describe its spectral shape. Then we add delta and delta-delta, which describe how those numbers change over time, so every 10 ms frame becomes 39 numbers. On the right are real pictures from our STOP recording for each stage.")
labels = [("Audio input: STOP", BLUE), ("Preprocessing", BLUE2), ("Silence trimming", BLUE2), ("MFCC feature extraction", BLUE2), ("13 MFCC coefficients", BLUE2), ("Add Delta and Delta-Delta", BLUE2), ("39 features per audio frame", "B45309")]
subs = ["1 s recording", "mono · 16 kHz", "remove quiet start / end", "25 ms windows · mel scale · DCT", "describe the sound shape", "how it changes · how the change changes", "13 + 13 + 13 = 39"]
shp = []
for i, ((lab, col), sub) in enumerate(zip(labels, subs)):
    b = box(s, 0.6, 1.55 + i * 0.77, 5.2, 0.6, f"{lab}", col, 19, line=LBLUE, lw=1.5); shp.append(b)
    text(s, 5.9, 1.62 + i * 0.77, 2.2, 0.5, "", 12)
for i in range(6):
    arrow(s, shp[i], shp[i + 1], 2, 0)
# side captions + real pictures
for k, (nm, cap, x, y) in enumerate([("thumb_1_waveform.png", "① audio", 6.35, 1.5), ("thumb_2_trim.png", "② silence trimmed", 9.7, 1.5), ("thumb_3_mfcc.png", "③ 13 MFCC", 6.35, 4.0), ("thumb_4_features39.png", "④ 39 features", 9.7, 4.0)]):
    panel(s, x - 0.08, y - 0.05, 3.3, 2.35, LBLUE)
    pic(s, nm, x, y, w=3.15, h=2.25)
text(s, 6.3, 6.5, 6.6, 0.4, "Left: the chain (editable shapes).  Right: real pictures of the STOP recording.", 14, MUTED, False, PP_ALIGN.LEFT, True)

# ================================================================== 6 FLOWCHART 2/2
s = new_slide("Statistical flowchart (2/2): choose the best word model", "1  STATISTICAL  ·  MFCC + GMM-HMM", BLUE,
              notes="Now the 39 features of the STOP clip are compared with eight trained word models, one per word. Each model is a GMM-HMM and returns a log-likelihood: how well it explains this sound. The numbers in the boxes are the real scores from our trained models for this exact STOP recording. The highest score wins, so the output is STOP.")
words = ["yes", "no", "up", "down", "left", "right", "stop", "go"]
import sys
sys.path.insert(0, os.path.join(ROOT, "src"))
import statistical_asr as _stat
from audio_processing import load_audio as _load
_rec = _stat.GMMHMMRecognizer.load(os.path.join(ROOT, "models", "gmm_hmm.pkl"))
_w, _ll, _ = _rec.predict_audio(_load(os.path.join(ROOT, "app", "examples", "real2__stop.wav")))
assert _w == "stop"
rec_ll = {w: int(round(v)) for w, v in zip(_rec.words, _ll)}   # REAL scores of the trained models for the STOP clip
src = box(s, 0.4, 3.25, 2.3, 1.2, "39 features\nper audio frame", "B45309", 19, line=YEL)
mods = []
for i, w_ in enumerate(words):
    top = (w_ == "stop")
    m = box(s, 3.55, 1.45 + i * 0.68, 2.35, 0.56, f"{w_.upper()}   {rec_ll[w_]}", "CA8A04" if top else BLUE2, 17, "0B1220" if top else "FFFFFF", True, line=YEL if top else LBLUE, lw=1.2)
    mods.append(m)
text(s, 3.2, 6.95 - 0.05, 3.2, 0.3, "", 10)
lik = box(s, 7.0, 3.2, 1.9, 1.3, "Likelihood\nscores", BLUE, 19, line=LBLUE)
best = box(s, 9.2, 3.2, 1.7, 1.3, "Select the\nhighest", BLUE, 19, line=LBLUE)
out = box(s, 11.2, 3.2, 1.7, 1.3, "Output:\nSTOP", "CA8A04", 22, "0B1220", True, line=YEL)
for m in mods:
    arrow(s, src, m, 3, 1, LBLUE, 1.5); arrow(s, m, lik, 3, 1, LBLUE, 1.5)
arrow(s, lik, best); arrow(s, best, out)
text(s, 0.4, 4.6, 2.5, 0.9, "compared with the\n8 trained GMM-HMM\nword models  →", 15, LBLUE, True, PP_ALIGN.CENTER)
text(s, 3.2, 6.9, 3.7, 0.3, "numbers = real log-likelihoods for this clip", 11, MUTED, False, PP_ALIGN.LEFT, True)
text(s, 7.0, 4.7, 5.9, 1.2, "Each model asks:\n“How likely is this sound if the word were mine?”\nThe model with the highest score wins.", 16, TXT)

# ================================================================== 7 NUMBERS
s = new_slide("What the computer really receives: numbers", "1  STATISTICAL  ·  STEP: AUDIO",
              notes="Zoom into 2.5 milliseconds of the STOP recording: that is 40 numbers. The computer has no idea this is a word. Speech recognition is the problem of turning these numbers back into the word.")
pic(s, "02_computer_sees_numbers.png", 1.2, 1.45, w=10.9, h=4.65)
text(s, 0.8, 6.3, 11.8, 0.7, "No letters, no meaning – just a long list of sample values. Recognition = finding the word hidden in them.", 20, YEL, True, PP_ALIGN.CENTER)

# ================================================================== 8 PREPROCESSING
s = new_slide("Preprocessing: get every recording into the same shape", "1  STATISTICAL  ·  STEP: PREPROCESSING",
              notes="Sampling rate means how many measurements per second; speech models use 16,000. Our code loads any file, converts to mono and resamples to 16 kHz so all recordings look alike. Pre-emphasis is a classic step that boosts the high frequencies - I show it as a concept; our implementation does not apply it separately, MFCC extraction uses a mel filter bank instead. Per-clip normalisation (CMVN) is applied after the MFCCs.")
pic(s, "03_preprocessing.png", 0.5, 1.5, w=12.3, h=3.9)
for i, (t_, c_) in enumerate([("Sampling rate: 16,000 measurements / s", BLUE2), ("Mono, resampled to 16 kHz in our code", BLUE2), ("Pre-emphasis: classic idea, shown as concept only", "92400E")]):
    chip(s, 0.6 + i * 4.15, 5.65, 3.95, 0.8, t_, c_, 15)
text(s, 0.6, 6.55, 12, 0.4, "Our pipeline: load → mono → 16 kHz → trim silence → MFCC → per-clip normalisation (CMVN)", 15, MUTED, False, PP_ALIGN.CENTER)

# ================================================================== 9 SILENCE
s = new_slide("Silence trimming: keep only the speech", "1  STATISTICAL  ·  STEP: END-POINT DETECTION",
              notes="The recording is one second but the word STOP lasts less than half of that. The quiet parts at the start and end carry no information and confuse the models. We trim anything more than 25 dB below the peak. In an early test this raised validation accuracy from about 70 percent to about 81 percent. In this clip 0.42 seconds of speech remain.")
pic(s, "04_silence_trimming.png", 0.7, 1.45, w=9.0)
panel(s, 10.0, 1.6, 2.9, 4.6)
text(s, 10.15, 1.7, 2.6, 0.5, "Why trim?", 20, YEL, True)
bullets(s, 10.15, 2.3, 2.65, ["Silence has no information", "Models would waste states on it", "Cleaner features"], 16, 8)
card(s, 10.2, 4.55, 2.5, 1.5, "+11 pts", "validation accuracy in an early test (≈70% → ≈81%)", "B45309")

# ================================================================== 10 MFCC
s = new_slide("MFCC: a compact “fingerprint” of each 25 ms of sound", "1  STATISTICAL  ·  STEP: FEATURES",
              notes="MFCC stands for Mel-Frequency Cepstral Coefficients. We cut the sound into 25 ms windows every 10 ms, compute the spectrum, group it with filters spaced like human hearing (the mel scale), take the logarithm and apply a DCT. The result is 13 numbers per window. Left is the spectrogram, right are the 13 MFCC rows over time for our STOP recording; each row is rescaled so the pattern is visible.")
steps = ["25 ms window", "Spectrum (FFT)", "Mel filter bank (40)", "Log", "DCT → 13 MFCC"]
bs = []
for i, t_ in enumerate(steps):
    bs.append(box(s, 0.5 + i * 2.5, 1.5, 2.2, 0.85, t_, BLUE2 if i < 4 else "B45309", 16, line=LBLUE, lw=1.2))
for i in range(4): arrow(s, bs[i], bs[i + 1])
pic(s, "05_mfcc_heatmap.png", 0.5, 2.6, w=9.0)
panel(s, 9.8, 2.7, 3.1, 3.6)
text(s, 9.95, 2.75, 2.8, 0.5, "What is MFCC?", 20, YEL, True)
bullets(s, 9.95, 3.3, 2.85, ["Describes the shape of the sound spectrum", "Follows how human hearing works (mel scale)", "13 numbers per 10 ms frame", "c0 ≈ overall energy, c1…c12 = spectral shape"], 15, 6)

# ================================================================== 11 DELTA
s = new_slide("Delta and Delta-Delta: adding movement", "1  STATISTICAL  ·  STEP: FEATURES",
              notes="A single frame is a snapshot. Speech is movement, so we add the delta, which says how fast each MFCC is changing, and the delta-delta, which says how that change is changing. Thirteen plus thirteen plus thirteen gives 39 numbers for every 10 ms frame. The curves on the left are real, for coefficient c1 of the STOP recording.")
pic(s, "06_delta_curves.png", 0.4, 1.5, w=6.2, h=5.2)
b1 = box(s, 6.9, 1.7, 1.9, 1.1, "13\nMFCC", BLUE2, 20, line=LBLUE); p1 = text(s, 8.85, 1.9, 0.4, 0.6, "+", 30, YEL, True)
b2 = box(s, 9.3, 1.7, 1.7, 1.1, "13\nDelta", "15803D", 20, line="4ADE80"); text(s, 11.0, 1.9, 0.4, 0.6, "+", 30, YEL, True)
b3 = box(s, 11.4, 1.7, 1.6, 1.1, "13\nΔΔ", "C2410C", 20, line=ORANGE)
box(s, 6.9, 3.25, 6.1, 0.9, "= 39 features per 10 ms frame", "CA8A04", 24, "0B1220", line=YEL)
for sh in (b1, b2, b3): pass
text(s, 6.9, 4.4, 6.1, 0.4, "One frame = one column of numbers:", 16, MUTED)
for k in range(39):
    c_ = BLUE if k < 13 else ("16A34A" if k < 26 else ORANGE)
    r = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(6.9 + k * 0.1564), Inches(4.85), Inches(0.14), Inches(0.9)); r.fill.solid(); r.fill.fore_color.rgb = rgb(c_); r.line.fill.background()
text(s, 6.9, 5.85, 6.1, 0.9, "Delta = change over time\nDelta-Delta = change of the change", 18, TXT)

# ================================================================== 12 GMM
s = new_slide("GMM: the probability of a sound, as a mixture of bell curves", "1  STATISTICAL  ·  MODEL: GMM",
              notes="A Gaussian is a bell curve. Real feature values are not shaped like one bell, so a Gaussian Mixture Model adds several bell curves with different weights. Here we fitted three Gaussians to real values of one MFCC feature taken from 300 STOP training clips; the gold curve is their sum. In the real system each HMM state has a mixture of three Gaussians over all 39 dimensions with diagonal covariance, and the parameters are learned automatically.")
pic(s, "07_gmm.png", 0.5, 1.5, w=8.0)
panel(s, 8.8, 1.7, 4.1, 4.4)
bullets(s, 9.0, 1.85, 3.8, ["One Gaussian = one bell curve", "Several Gaussians added = flexible shape", "Gives the probability of a feature value", "In our model: 3 Gaussians per state, 39 dimensions", "Weights, means and spreads are learned, not typed in"], 17, 8)
text(s, 0.6, 6.2, 8.2, 0.6, "Illustration uses real data: one MFCC feature of 300 “stop” training clips.", 14, MUTED, False, PP_ALIGN.LEFT, True)

# ================================================================== 13 HMM
s = new_slide("HMM: speech moves through hidden stages", "1  STATISTICAL  ·  MODEL: HMM",
              notes="An HMM has hidden states and probabilities of staying in a state or moving to the next. Ours is left-to-right: it can only stay or move forward, because speech only moves forward in time. Our STOP model has eight states. They are not letters; they are internal stages of the sound, learned automatically. The probabilities on the arrows are the real learned values of the trained STOP model.")
pic(s, "08_hmm_states.png", 0.4, 1.55, w=12.5)
for i, (t_, c_) in enumerate([("Hidden = we never see the state, only the sound", BLUE2), ("Left-to-right = only stay or move forward", BLUE2), ("8 states per word model – stages, not letters", "92400E")]):
    chip(s, 0.6 + i * 4.15, 5.4, 3.95, 0.9, t_, c_, 16)
text(s, 0.6, 6.45, 12, 0.5, "Arrow numbers are the real probabilities learned for the STOP model (stay / move forward).", 14, MUTED, False, PP_ALIGN.CENTER, True)

# ================================================================== 14 ALIGNMENT
s = new_slide("Watching the hidden states follow the word “STOP”", "1  STATISTICAL  ·  MODEL: HMM IN ACTION",
              notes="This is the Viterbi alignment of the trained STOP model on our recording: which hidden state best explains each moment. The states move forward in order as the sound changes from the s hiss through the t burst and the vowel to the final p. This clip used the first five of the eight states because it is short. The states are not individual letters; they are learned stages of the sound.")
pic(s, "09_viterbi_alignment.png", 0.5, 1.5, w=8.6)
panel(s, 9.4, 1.7, 3.5, 4.2)
bullets(s, 9.55, 1.85, 3.25, ["Real result from our trained model", "States advance in order, never backwards", "S1 … S5 used for this short clip", "States ≠ letters: they are learned stages of the sound"], 17, 8)

# ================================================================== 15 COMBINATION
s = new_slide("GMM + HMM = the statistical recogniser", "1  STATISTICAL  ·  MODEL: GMM-HMM",
              notes="Put them together. The HMM handles the sequence of hidden states over time. The GMM inside every state handles the probability of the features we observe there. GMM-HMM gives one number for how well the whole recording fits one word, the likelihood. Training uses the Baum-Welch algorithm, which is Expectation-Maximisation, and scoring uses the forward algorithm.")
pic(s, "10_gmm_hmm_concept.png", 0.4, 1.6, w=12.5)
text(s, 0.6, 5.9, 12.1, 0.9, "HMM = the sequence   +   GMM = the feature probabilities   =   GMM-HMM, one per word", 21, YEL, True, PP_ALIGN.CENTER)

# ================================================================== 16 TRAINING
s = new_slide("How the word models are trained: Baum-Welch (EM)", "1  STATISTICAL  ·  TRAINING",
              notes="Nobody types the probabilities in. We start with a rough guess, then repeat two steps: the E-step uses the forward-backward algorithm to estimate how likely each state is for each frame, the M-step updates transitions, mixture weights, means and variances. We repeat up to 15 times, stopping early if the likelihood stops improving. We chose 8 states and 3 Gaussians by trying 4, 6 and 8 states with 2 or 3 mixtures on the validation set only. Training all 8 models took about 23 seconds on CPU.")
loop = [("Start with a rough guess", BLUE2), ("E-step: how likely is each\nstate for each frame?", BLUE), ("M-step: update probabilities,\nmeans and variances", BLUE)]
lb = [box(s, 0.6 + i * 4.2, 1.8, 3.7, 1.2, t_, c_, 18, line=LBLUE) for i, (t_, c_) in enumerate(loop)]
arrow(s, lb[0], lb[1]); arrow(s, lb[1], lb[2])
back = box(s, 4.8, 3.5, 3.7, 0.8, "repeat up to 15 times (until it stops improving)", "92400E", 15, line=YEL)
arrow(s, lb[2], back, 2, 3, YEL); arrow(s, back, lb[1], 0, 2, YEL)
for i, (big, small) in enumerate([("8 states", "per word model"), ("3 Gaussians", "per state (diagonal)"), ("2,400", "training clips"), ("≈23 s", "to train all 8 models (CPU)")]):
    card(s, 0.6 + i * 3.1, 4.7, 2.9, 1.5, big, small, [BLUE2, BLUE2, BLUE2, "B45309"][i])
text(s, 0.6, 6.4, 12.1, 0.5, "Settings chosen on the validation set: 4 / 6 / 8 states × 2 / 3 Gaussians  →  best = 8 states, 3 Gaussians", 15, MUTED, False, PP_ALIGN.CENTER, True)

# ================================================================== 17 LIKELIHOOD
s = new_slide("Choosing the word: compare the eight likelihood scores", "1  STATISTICAL  ·  DECISION",
              notes="These are the real scores of our eight trained word models for the STOP recording. Each bar says how well that word's model explains the sound. STOP has the highest log-likelihood so the output is STOP. The other models are clearly worse for this clip. NO, GO and UP are the closest competitors, which matches the confusions we see on the test set.")
pic(s, "11_likelihood_scores.png", 0.5, 1.5, w=8.4)
box(s, 9.4, 2.0, 3.5, 1.1, "Highest score →", BLUE2, 20, line=LBLUE)
box(s, 9.4, 3.5, 3.5, 1.4, "Output: STOP", "CA8A04", 30, "0B1220", line=YEL)
text(s, 9.4, 5.1, 3.6, 1.3, "Real log-likelihoods of our trained models on this test clip (closer to 0 = better).", 14, MUTED, False, PP_ALIGN.LEFT, True)

# ================================================================== 18 STAT RESULTS
s = new_slide("Statistical results on 800 unseen-speaker clips", "1  STATISTICAL  ·  RESULTS",
              notes=f"Test accuracy {pc(ACC1,2)}, about 6 milliseconds per clip. The confusion matrix shows the problem words: GO is often mistaken for NO (20 of 100) and DOWN for NO (14 of 100) because they share similar vowel and nasal sounds. UP, LEFT and YES are recognised very well.")
pic(s, "17_confusion_gmmhmm.png", 0.4, 1.45, h=5.3)
card(s, 6.1, 1.6, 3.0, 1.4, pc(ACC1, 2), "test accuracy", BLUE2); card(s, 9.4, 1.6, 3.4, 1.4, f"{s1['ms_per_clip']:.1f} ms", "per clip (CPU)", BLUE2)
strengths_limits(s, 6.1, 3.25, 6.7, ["Tiny and fast", "Trains in seconds on CPU", "Every number is explainable"], ["Only 8 fixed words", "Never says “I don’t know”", "Weakest: GO 59%, DOWN 73%"], 3.3)

# ================================================================== 19 NEURAL FLOWCHART
s = new_slide("Neural approach – flowchart: Wav2Vec2 + CTC", "2  NEURAL  ·  WAV2VEC2 + CTC", GREEN,
              notes="The neural approach is completely different. It receives the raw waveform, no MFCCs. A convolutional encoder turns it into 20 millisecond frames, a transformer lets each frame look at the whole utterance, and a linear layer gives a probability for each character or the CTC blank in every frame. Greedy CTC decoding then picks the best symbol per frame, merges repeats and removes blanks to get the text. We did not train this model; it is the pretrained facebook/wav2vec2-base-960h. We wrote the decoder.")
nb = ["Raw audio\nSTOP", "CNN feature\nencoder", "Transformer\n(context)", "Character\nprobabilities", "Greedy CTC\ndecoding", "Text:\nstop"]
nc = [BLUE2, "15803D", "15803D", "15803D", "C2410C", "CA8A04"]
objs = [box(s, 0.4 + i * 2.1, 2.0, 1.85, 1.5, t_, c_, 18, "0B1220" if i == 5 else "FFFFFF", line=YEL if i == 5 else "86EFAC", lw=1.5) for i, (t_, c_) in enumerate(zip(nb, nc))]
for i in range(5): arrow(s, objs[i], objs[i + 1], color="86EFAC")
for i, t_ in enumerate(["16 kHz waveform\nno hand-made features", "turns audio into\n20 ms frames", "each frame sees the\nwhole utterance", "32 symbols per frame:\na–z, ', space, blank", "argmax → merge repeats\n→ remove blanks", ""]):
    text(s, 0.35 + i * 2.1, 3.6, 1.95, 1.0, t_, 13, MUTED, False, PP_ALIGN.CENTER)
panel(s, 0.5, 4.9, 12.3, 1.8, GREEN)
bullets(s, 0.7, 5.0, 11.9, ["Pretrained model: facebook/wav2vec2-base-960h – NOT trained by us (self-supervised, then CTC fine-tuned on 960 h of LibriSpeech)", "Our work: own greedy CTC decoder (matches the Hugging Face decoder on 50 / 50 test clips) and the evaluation", "Open vocabulary: it can write any English text – not only the eight words"], 17, 6)

# ================================================================== 20 CTC REAL
s = new_slide("CTC in action on our STOP recording", "2  NEURAL  ·  CTC DECODING", GREEN,
              notes="This heatmap is the real output of Wav2Vec2 for our STOP clip: for each 20 ms frame, the probability of each character. Most frames are 'blank' which means nothing new is being said. Around frame 10 the model hears S, then T, then O, then P. Greedy CTC takes the best symbol in each frame, merges repeats and deletes blanks and the result is the word stop. Notice that this model spells letters; it never uses a list of eight words.")
pic(s, "12_ctc_real.png", 0.5, 1.45, w=12.3, h=4.6)
for i, (t_, c_) in enumerate([("① best symbol per frame", "15803D"), ("② merge repeats", "15803D"), ("③ delete blanks (_)", "15803D"), ("→ “stop”", "CA8A04")]):
    chip(s, 0.8 + i * 3.1, 6.2, 2.8, 0.65, t_, c_, 17, "0B1220" if i == 3 else "FFFFFF")

# ================================================================== 21 NEURAL RESULTS
s = new_slide("Neural results: great on sentences, weak on isolated words", "2  NEURAL  ·  RESULTS", GREEN,
              notes=f"On the eight isolated words Wav2Vec2 reached {pc(ACC2,2)} with exact string matching, WER 30 percent. Typical failures: UP written as 'ah', LEFT as 'laughed', NO as 'now', plus {s2['words']['n_empty_outputs']} empty outputs. A one-second word gives it no context and the model is trained on audiobooks. On 20 LibriSpeech sentences, evaluated separately, it reaches {pc(lib['wer'],2)} word error rate. That is a small sample, so treat it as indicative.")
pic(s, "18_confusion_wav2vec2.png", 0.4, 1.45, h=5.3)
card(s, 6.1, 1.6, 2.1, 1.4, pc(ACC2, 2), "isolated words", "15803D"); card(s, 8.35, 1.6, 2.1, 1.4, "30.0%", "WER, same set", "15803D"); card(s, 10.6, 1.6, 2.2, 1.4, pc(lib["wer"], 2), "WER on 20 LibriSpeech sentences", "15803D")
strengths_limits(s, 6.1, 3.25, 6.7, ["Open vocabulary", "No training needed", "Very accurate on real sentences"], ["Weak on 1-second words (UP only 52%)", "Can output non-words (“ah”)", "Large model (≈95 M parameters)"], 3.3)

# ================================================================== 22 SYNTACTIC FLOWCHART
s = new_slide("Syntactic flowchart: phonemes → lexicon → grammar", "3  SYNTACTIC  ·  PHONEMES + LEXICON + CFG", ORANGE,
              notes="This is not speech-to-text. The acoustic model here, a pretrained wav2vec2-style phoneme recogniser, outputs only phonemes: for our STOP clip it wrote s, t, ɑ, p. It never outputs words. We then use our own components: a lexicon that maps words to phonemes, a context-free grammar that lists the valid sentences, and phoneme edit distance to find which valid sentence is closest. If nothing is close enough the system rejects. Finally we build a parse tree. The orange outline marks the one pretrained part; everything else is our code.")
xs = [0.35, 3.0, 5.65, 8.3, 10.95]
a1 = box(s, xs[0], 1.6, 2.15, 1.4, "Audio input\nSTOP", BLUE2, 19, line=LBLUE)
a2 = box(s, xs[1], 1.6, 2.15, 1.4, "Phoneme\nrecogniser\n(pretrained)", "9A3412", 17, line=YEL, lw=3.5)
a3 = box(s, xs[2], 1.6, 2.15, 1.4, "Phonemes heard\ns   t   ɑ   p", BLUE2, 18, line=LBLUE)
a4 = box(s, xs[3], 1.6, 2.15, 1.4, "Phoneme edit\ndistance\n(too far → REJECT)", "C2410C", 17, line="FDBA74")
a5 = box(s, xs[4], 1.6, 2.05, 1.4, "Best valid\nsentence\n“stop”", "CA8A04", 18, "0B1220", line=YEL)
for p_, q_ in [(a1, a2), (a2, a3), (a3, a4), (a4, a5)]: arrow(s, p_, q_, color="FDBA74")
g1 = box(s, 2.95, 4.1, 2.3, 1.3, "CFG grammar\n12 valid sentences", "1E40AF", 17, line=LBLUE)
l1 = box(s, 5.65, 4.1, 2.3, 1.3, "Lexicon\nword → phonemes", "1E40AF", 17, line=LBLUE)
c1 = box(s, 8.3, 4.1, 2.15, 1.3, "Candidates:\nphonemes of\neach sentence", "1E40AF", 16, line=LBLUE)
arrow(s, g1, l1, 3, 1, LBLUE); arrow(s, l1, c1, 3, 1, LBLUE); arrow(s, c1, a4, 0, 2, LBLUE)
t1 = box(s, 10.95, 4.1, 2.05, 1.3, "Parse tree\nof the sentence", "15803D", 17, line="86EFAC"); arrow(s, a5, t1, 2, 0, "86EFAC")
text(s, 0.35, 4.2, 2.4, 1.1, "Knowledge we wrote / reuse:", 15, MUTED, False, PP_ALIGN.LEFT, True)
chip(s, 0.35, 5.95, 3.7, 0.55, "orange outline = pretrained network", "9A3412", 14); chip(s, 4.3, 5.95, 4.4, 0.55, "blue boxes = our code and resources", "1E40AF", 14)
text(s, 8.9, 5.9, 4.1, 0.7, "The phoneme model outputs phonemes only – never words.", 15, YEL, True)

# ================================================================== 23 LEXICON + GRAMMAR
s = new_slide("Lexicon and grammar: what the system may say", "3  SYNTACTIC  ·  KNOWLEDGE SOURCES", ORANGE,
              notes="The lexicon is the CMU Pronouncing Dictionary converted to the IPA symbols used by the phoneme model; for example STOP is s t ɑ p. The context-free grammar defines which sentences are legal: any of the eight words alone, or the word GO followed by a direction. NLTK generates exactly twelve valid sentences from it. Anything that is not close to one of these twelve sentences is rejected.")
panel(s, 0.5, 1.5, 3.9, 4.3, LBLUE); panel(s, 4.6, 1.5, 4.6, 4.3, ORANGE); panel(s, 9.4, 1.5, 3.5, 4.3, "22C55E")
text(s, 0.65, 1.55, 3.6, 0.5, "Lexicon (CMU dictionary)", 18, LBLUE, True)
text(s, 4.75, 1.55, 4.3, 0.5, "Grammar (CFG rules)", 18, ORANGE, True)
text(s, 9.55, 1.55, 3.2, 0.5, "12 valid sentences", 18, "4ADE80", True)
import syntactic_asr as _syn
text(s, 0.65, 2.15, 3.7, 3.6, "\n".join(f"{w:<6} →  {' '.join(_syn.word_to_phonemes(w))}" for w in ["yes", "no", "up", "down", "left", "right", "stop", "go"]), 19, TXT)
text(s, 4.75, 2.15, 4.4, 3.6, "S     → CMD | MOVE\nMOVE  → GO DIR\nCMD   → yes | no | up | down\n             left | right | stop | go\nDIR   → up | down | left | right\nGO    → 'go'", 17, TXT)
text(s, 9.55, 2.15, 3.3, 3.6, "yes     no\nup      down\nleft    right\nstop    go\ngo up       go down\ngo left     go right", 18, TXT)
chip(s, 0.5, 6.05, 12.4, 0.65, "The CFG generates exactly 12 valid sentences – anything not close to one of them is rejected", "9A3412", 17)

s = new_slide("Parse tree: how a sentence is built from the grammar", "3  SYNTACTIC  ·  PARSE TREE", ORANGE,
              notes="A parse tree shows how the recognised sentence is built from grammar rules. For STOP the tree is S, then CMD, then STOP, then the word. For the two-word sentence 'go left' it is S, MOVE, then GO and DIR, each ending in its word. The trees are built by the NLTK chart parser from our grammar, and a sentence that is not in the grammar has no parse tree, which is another way of seeing why it is rejected.")
pic(s, "15_parse_tree_stop.png", 1.2, 1.5, w=4.2, h=5.1); pic(s, "15b_parse_tree_go_left.png", 5.9, 1.5, w=7.0, h=5.1)
text(s, 0.8, 6.6, 12, 0.4, "Built by the NLTK chart parser from our grammar. No parse tree exists for a sentence outside the grammar.", 15, MUTED, False, PP_ALIGN.CENTER, True)

# ================================================================== 24 EDIT DISTANCE
s = new_slide("Choosing the sentence: phoneme edit distance", "3  SYNTACTIC  ·  DECODING", ORANGE,
              notes="Edit distance counts the minimum insertions, deletions and substitutions needed to turn one phoneme sequence into another. We compare what was heard, s t ɑ p, with every valid sentence. 'stop' needs 0 edits; 'up' needs 3; the others need 4. So the grammar picks stop, which is also the correct answer. This is real output for our STOP recording.")
pic(s, "13_syntactic_ranking.png", 0.4, 1.5, w=8.3)
panel(s, 9.0, 1.7, 3.9, 4.4, ORANGE)
text(s, 9.15, 1.8, 3.6, 0.5, "Edit distance", 21, YEL, True)
bullets(s, 9.15, 2.4, 3.6, ["Insert, delete or substitute one phoneme = 1 edit", "Fewest edits wins", "Real result for STOP: 0 edits", "If the best match is still too far → REJECT"], 17, 8)

# ================================================================== 25 SYNTACTIC RESULTS
s = new_slide("Syntactic results: the grammar makes a big difference", "3  SYNTACTIC  ·  RESULTS", ORANGE,
              notes=f"On the shared eight-word test set the syntactic recogniser reaches {pc(ACC3,1)} when forced to choose, and {pc(s3['words']['accuracy_with_rejection'],1)} if rejections count as errors. With the same phoneme front end but no grammar, picking the nearest word of a 5,000-word dictionary gives only {pc(s3['ablation_lexicon_size']['5,000-word lexicon, no grammar']['accuracy'])} and with the full dictionary {pc(s3['ablation_lexicon_size']['full CMUdict lexicon, no grammar']['accuracy'])}. Out-of-vocabulary words such as on, off, cat and dog were rejected {pc(s3['oov_rejection']['rejection_rate'])} of the time. Fairness note: the grammar contains exactly the test words, which the neural system is not told.")
pic(s, "20_grammar_ablation.png", 0.4, 1.5, w=5.9, h=3.5)
pic(s, "19_confusion_syntactic.png", 6.4, 1.45, w=3.9, h=3.6)
text(s, 10.45, 1.7, 2.6, 3.3, f"With rejection switched on:\n{pc(s3['words']['accuracy_with_rejection'],1)} accuracy\n({s3['words']['rejected_in_vocab']} of 800 correct words also rejected)", 16, MUTED, False, PP_ALIGN.LEFT, True)
card(s, 0.6, 5.25, 2.9, 1.45, pc(ACC3, 1), "closed-set accuracy", "C2410C"); card(s, 3.7, 5.25, 3.0, 1.45, pc(s3["oov_rejection"]["rejection_rate"], 1), "unknown words rejected", "C2410C")
text(s, 7.0, 5.3, 5.9, 1.4, f"{s3['words']['ms_per_clip']:.0f} ms per clip (phoneme network + decoding)\nFairness: the grammar already contains the 8 test words.", 17, TXT)

# ================================================================== 26 SYNTACTIC LIMITS
s = new_slide("Syntactic: strengths and honest limitations", "3  SYNTACTIC  ·  STRENGTHS & LIMITS", ORANGE,
              notes=f"Strengths: valid output only, rejection of unknown words, human-readable evidence in the form of phonemes, edit distances and a parse tree. Limitations we measured: a stricter grammar that makes bare up, down, left, right and go illegal drops isolated-word accuracy to {pc(s3['strict_grammar_on_isolated_words']['accuracy_forced'])}, which shows how strongly the grammar shapes the answer. On 200 synthetic sentence clips it recognised {pc(s3['sentences']['command grammar (12 sentences)']['in_grammar_sentence_accuracy'],0)} of in-grammar sentences exactly but rejected only {pc(s3['sentences']['command grammar (12 sentences)']['out_of_grammar_rejection_rate'],0)} of re-ordered, out-of-grammar ones such as 'left go', because they sound like legal commands. It also depends on a pretrained phoneme model.")
strengths_limits(s, 0.6, 1.6, 12.1, ["Output is always a valid sentence", f"Rejects unknown words ({pc(s3['oov_rejection']['rejection_rate'])})", "Explainable: phonemes, distances, parse tree", "Best accuracy on the closed 8-word task"],
                 ["Needs a pretrained phoneme recogniser", "Fixed language – cannot transcribe free speech", f"Strict grammar → isolated-word accuracy {pc(s3['strict_grammar_on_isolated_words']['accuracy_forced'])}", f"Rejected only {pc(s3['sentences']['command grammar (12 sentences)']['out_of_grammar_rejection_rate'],0)} of re-ordered sentences (“left go”)", f"Slowest here: {s3['words']['ms_per_clip']:.0f} ms per clip"], 4.2, 21)
text(s, 0.6, 6.0, 12.1, 0.8, "Sentence tests use SYNTHETIC joined clips (real words glued together), not natural continuous speech.", 17, YEL, False, PP_ALIGN.CENTER, True)

# ================================================================== 27 COMPARISON CHART
s = new_slide("Head-to-head on the same 800 test clips", "COMPARISON",
              notes=f"Accuracy: syntactic {pc(ACC3,2)}, statistical {pc(ACC1,2)}, neural {pc(ACC2,2)}; the optional CNN trained on the same data reaches {pc(cnn['accuracy'],2)} in {cnn['ms_per_clip']:.2f} ms. The statistical model is very fast and the syntactic one slowest because it runs a large phoneme network. Important: these are three different mechanisms with different prior knowledge, so the ranking is specific to this closed eight-word task. Wav2Vec2's strength shows on open-vocabulary speech: 1.84 percent word error rate on 20 LibriSpeech sentences, which the other two cannot attempt.")
pic(s, "16_results_comparison.png", 0.6, 1.45, w=12.1, h=4.1)
for i, (t_, c_) in enumerate([("Closed 8-word task: syntactic > statistical > neural", BLUE2), (f"Open vocabulary: only Wav2Vec2 works – {pc(lib['wer'],2)} WER", "15803D"), ("Bonus CNN: 82.75% in 0.35 ms", "6D28D9")]):
    chip(s, 0.6 + i * 4.15, 5.7, 3.95, 0.9, t_, c_, 16)
text(s, 0.6, 6.7, 12.1, 0.35, "Accuracy of Wav2Vec2 needs an exact word match, so “ah” for UP counts as wrong.", 12, MUTED, False, PP_ALIGN.CENTER, True)

# ================================================================== 28 COMPARISON TABLE
s = new_slide("Three mechanisms, side by side", "COMPARISON",
              notes="Use this table to make clear that the approaches are fundamentally different. What each sees as input, what it learned from, what it can output, and how it decides. The ticks and crosses summarise what we measured and what follows from the design.")
rows = [["", "Statistical GMM-HMM", "Neural Wav2Vec2 + CTC", "Syntactic phonemes + CFG"],
        ["Input", "MFCC + Δ + ΔΔ (39)", "raw waveform", "raw waveform → phonemes"],
        ["Core idea", "one probability model per word", "network writes letters", "dictionary + grammar pick the sentence"],
        ["Decision", "highest likelihood", "greedy CTC decoding", "smallest phoneme edit distance"],
        ["Learned by us?", "yes – Baum-Welch", "no – pretrained", "grammar yes; phoneme model pretrained"],
        ["Vocabulary", "8 words", "open", "12 grammar sentences"],
        ["Can reject?", "no", "no", "yes"],
        ["Accuracy (8 words)", pc(ACC1, 2), pc(ACC2, 2), pc(ACC3, 1)],
        ["Time / clip", f"{s1['ms_per_clip']:.0f} ms", f"{s2['words']['ms_per_clip']:.0f} ms", f"{s3['words']['ms_per_clip']:.0f} ms"]]
tbl = s.shapes.add_table(len(rows), 4, Inches(0.5), Inches(1.5), Inches(12.3), Inches(5.2)).table
tbl.columns[0].width = Inches(2.3); [setattr(tbl.columns[i], "width", Inches(3.33)) for i in (1, 2, 3)]
hdr = [BG, BLUE2, "15803D", "C2410C"]
for i, r in enumerate(rows):
    for j, v in enumerate(r):
        c = tbl.cell(i, j); c.text = v; c.fill.solid(); c.fill.fore_color.rgb = rgb(hdr[j] if i == 0 else (PANEL if i % 2 else "0F1A2E")); c.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = c.text_frame.paragraphs[0]; p.font.size = Pt(17); p.font.bold = (i == 0 or j == 0); p.font.color.rgb = rgb(YEL if (j == 0 and i) else "FFFFFF"); p.font.name = FONT

# ================================================================== 29 DEMO
s = new_slide("Live application: all three recognisers at once", "DEMONSTRATION",
              notes="Run python app/app.py and open http://127.0.0.1:7860. Upload a clip or record from the microphone, tick the methods and optionally type a reference to see the WER. The table gives each prediction, its time and score. This is a real screenshot of our application on a synthetic 'go left' clip: the statistical model is forced to pick one single word, while Wav2Vec2 and the syntactic recogniser both output go left.")
pic(s, os.path.join(SS, "crop_results.png"), 0.5, 1.5, w=8.6, h=4.6)
for i, t_ in enumerate(["1  Upload or record audio", "2  Choose the methods", "3  Compare prediction, time, score, WER"]):
    chip(s, 9.4, 1.7 + i * 1.4, 3.5, 1.1, t_, BLUE2, 17)
text(s, 0.5, 6.3, 12.3, 0.6, "Real screenshot of the Gradio application (example: a SYNTHETIC joined “go left” clip).   Start it with:  python app/app.py", 15, MUTED, False, PP_ALIGN.CENTER, True)

s = new_slide("Live application: what is happening inside", "DEMONSTRATION",
              notes="Below the results table the application shows what each method sees: the waveform, the spectrogram and the MFCC features; the likelihood of each of the eight word models; the Wav2Vec2 token probabilities frame by frame; and the parse tree from the syntactic recogniser. These are real screenshots of the running application.")
pic(s, os.path.join(SS, "crop_plots.png"), 0.5, 1.5, w=9.2, h=5.0)
for i, t_ in enumerate(["Waveform · spectrogram · MFCC", "Statistical: word-model likelihoods", "Neural: CTC token probabilities", "Syntactic: parse tree"]):
    chip(s, 10.0, 1.6 + i * 1.2, 2.9, 0.95, t_, BLUE2, 15)
text(s, 0.5, 6.6, 12.3, 0.4, "Real screenshot of the running application.", 14, MUTED, False, PP_ALIGN.CENTER, True)

# ================================================================== 30 LIMITATIONS
s = new_slide("Honest limitations of this study", "REFLECTION",
              notes="Be upfront: samples are small; one run with one random seed, so no confidence intervals; sentence clips are synthetic joined recordings; the neural and syntactic systems use different pretrained networks so their comparison also reflects what those networks were trained on; and the grammar contains exactly the test words. Microphone recording in the app was not tested automatically, only file upload.")
bullets(s, 0.7, 1.6, 6.0, ["800 test clips, 20 LibriSpeech sentences – small samples", "Single run, one random seed, no confidence intervals", "Sentence clips are SYNTHETIC (joined real words)", "Different pretrained networks in the neural and syntactic systems", "Grammar contains exactly the test words"], 20, 12)
panel(s, 7.1, 1.6, 5.8, 4.6, BLUE)
text(s, 7.3, 1.7, 5.4, 0.5, "Future work", 22, YEL, True)
bullets(s, 7.3, 2.3, 5.4, ["Fine-tune Wav2Vec2 on command words", "CTC beam search with a language model", "Record real sentences", "Larger grammar, weighted decoding", "Test live microphone input more widely"], 18, 8)

# ================================================================== 31 CONCLUSION
s = new_slide("Conclusion: three ways to turn “STOP” into text", "CONCLUSION",
              notes=f"Summarise: statistical models learn word probabilities from MFCC features; neural models learn to write letters directly from audio; syntactic models recognise sounds and let a dictionary and grammar decide. On our closed eight-word task they scored {pc(ACC3,1)} (syntactic), {pc(ACC1,2)} (statistical) and {pc(ACC2,2)} (neural); on open English only the neural model works, at {pc(lib['wer'],2)} WER. The lesson is that prior knowledge helps on closed tasks while large pretrained models give flexibility.")
for i, (t_, c_, sub) in enumerate([("Statistical", BLUE2, f"{pc(ACC1,2)}\nsmall · fast · explainable"), ("Neural", "15803D", f"{pc(ACC2,2)} words · {pc(lib['wer'],2)} WER on sentences\nflexible · needs context"), ("Syntactic", "C2410C", f"{pc(ACC3,1)} closed-set\nvalid · rejects · explainable")]):
    box(s, 0.7 + i * 4.1, 1.7, 3.8, 2.3, t_ + "\n" + sub, c_, 28, line="FFFFFF", lw=1.5)
text(s, 0.7, 4.3, 12, 0.9, "Prior knowledge (vocabulary, grammar) helps on closed tasks; large pretrained models give flexibility.", 22, YEL, True, PP_ALIGN.CENTER)
text(s, 0.7, 5.4, 12, 1.5, "References: Rabiner 1989 (HMM) · Davis & Mermelstein 1980 (MFCC) · Baevski et al. 2020 (wav2vec 2.0) · Graves et al. 2006 (CTC) · Warden 2018 (Speech Commands) · Panayotov et al. 2015 (LibriSpeech) · Levenshtein 1966 · Bird et al. 2009 (NLTK)\nFull reference list: reports/ASR_Case_Study.pdf", 13, MUTED)

out = os.path.join(ROOT, "presentation", "ASR_CAT2_Visual_Presentation.pptx")
prs.save(out); print("saved", out, len(prs.slides), "slides")

# ------------------------------------------------------------------ speaker guide
with open(os.path.join(ROOT, "presentation", "Speaker_Guide.md"), "w", encoding="utf-8") as f:
    f.write("# Speaker guide - ASR_CAT2_Visual_Presentation.pptx\n\nWhat to say on each slide (about 1 minute per slide; skip slides 7-8 or 16 if short of time). The example word is **STOP** throughout.\n\n")
    f.write("> Numbers on the slides are real results from `results/`. The log-likelihood scores, CTC heatmap, phoneme string and edit distances for STOP are the **real outputs** for one correctly recognised test clip (`app/examples/real2__stop.wav`). Pure concept drawings (speaker/microphone, GMM+HMM concept, pre-emphasis) are labelled as concept.\n\n")
    for n_, t_, no in GUIDE:
        f.write(f"## Slide {n_} - {t_}\n{no}\n\n")
print("guide saved")
