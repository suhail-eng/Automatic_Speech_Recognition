"""Drive the running Gradio app with Playwright and save REAL screenshots into screenshots/ (used in report + slides)."""
import os, sys, time
from playwright.sync_api import sync_playwright
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
EX = os.path.join(ROOT, "app", "examples")
OUT = os.path.join(ROOT, "screenshots")
os.makedirs(OUT, exist_ok=True)
JOBS = [("app_synthetic_go_left", "synthetic_sentence__go_left.wav", "go left"),
        ("app_real_word_yes", "real1__yes.wav", "yes"),
        ("app_out_of_grammar", "synthetic_out_of_grammar__left_go.wav", "left go"),
        ("app_librispeech", [f for f in os.listdir(EX) if f.startswith("librispeech")][0],
         "i should not wonder if she could laugh about it with me now")]

with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1500, "height": 1000})
    for name, fn, ref in JOBS:
        pg.goto("http://127.0.0.1:7860")
        pg.wait_for_selector("text=Recognise speech")
        time.sleep(2)
        pg.screenshot(path=os.path.join(OUT, "app_home.png")) if name == JOBS[0][0] else None
        pg.set_input_files("input[type=file]", os.path.join(EX, fn))
        time.sleep(2)
        pg.get_by_placeholder("e.g. go left").fill(ref)
        pg.get_by_role("button", name="Recognise").click()
        pg.wait_for_selector("text=Comparison", timeout=180000)
        time.sleep(4)
        pg.screenshot(path=os.path.join(OUT, name + ".png"), full_page=True)
        print("saved", name)
    pg.goto("http://127.0.0.1:7860")
    pg.get_by_role("tab", name="Experiment results").click()
    time.sleep(3)
    pg.screenshot(path=os.path.join(OUT, "app_results_tab.png"), full_page=True)
    pg.get_by_role("tab", name="About").click()
    time.sleep(1)
    pg.screenshot(path=os.path.join(OUT, "app_about_tab.png"), full_page=True)
    b.close()
