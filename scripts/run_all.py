"""Re-run the whole project pipeline (data -> features -> 3 stages -> summary -> report/slides). ~25 minutes on CPU."""
import subprocess, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STEPS = [os.path.join(ROOT, "src", "data_prep.py"), "cache_features.py", "stage1_statistical.py", "stage2_neural.py", "stage3_syntactic.py",
         "stage4_summary.py", "make_diagrams.py", "build_notebooks.py", "build_report.py", "build_pptx.py"]
env = dict(os.environ, PYTHONUTF8="1")
for s in STEPS:
    path = s if os.path.isabs(s) else os.path.join(HERE, s)
    print(">>>", os.path.basename(path), flush=True)
    subprocess.run([sys.executable, path], check=True, env=env, cwd=ROOT)
print("all done")
