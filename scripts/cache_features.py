"""Extract + cache MFCC features for every Speech Commands clip (data/features.pkl)."""
import os, sys, pickle, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import pandas as pd
from joblib import Parallel, delayed
from audio_processing import load_audio, SR
from statistical_asr import frontend
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA = os.path.join(ROOT, "data")
def f(p): return frontend(load_audio(os.path.join(DATA, p)))
if __name__ == "__main__":
    df = pd.read_csv(os.path.join(DATA, "manifest.csv"))
    t=time.time()
    feats = Parallel(n_jobs=-1)(delayed(f)(p) for p in df.path)
    pickle.dump(dict(zip(df.path, feats)), open(os.path.join(DATA, "features.pkl"), "wb"))
    print(len(feats), "clips in", round(time.time()-t,1), "s")
