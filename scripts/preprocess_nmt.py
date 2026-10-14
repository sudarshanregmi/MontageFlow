"""Cut NMT Scalp EEG recordings into 10 s windows (16-channel TCP bipolar montage, 200 Hz).

NMT (Khan et al. 2022, Zenodo 10909103) is released at 200 Hz, average-referenced, with normal/abnormal
labels and an official train/eval split. Preprocessing follows scripts/preprocess_tuab.py: 0.3-75 Hz
band-pass, a 50 Hz notch (the local mains frequency), consecutive 10 s windows, the last 20% of each
class's sorted train recordings as val, eval as test. Bipolar channels are differences of the stored
electrodes. The stored values are about 100x below clinical EEG amplitudes, so one global gain of 100
brings them to a microvolt-like scale. Labels come from Labels.csv; train recordings whose folder
disagrees with it are left out. Writes <output-dir>/<split>/{X.npy, y.npy, meta.json}.

    python scripts/preprocess_nmt.py --input-dir /path/to/nmt_scalp_eeg_dataset --output-dir data/nmt
"""
import argparse
import csv
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
import mne
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from montageflow.montage import CHANNELS  # noqa: E402

mne.set_log_level("ERROR")
PAIRS = [(a.upper(), b.upper()) for a, b in CHANNELS]
ELECTRODES = sorted({e for pair in PAIRS for e in pair})
NEW_NAMES = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}
WINDOW, FS, MAINS, VAL_RATIO, GAIN = 2000, 200.0, 50.0, 0.2, 100.0


def base(name):
    """'EEG FP1-REF', 'Fp1', 'EEG T7-AVG' -> TCP electrode name."""
    b = name.upper().replace("EEG", "").replace(" ", "").split("-")[0]
    return NEW_NAMES.get(b, b)


def label_and_split(path):
    """Class and official split from the folder names: .../{normal,abnormal}/.../{train,eval}/..."""
    parts = [p.lower() for p in Path(path).parts]
    cls = [c for c in ("abnormal", "normal") if c in parts]
    split = [s for s in ("train", "eval") if s in parts]
    assert len(cls) == 1 and len(split) == 1, f"cannot read class/split from {path}"
    return int(cls[0] == "abnormal"), split[0]


def n_windows(path):
    raw = mne.io.read_raw_edf(path, preload=False)
    assert raw.info["sfreq"] == FS, f"{path}: {raw.info['sfreq']} Hz"
    missing = set(ELECTRODES) - {base(n) for n in raw.ch_names}
    assert not missing, f"{path}: no {sorted(missing)}"
    return path, int(raw.n_times) // WINDOW


def work(path):
    raw = mne.io.read_raw_edf(path, preload=True)
    raw.filter(l_freq=0.3, h_freq=75.0)
    raw.notch_filter(MAINS)
    s = raw.get_data(units="uV") * GAIN
    names = [base(n) for n in raw.ch_names]
    n = s.shape[1] // WINDOW
    E = {e: s[names.index(e), :n * WINDOW].reshape(n, WINDOW) for e in ELECTRODES}
    return path, np.stack([E[a] - E[b] for a, b in PAIRS], 1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True, help="NMT root (contains Labels.csv)")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--num-workers", type=int, default=24)
    args = ap.parse_args()
    root = args.input_dir
    labels = {r["recordname"]: r for r in csv.DictReader(open(f"{root}/Labels.csv"))}
    files = sorted(str(p) for p in Path(root).rglob("*") if p.suffix.lower() == ".edf" and not p.name.startswith("._"))
    agree = lambda f: label_and_split(f) == (int(labels[Path(f).name]["label"] == "abnormal"), labels[Path(f).name]["loc"])
    dropped = sorted(Path(f).name for f in files if not agree(f))
    files = [f for f in files if agree(f)]
    print(f"{len(files)} EDF files; left out {len(dropped)} whose folder disagrees with Labels.csv", flush=True)
    with Pool(args.num_workers) as pool:
        count = dict(pool.map(n_windows, files))

    rows = {"train": [], "val": [], "test": []}
    for cls in (0, 1):
        train = sorted(f for f in files if label_and_split(f) == (cls, "train"))
        cut = int(len(train) * (1.0 - VAL_RATIO))
        rows["train"] += train[:cut]
        rows["val"] += train[cut:]
        rows["test"] += sorted(f for f in files if label_and_split(f) == (cls, "eval"))

    for split, fs in rows.items():
        fs = [f for f in fs if count[f] > 0]
        offset, N = {}, 0
        for f in fs:
            offset[f], N = N, N + count[f]
        out = os.path.join(args.output_dir, split)
        os.makedirs(out, exist_ok=True)
        X = np.lib.format.open_memmap(f"{out}/X.npy", mode="w+", dtype=np.float32, shape=(N, len(PAIRS), WINDOW))
        y = np.zeros(N, np.int64)
        with Pool(args.num_workers) as pool:
            for f, x in pool.imap_unordered(work, fs):
                assert len(x) == count[f], f
                X[offset[f]:offset[f] + len(x)] = x
                y[offset[f]:offset[f] + len(x)] = label_and_split(f)[0]
        X.flush()
        np.save(f"{out}/y.npy", y)
        meta = {"N": N, "C": len(PAIRS), "L": WINDOW, "units": "microvolts", "channels": [f"{a}-{b}" for a, b in PAIRS],
                "class_counts": np.bincount(y, minlength=2).tolist(), "files": len(fs), "gain": GAIN,
                "left_out_label_conflicts": dropped}
        json.dump(meta, open(f"{out}/meta.json", "w"), indent=2)
        print(f"[{split}] N={N} files={len(fs)} class_counts={meta['class_counts']}", flush=True)


if __name__ == "__main__":
    main()
