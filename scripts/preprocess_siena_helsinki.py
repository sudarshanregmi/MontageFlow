"""Cut Siena Scalp EEG or Helsinki neonatal EEG recordings into 10 s windows (16-channel TCP bipolar
montage, 200 Hz).

Siena (Detti et al. 2020, PhysioNet siena-scalp-eeg 1.0.0): 14 adult epilepsy patients, referential EDF
at 512 Hz, seizures as clock times in Seizures-list-PNxx.txt. Helsinki (Stevenson et al. 2019, Zenodo
2547147): 79 neonates, referential EDF at 256 Hz, per-second seizure annotations by three experts.
Preprocessing follows scripts/preprocess_tuab.py: 0.3-75 Hz band-pass, 50 Hz notch, resampled to 200 Hz,
consecutive 10 s windows; bipolar channels are differences of the stored electrodes.

Label: 1 if more than half of the window is seizure (Siena: the annotated interval; Helsinki: at least two
of the three experts). Split by subject: Siena test = the three highest patient ids, Helsinki test = the
neonates whose id is divisible by 5; the rest is train. A Siena seizure that ends after its recording or
lasts over 10 min is an annotation error: the windows it overlaps are left out (listed in meta.json).
Writes <output-dir>/<split>/{X.npy, y.npy, meta.json}.

    python scripts/preprocess_siena_helsinki.py --dataset siena --input-dir /path/to/siena-scalp-eeg-database-1.0.0 --output-dir data/siena
    python scripts/preprocess_siena_helsinki.py --dataset helsinki --input-dir /path/to/helsinki --output-dir data/helsinki
"""
import argparse
import csv
import json
import os
import re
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
WINDOW, FS, MAINS, MAX_SEIZURE = 2000, 200.0, 50.0, 600.0
# file names in the Siena seizure lists that do not match the folder
SIENA_NAME_FIX = {"PN01.edf": "PN01-1.edf", "PNO6-1.edf": "PN06-1.edf", "PNO6-2.edf": "PN06-2.edf",
                  "PNO6-4.edf": "PN06-4.edf", "PN11-.edf": "PN11-1.edf"}


def base(name):
    """'EEG Fp1', 'EEG Fp1-Ref' -> TCP electrode name."""
    return name.upper().replace("EEG", "").replace(" ", "").split("-")[0].rstrip(".")


def clock(t):
    """'19.58.36', '21:51:02', '1 6.49.25', '15.43.53 (CLINICAL ONSET); ...' -> seconds. The first time is used."""
    h, m, s = (int(x) for x in re.search(r"(\d{1,2})[.:](\d{2})[.:](\d{2})", re.sub(r"\s", "", t)).groups())
    return h * 3600 + m * 60 + s


def siena_seizures(root):
    """{edf name: [(start s, end s) from the recording start]} from every Seizures-list file."""
    out = {}
    for lst in sorted(Path(root).glob("PN*/Seizures-list-*.txt")):
        f = reg = start = None
        for line in open(lst, errors="replace").read().replace("\r", "").splitlines():
            key, _, val = line.partition(":")
            key = key.strip().lower()
            if key == "file name":
                f = SIENA_NAME_FIX.get(val.strip(), val.strip())
                assert (lst.parent / f).exists(), (lst, f)
            elif key == "registration start time":
                reg = clock(val)
            elif key in ("seizure start time", "start time"):
                start = (clock(val) - reg) % 86400
            elif key in ("seizure end time", "end time"):
                out.setdefault(f, []).append((start, start + (clock(val) - reg - start) % 86400))
    return out


def helsinki_labels(root):
    """{neonate id: per-second seizure flag, at least two of the three experts}."""
    votes = []
    for k in "ABC":
        rows = list(csv.reader(open(f"{root}/annotations_2017_{k}.csv")))
        votes.append({int(i): np.array([float(r[j]) for r in rows[1:] if r[j].strip()]) for j, i in enumerate(rows[0])})
    out = {}
    for i in votes[0]:
        # expert A's columns for neonates 2 and 3 run past the recordings; cut at the shortest annotation
        n = min(len(v[i]) for v in votes)
        out[i] = sum(v[i][:n] for v in votes) >= 2
    return out


def subject(dataset, path):
    return Path(path).parent.name if dataset == "siena" else int(Path(path).stem[3:])   # PN05 / eeg12 -> 12


def files_and_split(dataset, root):
    if dataset == "siena":
        fs = sorted(str(p) for p in Path(root).glob("PN*/*.edf"))
        test = set(sorted({subject(dataset, f) for f in fs})[-3:])
    else:
        fs = sorted((str(p) for p in Path(root).glob("eeg*.edf")), key=lambda f: (subject(dataset, f), f))
        test = {subject(dataset, f) for f in fs if subject(dataset, f) % 5 == 0}
    return {"train": [f for f in fs if subject(dataset, f) not in test], "test": [f for f in fs if subject(dataset, f) in test]}


def work(job):
    dataset, path, seizures, persec = job
    raw = mne.io.read_raw_edf(path, preload=False)
    names = [base(n) for n in raw.ch_names]
    assert all(names.count(e) == 1 for e in ELECTRODES), f"{path}: missing or duplicated electrodes in {raw.ch_names}"
    raw.pick([raw.ch_names[names.index(e)] for e in ELECTRODES]).load_data()
    raw.filter(l_freq=0.3, h_freq=75.0)
    raw.notch_filter(MAINS)
    raw.resample(FS)
    E = raw.get_data(units="uV")                                            # (16, T), order of ELECTRODES
    n = E.shape[1] // WINDOW
    E = E[:, :n * WINDOW].reshape(len(ELECTRODES), n, WINDOW).transpose(1, 0, 2)
    x = np.stack([E[:, ELECTRODES.index(a)] - E[:, ELECTRODES.index(b)] for a, b in PAIRS], 1)
    if dataset == "siena":
        t0 = np.arange(n) * WINDOW / FS                                     # window starts, s
        frac, drop = np.zeros(n), np.zeros(n, bool)
        for s, e in seizures:
            ov = np.clip(np.minimum(t0 + WINDOW / FS, e) - np.maximum(t0, s), 0, None) / (WINDOW / FS)
            if e > raw.times[-1] + 1 or e - s > MAX_SEIZURE:
                drop |= ov > 0
            else:
                frac += ov
        keep, y = ~drop, (frac > 0.5).astype(np.int64)
    else:
        assert abs(len(persec) - raw.times[-1]) < 60, f"{path}: {len(persec)} s annotated, {raw.times[-1]:.0f} s recorded"
        sec = persec[: int(n * WINDOW / FS)].astype(float)
        sec = np.pad(sec, (0, int(n * WINDOW / FS) - len(sec)))
        keep, y = np.ones(n, bool), (sec.reshape(n, int(WINDOW / FS)).mean(1) > 0.5).astype(np.int64)
    return path, x[keep].astype(np.float32), y[keep], int((~keep).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["siena", "helsinki"], required=True)
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--num-workers", type=int, default=16)
    args = ap.parse_args()
    ds = args.dataset
    seizures = siena_seizures(args.input_dir) if ds == "siena" else {}
    labels = helsinki_labels(args.input_dir) if ds == "helsinki" else {}
    for name, fs in files_and_split(ds, args.input_dir).items():
        jobs = [(ds, f, seizures.get(Path(f).name, []), labels.get(subject(ds, f)) if ds == "helsinki" else None) for f in fs]
        with Pool(args.num_workers) as pool:
            res = [r for r in pool.map(work, jobs) if len(r[1])]
        X, y = np.concatenate([r[1] for r in res]), np.concatenate([r[2] for r in res])
        out = os.path.join(args.output_dir, name)
        os.makedirs(out, exist_ok=True)
        np.save(f"{out}/X.npy", X)
        np.save(f"{out}/y.npy", y)
        meta = {"N": len(y), "C": X.shape[1], "L": WINDOW, "units": "microvolts", "channels": [f"{a}-{b}" for a, b in PAIRS],
                "class_counts": np.bincount(y, minlength=2).tolist(), "files": len(res),
                "subjects": sorted({str(subject(ds, r[0])) for r in res}),
                "left_out_windows_annotation_errors": {Path(r[0]).name: r[3] for r in res if r[3]}}
        json.dump(meta, open(f"{out}/meta.json", "w"), indent=2)
        print(f"[{name}] N={meta['N']} class_counts={meta['class_counts']}", flush=True)


if __name__ == "__main__":
    main()
