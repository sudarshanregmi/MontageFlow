"""Cut CHB-MIT EDF recordings into 10 s windows (16-channel TCP bipolar montage, 200 Hz).

CHB-MIT is stored as bipolar channels; 16 of them are the TCP chains under the newer electrode names
(T7/T8/P7/P8 for T3/T4/T5/T6). Filters and window selection follow scripts/preprocess_tusz.py (seizure
windows plus sampled background windows), with 100 background windows per file. Split by patient:
chb01-19 train, chb20-21 val, chb22-23 test. Writes <output-dir>/<split>/{X.npy, y.npy, meta.json}.

    python scripts/preprocess_chbmit.py --input-dir /path/to/chbmit/1.0.0 --output-dir data/chbmit
"""
import argparse
import json
import os
import re
import sys
import zlib
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
import mne
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from montageflow.montage import CHANNELS  # noqa: E402
from preprocess_tusz import mask_from_events, sample_background, windows_from_mask  # noqa: E402

mne.set_log_level("ERROR")
RENAME = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
NAMES = [f"{RENAME.get(a.upper(), a.upper())}-{RENAME.get(b.upper(), b.upper())}" for a, b in CHANNELS]
WINDOW, BACKGROUND = 2000, 100
# the seizure list and the case summary disagree on these two files: both are left out
AMBIGUOUS = {"chb07/chb07_18.edf", "chb07/chb07_19.edf"}


def split(case):
    n = int(case[3:])
    return "train" if n <= 19 else "val" if n <= 21 else "test" if n <= 23 else None


def seizures(summary):
    """{edf name: [(start, end, 'seiz')]} from a chbNN-summary.txt."""
    out, name, start = {}, None, None
    for line in open(summary, errors="ignore"):
        if line.startswith("File Name:"):
            name = line.split(":")[1].strip()
            out[name] = []
        elif re.match(r"Seizure( \d+)? Start Time", line):
            start = float(re.search(r"(\d+) seconds", line).group(1))
        elif re.match(r"Seizure( \d+)? End Time", line):
            out[name].append((start, float(re.search(r"(\d+) seconds", line).group(1)), "seiz"))
    return out


def work(job):
    path, events = job
    raw = mne.io.read_raw_edf(path, preload=True)
    names = [c if c in raw.ch_names else f"{c}-0" for c in NAMES]      # duplicated channels get -0, -1
    if not set(names) <= set(raw.ch_names):
        return path, None, None
    raw.pick(names)
    raw.resample(200)
    raw.filter(l_freq=0.3, h_freq=75.0)
    raw.notch_filter(60.0)
    data = raw.get_data(units="uV")
    x = data[[raw.ch_names.index(n) for n in names]]
    mask = mask_from_events(events, raw.times, target_label="seiz")
    np.random.seed(zlib.crc32(Path(path).stem.encode()))
    seiz, bg = windows_from_mask(mask, WINDOW), sample_background(mask, WINDOW, BACKGROUND)
    win = [x[:, s:e] for s, e in seiz + bg]
    return path, np.stack(win).astype(np.float32), np.array([1] * len(seiz) + [0] * len(bg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True, help="CHB-MIT 1.0.0 (contains RECORDS and chbNN/)")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--num-workers", type=int, default=24)
    args = ap.parse_args()
    root = args.input_dir
    records = [r.strip() for r in open(f"{root}/RECORDS") if r.strip()]
    with_seiz = {r.strip() for r in open(f"{root}/RECORDS-WITH-SEIZURES") if r.strip()}
    jobs = []
    for case in sorted({r.split("/")[0] for r in records}):
        if split(case) is None:
            continue
        table = seizures(f"{root}/{case}/{case}-summary.txt")
        for r in sorted(x for x in records if x.startswith(case + "/") and x not in AMBIGUOUS):
            events = table.get(r.split("/")[1], [])
            assert bool(events) == (r in with_seiz), f"{r}: summary and RECORDS-WITH-SEIZURES disagree"
            jobs.append((f"{root}/{r}", events))
    print(f"{len(jobs)} EDF files, {sum(bool(e) for _, e in jobs)} with seizures", flush=True)

    parts, skipped = defaultdict(list), []
    with Pool(args.num_workers) as pool:
        for path, X, y in pool.imap_unordered(work, jobs):
            if X is None:
                skipped.append(Path(path).stem)
            else:
                parts[split(Path(path).parent.name)].append((Path(path).stem, X, y))
    print(f"skipped {len(skipped)} files without the 16 chains: {sorted(skipped)}", flush=True)
    for name, rows in parts.items():
        rows.sort(key=lambda r: r[0])
        X, y = np.concatenate([r[1] for r in rows]), np.concatenate([r[2] for r in rows]).astype(np.int64)
        out = os.path.join(args.output_dir, name)
        os.makedirs(out, exist_ok=True)
        np.save(f"{out}/X.npy", X)
        np.save(f"{out}/y.npy", y)
        meta = {"N": len(y), "C": X.shape[1], "L": X.shape[2], "units": "microvolts", "channels": NAMES,
                "class_counts": np.bincount(y).tolist(), "files": len(rows)}
        json.dump(meta, open(f"{out}/meta.json", "w"), indent=2)
        print(f"[{name}] {meta}", flush=True)


if __name__ == "__main__":
    main()
