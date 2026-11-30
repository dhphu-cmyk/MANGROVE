"""Import spectra directly from Bruker FIDs (25/11/2026): ¹³C 1D, ¹H 1D (reference only), HSQC/HMQC, HMBC.

Spectrum processing lives in `fid_processing.py`, adapted from the spectrum-lookup app of the authors (original md5 71309c72e67fe8a861cb6adab651ebf5,
version 11/11/2026, checked against real spectra: TopSpin 1r, curated HSQC/HMBC tables of TDM62, TDH15, 110TU). To change the algorithm, edit it
in the spectrum-lookup app, rerun the two evaluation scripts there, then copy it here.

This module only: (1) collects files from a folder on disk (path) or from files uploaded by the browser; (2) calls fid_processing;
(3) trims the result for the browser UI (drops 2D images, reduces the number of 1D spectrum columns) and maps solvent names to this tool's selector values.
"""
import os
from pathlib import Path

from . import fid_processing as X

FIDError = X.FIDError
MAX_DEPTH = 6          # folder depth when reading by path (sample/experiment/pdata/1/procs is 3)
MAX_DIRS = 4000   # maximum number of folders scanned (guards against pointing at a whole drive)
COLUMNS_1D = 3000           # number of (min, max) columns of the 1D spectrum sent to the UI
# fid_processing solvent name -> value of the solvent selector in index.html (also the string passed to PRISM)
SOLVENT_UI = {"CDCl3": "CDCl3", "DMSO": "DMSO-d6", "CD3OD": "CD3OD", "acetone": "Acetone-d6", "C5D5N": "pyridine-d5",
         "D2O": "D2O", "C6D6": "C6D6", "CD3CN": "CD3CN", "CD2Cl2": "CD2Cl2"}


def read_path(p):
    """Read fid/ser/acqus/acqu2s/procs/proc2s/1r/title under folder p (one sample, one experiment, or a folder holding several samples)."""
    p = (p or "").strip().strip('"').strip("'").strip()
    if not p:
        raise FIDError("No folder path entered.")
    root = Path(os.path.expandvars(os.path.expanduser(p)))
    if root.is_file():
        if root.suffix.lower() == ".zip":
            return X.from_zip(root.read_bytes()), root.stem
        root = root.parent                       # pointing at an fid/acqus file: use the experiment folder
    if not root.is_dir():
        raise FIDError(f"Folder not found: {root}")
    entries, total_bytes, n_dirs = [], 0, 0
    parent_dir = root.parent
    for r, dirs, fs in os.walk(root):
        n_dirs += 1
        if n_dirs > MAX_DIRS:
            raise FIDError(f"Folder too large (> {MAX_DIRS} subfolders). Select the folder of a single sample.")
        rel = Path(r).relative_to(root)
        if len(rel.parts) >= MAX_DEPTH:
            dirs[:] = []
        # within pdata only pdata/1 is needed (fid_processing reads procs/1r/proc2s only from pdata/1)
        if rel.parts and rel.parts[-1] == "pdata":
            dirs[:] = [d for d in dirs if d == "1"]
        dirs.sort()
        for f in fs:
            if f not in X.NEEDED_FILES:
                continue
            fp = Path(r) / f
            total_bytes += fp.stat().st_size
            if total_bytes > X.LIMITS["byte"] or len(entries) >= X.LIMITS["fileset"]:
                raise FIDError("Too much data (limit: 400 MB of files to read). Select the folder of a single sample.")
            entries.append((str(fp.relative_to(parent_dir)).replace("\\", "/"), fp.read_bytes()))
    return entries, root.name


def _compact_spectrum(spectrum):
    """Bin 1D spectrum columns (y alternating min, max) down to COT_1D columns."""
    y = spectrum["y"]
    n = len(y) // 2
    if n <= COLUMNS_1D:
        return spectrum
    k = -(-n // COLUMNS_1D)
    mn, mx = y[0::2], y[1::2]
    out = []
    for i in range(0, n, k):
        out += [min(mn[i:i + k]), max(mx[i:i + k])]
    return dict(x=spectrum["x"], y=out)


def _sample_dir(label):
    return label.rsplit("/", 1)[0] if "/" in label else label


def summarize(result):
    """fid_processing result -> compact form for the UI; grouped by sample (parent folder of the experiment)."""
    samples = {}
    for t in result["experiments"]:
        common = dict(label=t["label"], exp_no=t["label"].rsplit("/", 1)[-1], solvent=SOLVENT_UI.get(t["solvent"], ""),
                     solvent_raw=t.get("solvent_raw", ""), mhz=t["mhz"], pulse_program=t["pulse_program"], ns=t["ns"],
                     title_line=t.get("title_line", ""), calibration=t["calibration"], warnings=t["warnings"], seconds=t["seconds"])
        if t.get("spec_kind") == "2D":
            common.update(spec_kind=t["exp_type"], ref_shift=t["ref_shift"],
                         peaks=[dict(h=p["h"], c=p["c"], sn=p["sn"], flag=p["flag"], selected=p["selected"]) for p in t["peaks"]])
        else:
            algos = []
            for k in t["algorithms"]:
                peaks = []
                for p in k["peaks"]:
                    q = dict(d=p["d"], sn=p.get("sn"), flag=p.get("flag", ""), selected=p["selected"])
                    if t["nuc"] == "1H":
                        q.update(mult=p.get("mult", ""), nH=p.get("nH"))
                    peaks.append(q)
                algos.append(dict(algo=k["algo"], label=k["label"], description=k["description"], phase=k.get("phase"), note=k.get("note", ""),
                               metrics=k["metrics"], peaks=peaks, spectrum=_compact_spectrum(k["spectrum"])))
            common.update(spec_kind=t["nuc"], suggested=t["suggested"], ref_shift=t["ref_shift"], algorithms=algos)
        samples.setdefault(_sample_dir(t["label"]), []).append(common)
    ordering = {"13C": 0, "HSQC": 1, "HMBC": 2, "1H": 3}
    for v in samples.values():
        v.sort(key=lambda t: ordering.get(t["spec_kind"], 9))
    return dict(samples=[dict(label=k, experiments=v) for k, v in samples.items()], skipped=result["skipped"])


def process_request(d):
    """d: {"duong_dan": "..."} or {"zip": base64} / {"tep": [{"p", "b"}]}, as in the spectrum-lookup app."""
    if (d.get("path") or "").strip():
        entries, label = read_path(d["path"])
        result = X.process(entries)
    else:
        result = X.from_request(d)
        label = ""
    out = summarize(result)
    out["root"] = label
    return out
