"""Process 1D Bruker FIDs (¹H, ¹³C) into δ lists for database lookup (23/10/2026).

The user supplies a Bruker experiment folder (fid + acqus; optionally pdata/1/procs, 1r) or a .zip file. Each spectrum is processed
with several independent algorithms; the UI shows the spectrum and peak list of each algorithm so the user can pick one.

Common part (distilled from FID processing with nmrglue 4–12/10/2026: batch 110TU, Taxus, TDH15/TDM62):
  raw FID; circular shift by the integer part of the digital-filter group delay (GRPDLY), fractional part corrected by a linear phase; exponential multiplication
  (¹H 0,3 Hz, ¹³C 1 Hz); zero filling to ≥ 2×; Fourier transform; ppm axis from SF (pdata/1/procs) or BF1.
Phasing algorithms (each algorithm yields one spectrum):
  A  ACME: minimizes the entropy of the derivative of the real part + a negative-intensity penalty (Chen et al., J. Magn. Reson. 2002, 158, 164);
     water and solvent regions are excluded from the objective (a large water signal skews ACME by ~10°, TDH15).
  D  (¹³C only) ACME with the negative penalty relative to a piecewise baseline instead of the whole-spectrum median.
  B  Peak-based phasing: at the magnitude maximum of a Lorentzian line the dispersive part is 0, so the phase angle there is the phase error; scan p1
     so the angles are most coherent, then robust linear regression (Taxus ¹³C, where ACME fails; δp1 for ¹³C can reach −150°).
  C  Absolute value |S|: no phasing needed; broader line bases but correct peak positions.
  T  TopSpin-processed spectrum (pdata/1/1r), only when present: phase/baseline set by the operator, for comparison.
Then a common pipeline: baseline subtraction (asymmetric least squares on a decimated spectrum), noise estimation, δ referencing to the
solvent line pattern (or TMS), peak picking (¹³C: local maxima ≥ 3,5 S/N, preselected from 5; ¹H: lines grouped into multiplets
by spacing and symmetry, center taken, H count estimated), flagging of solvent, water, TMS, ¹³C satellites.
python fid_processing.py EXPERIMENT_FOLDER [...]   (prints a summary per algorithm, for testing)
"""
import base64, io, math, os, re, sys, tempfile, time, zipfile, zlib
import numpy as np

NEEDED_FILES = {"fid", "acqus", "procs", "1r", "title", "ser", "acqu2s", "proc2s"}   # ser/acqu2s/proc2s: HSQC, HMBC (11/11/2026)
LIMITS = dict(fileset=600, byte=400 * 2**20, experiments=16)
LB = {"1H": 0.3, "13C": 1.0}
ZF_MAX = 2**17
BIN = {"1H": 24000, "13C": 16000}  # number of (min/max) columns sent to the spectrum-plotting UI: ¹H ~0,3 Hz/column at 500 MHz
REGIONS = {"1H": (13.5, -1.0), "13C": (235.0, -10.0)}   # ppm range sent to the UI
B_FIT = (20, 8, 10)               # algorithm B: residual angle (°), minimum number of peaks fitting the phase line, minimum number of narrow peaks
# (measured 23/10/2026 on 44 spectra with 1r: all failed B cases had only 6–8 usable peaks; the fit ratio did not separate good/bad cases)

# solvent: residual δH (number of lines, J H–D Hz), water δH, δC values (center, number of lines, J C–D Hz); ui = name in the solvent selector
SOLVENTS = {
    "CDCl3": dict(h=[(7.26, 1, 0.0)], water=1.56, c=[(77.16, 3, 32.0)], ui="CDCl3"),
    "DMSO": dict(h=[(2.50, 5, 1.9)], water=3.33, c=[(39.52, 7, 21.0)], ui="DMSO-d6"),
    "CD3OD": dict(h=[(3.31, 5, 1.7)], water=4.87, c=[(49.00, 7, 21.4)], ui="CD3OD"),
    "acetone": dict(h=[(2.05, 5, 2.2)], water=2.84, c=[(29.84, 7, 19.4), (206.26, 1, 0.0)], ui="acetone-d6"),
    "C6D6": dict(h=[(7.16, 1, 0.0)], water=0.40, c=[(128.06, 3, 24.3)], ui="C6D6"),
    "D2O": dict(h=[(4.79, 1, 0.0)], water=None, c=[], ui="D2O"),
    "C5D5N": dict(h=[(8.74, 1, 0.0), (7.58, 1, 0.0), (7.22, 1, 0.0)], water=4.96,
                  c=[(150.35, 3, 27.5), (135.91, 3, 24.5), (123.87, 3, 25.0)], ui="C5D5N"),
    "CD3CN": dict(h=[(1.94, 5, 2.5)], water=2.13, c=[(1.32, 7, 21.0), (118.26, 1, 0.0)], ui="CD3CN"),
    "CD2Cl2": dict(h=[(5.32, 3, 1.0)], water=1.52, c=[(53.84, 5, 27.2)], ui=""),
}
# common impurities (Fulmer et al., Organometallics 2010, 29, 2176): annotated only, not removed automatically
IMPURITIES_1H = {"CDCl3": [(1.26, "grease/hexane"), (0.86, "grease/hexane"), (2.17, "acetone"), (2.05, "EtOAc"), (4.12, "EtOAc"),
                    (5.30, "CH2Cl2"), (3.49, "MeOH")],
          "DMSO": [(2.09, "acetone"), (1.99, "EtOAc"), (4.03, "EtOAc"), (5.76, "CH2Cl2"), (3.16, "MeOH")],
          "acetone": [(1.97, "EtOAc"), (4.05, "EtOAc"), (5.63, "CH2Cl2"), (3.31, "MeOH")],
          "CD3OD": [(2.15, "acetone"), (2.01, "EtOAc"), (4.09, "EtOAc"), (5.49, "CH2Cl2")]}
ALGORITHMS = {
    "A": ("ACME", "Automatic phasing by derivative-entropy minimization (Chen 2002), excluding water/solvent regions."),
    "D": ("ACME, local baseline", "Like A, but negative intensity is compared with a piecewise baseline; suited to dilute ¹³C samples with a dominant solvent line."),
    "B": ("Peak-based phasing", "Phase angle measured at the maximum of each strong peak, robust linear regression against position."),
    "C": ("Absolute value", "|S| spectrum, no phasing; correct peak positions, broader line bases."),
    "T": ("TopSpin 1r", "Spectrum processed by the operator in TopSpin (pdata/1/1r), for comparison."),
}


class FIDError(Exception):
    pass


# --------------------------------------------------------------------------- collect files
def from_zip(b):
    """Read the required files from a .zip file (limits on file count and uncompressed size)."""
    try:
        z = zipfile.ZipFile(io.BytesIO(b))
    except zipfile.BadZipFile:
        raise FIDError("The .zip file is corrupt or not a .zip.")
    out, n_total = [], 0
    for zi in z.infolist():
        label = zi.filename.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        if zi.is_dir() or label not in NEEDED_FILES:
            continue
        with z.open(zi) as f:
            d = f.read(LIMITS["byte"] - n_total + 1)
        n_total += len(d)
        if n_total > LIMITS["byte"] or len(out) >= LIMITS["fileset"]:
            raise FIDError("The .zip file is too large (limit: 400 MB of files to read).")
        out.append((zi.filename, d))
    return out


def group_files(entries):
    """ds: [(relative path, bytes)] -> {experiment folder: {"fid", "acqus", "procs", "1r", "title"}}."""
    exp_files = {}
    for p, b in entries:
        parts = [x for x in str(p).replace("\\", "/").split("/") if x]
        if not parts:
            continue
        label = parts[-1]
        if label in ("fid", "acqus", "ser", "acqu2s"):
            exp_files.setdefault("/".join(parts[:-1]), {})[label] = b
        elif label in ("procs", "1r", "title", "proc2s") and len(parts) >= 3 and parts[-3] == "pdata" and parts[-2] == "1":
            exp_files.setdefault("/".join(parts[:-3]), {})[label] = b
    return {k: v for k, v in sorted(exp_files.items()) if ("fid" in v or ("ser" in v and "acqu2s" in v)) and "acqus" in v}


def read_dir(root):
    """Read the required files under a folder on disk (used when testing from the command line)."""
    entries = []
    for r, _, fs in os.walk(root):
        for f in fs:
            if f in NEEDED_FILES:
                p = os.path.join(r, f)
                with open(p, "rb") as fh:
                    entries.append((os.path.relpath(p, os.path.dirname(root.rstrip("/\\"))), fh.read()))
    return entries


def _normalize_solvent(s):
    s = (s or "").lower().replace("-", "").replace("_", "")
    for k, keys in (("CD3CN", ("cd3cn", "acn", "nitril")), ("CD2Cl2", ("cd2cl2", "dcm", "methylenechlor")),
                    ("CDCl3", ("cdcl3", "chloroform", "chcl3")), ("DMSO", ("dmso",)),
                    ("CD3OD", ("cd3od", "meod", "methanol", "mod")), ("acetone", ("acet",)),
                    ("C6D6", ("c6d6", "benz")), ("C5D5N", ("pyr", "c5d5n")), ("D2O", ("d2o", "h2o"))):
        if any(x in s for x in keys):
            return k
    return ""


def _jcamp_str(v):
    return str(v).strip().strip("<>").strip() if v is not None else ""


# --------------------------------------------------------------------------- Fourier transform, phase, baseline, noise
def _grpdly(a):
    g = float(a.get("GRPDLY", -1) or -1)
    if g > 0:
        return g
    try:
        from nmrglue.fileio.bruker import bruker_dsp_table
        return float(bruker_dsp_table[int(a["DSPFVS"])][int(a["DECIM"])])
    except Exception:
        return 0.0


def _ft(fid, sw, grp, lb):
    """Complex spectrum and Hz axis (offset from the transmitter frequency), both in descending ppm order."""
    n = len(fid)
    k = int(round(grp))
    f = np.roll(fid, -k)
    if k:
        f[n - k:] = 0                                      # points before the signal (digital filter) shifted to the end: drop them
    f = f * np.exp(-math.pi * lb * np.arange(n) / sw)
    f[0] *= 0.5
    nz = min(ZF_MAX, 1 << int(math.ceil(math.log2(2 * n))))
    z = np.zeros(nz, complex)
    z[:min(n, nz)] = f[:nz]
    hz = np.fft.fftshift(np.fft.fftfreq(nz, 1 / sw))
    S = np.fft.fftshift(np.fft.fft(z)) * np.exp(2j * math.pi * hz * (grp - k) / sw)
    return hz[::-1].copy(), S[::-1].copy()


def _X(n):
    return np.arange(n) / n - 0.5                          # relative position; the first-order phase pivots around the spectrum center


def _phase(S, p0, p1):
    return S * np.exp(1j * np.deg2rad(p0 + p1 * _X(len(S))))


def _als(y, lam, p, nit=15):
    """Asymmetric least-squares baseline (Eilers & Boelens 2005), solving a pentadiagonal system."""
    from scipy.linalg import solve_banded
    m = len(y)
    d0 = np.full(m, 6.0)
    d0[[0, -1]], d0[[1, -2]] = 1, 5
    d1 = np.full(m - 1, -4.0)
    d1[[0, -1]] = -2
    w = np.ones(m)
    z = y
    for _ in range(nit):
        ab = np.zeros((5, m))
        ab[0, 2:] = lam
        ab[1, 1:] = lam * d1
        ab[2] = lam * d0 + w
        ab[3, :-1] = lam * d1
        ab[4, :-2] = lam
        z = solve_banded((2, 2), ab, w * y)
        w2 = np.where(y > z, p, 1 - p)
        if np.array_equal(w2, w):
            break
        w = w2
    return z


def _baseline(y, lam=3e6, p=0.02, nb=4096):
    """Smooth baseline: ALS on the block-binned spectrum (block medians), then interpolated back to full resolution."""
    n = len(y)
    b = max(1, n // nb)
    yb = np.median(y[: n // b * b].reshape(-1, b), axis=1)
    z = _als(yb, lam, p)
    return np.interp(np.arange(n), np.arange(len(z)) * b + (b - 1) / 2, z)


def _noise(y):
    """(center, standard deviation) of the noise: iteratively removes points containing signal."""
    mu, s = float(np.median(y)), float(np.std(y))
    for _ in range(12):
        m = np.abs(y - mu) < 3.5 * s
        mu2, s2 = float(np.mean(y[m])), float(np.std(y[m]))
        if abs(s2 - s) < 1e-3 * s:
            break
        mu, s = mu2, s2
    return mu, max(s, 1e-12)


def _phase_mask(ppm, nuc, solvent_key, extra_ranges=()):
    """Mask that is True in regions used for phasing (excludes solvent, water, spectrum edges)."""
    m = np.ones(len(ppm), bool)
    k = len(ppm) // 50
    m[:k] = m[-k:] = False
    d = SOLVENTS.get(solvent_key)
    if d:
        if nuc == "1H":
            for c, _, _ in d["h"]:
                m &= np.abs(ppm - c) > 0.12
            if d["water"] is not None:
                m &= np.abs(ppm - d["water"]) > 0.35
        else:
            for c, n, _ in d["c"]:
                m &= np.abs(ppm - c) > (2.5 if n > 1 else 1.0)
    for lo, hi in extra_ranges:
        m &= ~((ppm >= lo) & (ppm <= hi))
    return m


def _acme(S, m, local_bg=False):
    """(p0, p1) in degrees, by ACME. Coarse scan on the block-binned spectrum, then Nelder-Mead on the full spectrum (wide simplex)."""
    from scipy.optimize import minimize
    X = _X(len(S))

    def score(q, Sm, x):
        R = (Sm * np.exp(1j * np.deg2rad(q[0] + q[1] * x))).real
        R = R / (np.abs(R).max() or 1)
        h = np.abs(np.diff(R))
        h = h / (h.sum() or 1)
        h = h[h > 0]
        # penalize negatives relative to the baseline level, not to 0: an offset baseline skews the phase (panduratin A ¹H p1 −89°). ¹³C: local baseline (median
        # of blocks ~1/256 of the width) because ACME rotates the very broad tail of a dominant solvent line (S7-DMSO, dilute sample) into a positive
        # hump instead of phasing the narrow peaks. ¹H: whole-spectrum median (signal-dense spectra push block medians up, which broke
        # 12/21 DMSO crude-extract spectra in the 23/10/2026 test)
        if local_bg:
            b = max(8, len(R) // 256)
            nb = len(R) // b
            R = R[: nb * b] - np.repeat(np.median(R[: nb * b].reshape(nb, b), axis=1), b)
        else:
            R = R - np.median(R)
        return float(-np.sum(h * np.log(h)) + 1000.0 * np.sum(R[R < 0] ** 2))

    Sm, x = S[m], X[m]

    def bin_blocks(n):
        b = max(1, len(Sm) // n)
        return Sm[: len(Sm) // b * b].reshape(-1, b).sum(1), x[: len(x) // b * b].reshape(-1, b).mean(1)

    Sb, xb = bin_blocks(16384)
    grid = [(score((p0, p1), Sb, xb), p0, p1) for p0 in range(0, 360, 20) for p1 in range(-360, 361, 30)]
    grid.sort()
    S2, x2 = bin_blocks(32768)                                    # search on the block-binned spectrum (phase is nearly constant within a block)
    best = None
    for _, p0, p1 in grid[:4]:
        r = minimize(score, x0=[p0, p1], args=(S2, x2), method="Nelder-Mead",
                     options={"initial_simplex": [[p0, p1], [p0 + 40, p1], [p0, p1 + 40]],
                              "xatol": 0.1, "fatol": 1e-6, "maxiter": 1500})
        if best is None or r.fun < best.fun:
            best = r
    p0, p1 = best.x                                        # short refinement on the full spectrum
    r = minimize(score, x0=[p0, p1], args=(Sm, x), method="Nelder-Mead",
                 options={"initial_simplex": [[p0, p1], [p0 + 3, p1], [p0, p1 + 3]], "xatol": 0.05, "fatol": 1e-6, "maxiter": 300})
    return float(r.x[0] % 360), float(r.x[1])


def _phase_from_peaks(S, m, nuc, sf, sw_hz):
    """(p0, p1) in degrees, from the phase angles at the magnitude maxima of strong, isolated peaks."""
    from scipy.signal import find_peaks
    M = np.abs(S)
    Mb = M - _baseline(M)
    mu, s = _noise(Mb)
    hz_pt = sw_hz / len(S)
    idx, pr = find_peaks(np.where(m, Mb, 0.0), height=mu + 10 * s, prominence=10 * s, distance=max(1, int(1.0 / hz_pt)))
    # use only narrow, clearly protruding peaks (≥ 50 % of height): broad peaks on a baseline hump or overlapping peaks give biased phase angles (110TU crude extracts)
    keep = pr["prominences"] >= 0.5 * (Mb[idx] - mu)
    idx = idx[keep]
    if len(idx) == 0:
        raise FIDError("no narrow, isolated peaks for peak-based phasing")
    hw = np.empty(len(idx), int)
    for j, i in enumerate(idx):
        half = (Mb[i] + mu) / 2
        lo = i
        while lo > 0 and Mb[lo] > half and i - lo < 2000:
            lo -= 1
        hi = i
        while hi < len(M) - 1 and Mb[hi] > half and hi - i < 2000:
            hi += 1
        hw[j] = max(1, (hi - lo) // 2)
    hw_limit = max(3 * np.median(hw), 1.5 / hz_pt)
    idx, hw = idx[hw <= hw_limit], hw[hw <= hw_limit]
    o = np.argsort(M[idx])[::-1][:120]
    idx, hw = idx[o], hw[o]
    if len(idx) < B_FIT[2]:
        raise FIDError(f"only {len(idx)} narrow, isolated peaks (need ≥ {B_FIT[2]}): spectrum too crowded for peak-based phasing")
    # phase angle after subtracting the local complex baseline (mean of both sides, 3 half-widths from the peak): removes the contribution of the baseline hump
    # and of the dispersive tails of neighboring lines
    w3 = np.minimum(3 * hw, 4000)
    z = S[idx] - 0.5 * (S[np.clip(idx - w3, 0, len(S) - 1)] + S[np.clip(idx + w3, 0, len(S) - 1)])
    th = -np.angle(z)
    x = _X(len(S))[idx]
    w = np.sqrt(np.abs(z))
    w = np.minimum(w, 3 * np.median(w))                     # solvent does not dominate
    p1s = np.deg2rad(np.arange(-360, 360.1, 1.0))
    C = np.abs((w[None, :] * np.exp(1j * (th[None, :] - p1s[:, None] * x[None, :]))).sum(1))
    p1 = float(p1s[np.argmax(C)])
    p0 = float(np.angle((w * np.exp(1j * (th - p1 * x))).sum()))
    ok = np.ones(len(idx), bool)
    for _ in range(4):
        r = np.angle(np.exp(1j * (th - p0 - p1 * x)))
        mad = 1.4826 * np.median(np.abs(r[ok])) if ok.any() else 0.1
        ok = np.abs(r) < max(3 * mad, np.deg2rad(4))
        if ok.sum() < 2:
            break
        A = np.vstack([np.ones(ok.sum()), x[ok]]).T
        y = p0 + p1 * x[ok] + r[ok]
        c, *_ = np.linalg.lstsq(A * w[ok, None], y * w[ok], rcond=None)
        p0, p1 = float(c[0]), float(c[1])
    r = np.angle(np.exp(1j * (th - p0 - p1 * x)))
    ok = np.abs(r) < np.deg2rad(B_FIT[0])
    if ok.sum() < B_FIT[1]:
        raise FIDError(f"inconsistent peak phase angles ({int(ok.sum())}/{len(idx)} peaks agree within ±{B_FIT[0]}°): "
                     "peak-based phasing is unreliable")
    return float(np.degrees(p0) % 360), float(np.degrees(p1)), int(ok.sum()), int(len(idx))


# --------------------------------------------------------------------------- δ referencing, peak picking
def _raw_peaks(ppm, R, mu, s, k=3.5, kp=2.5):
    """Local maxima ≥ k·σ; parabolic interpolation of position. Returns (ppm positions, heights, indices)."""
    from scipy.signal import find_peaks
    idx, _ = find_peaks(R, height=mu + k * s, prominence=kp * s)
    if len(idx) == 0:
        return np.array([]), np.array([]), idx
    i = np.clip(idx, 1, len(R) - 2)
    a, b, c = R[i - 1], R[i], R[i + 1]
    den = a - 2 * b + c
    dx = np.where(den != 0, 0.5 * (a - c) / np.where(den != 0, den, 1), 0.0)
    dx = np.clip(dx, -0.5, 0.5)
    step = ppm[1] - ppm[0]
    return ppm[i] + dx * step, b - 0.25 * (a - c) * dx - mu, idx


def _match_pattern(pos, h, center, n, j_ppm, window, tol):
    """Find a symmetric n-line multiplet pattern with spacing j_ppm near 'tam' (±cua). Returns (center, line indices) or None."""
    best = None
    cand = np.flatnonzero(np.abs(pos - center) <= window)
    for c in cand:
        if n == 1:
            sc = h[c] / (1 + abs(pos[c] - center) / window)
            if best is None or sc > best[0]:
                best = (sc, pos[c], [int(c)])
            continue
        ks = np.arange(n) - (n - 1) / 2
        lines = []
        for k in ks:
            d = np.abs(pos - (pos[c] + k * j_ppm))
            j = int(np.argmin(d))
            if d[j] > tol:
                break
            lines.append(j)
        if len(lines) < n or len(set(lines)) < n:
            continue
        hh = h[lines]
        if hh[(n - 1) // 2] < 0.5 * hh.max():               # the central lines must be among the tallest
            continue
        sc = hh.sum() / (1 + abs(pos[c] - center) / window)
        if best is None or sc > best[0]:
            best = (sc, pos[c], lines)
    return None if best is None else (best[1], best[2])


def calibrate_shift(ppm, R, nuc, solvent_key, sf):
    """Offset (ppm) to add to the axis so that solvent/TMS sits at its reference value. Returns (offset, description)."""
    mu, s = _noise(R)
    pos, h, _ = _raw_peaks(ppm, R, mu, s, k=6, kp=4)
    if len(pos) == 0:
        return 0.0, "cannot reference (no peaks); using instrument parameters"
    d = SOLVENTS.get(solvent_key)
    tol = max(abs(ppm[1] - ppm[0]) * 2.5, (0.8 if nuc == "1H" else 4.0) / sf)

    def tms():
        m = _match_pattern(pos, h, 0.0, 1, 0, 0.15 if nuc == "1H" else 2.0, tol)
        if m and h[m[1][0]] > mu + 15 * s:
            return -m[0], "TMS = 0,00"
        return None

    # solvent first, TMS only when no solvent is found: in CDCl3, silicone grease (δH 0,07) is often mistaken for TMS, shifting the whole
    # spectrum by −0,07 ppm (seen 23/10/2026 in LT05, LCA5); literature referenced to TMS or CHCl3 differs by only ≤ 0,01 ppm
    if d:
        for c, n, J in (d["h"] if nuc == "1H" else d["c"]):
            m = _match_pattern(pos, h, c, n, J / sf, 0.3 if nuc == "1H" else 2.5, tol)
            if m:
                return c - m[0], f"{solvent_key} = {c:.2f}".replace(".", ",")
    t = tms()
    if t:
        return t
    return 0.0, "no solvent/TMS found; using instrument parameters"


def _solvent_lines(pos, h, nuc, solvent_key, sf, tol):
    """Indices of lines belonging to the solvent pattern (after δ referencing)."""
    d = SOLVENTS.get(solvent_key)
    out = set()
    if not d:
        return out
    for c, n, J in (d["h"] if nuc == "1H" else d["c"]):
        m = _match_pattern(pos, h, c, n, J / sf, 0.06 if nuc == "1H" else 0.6, tol)
        if m:
            out.update(m[1])
    return out


def _local_baseline(R, step, width):
    """Local baseline level (25th percentile in a 'rong'-ppm window, smoothed): follows humps around large solvent lines
    (dispersive tails, absolute-value line bases) that the global smooth baseline misses."""
    from scipy.ndimage import percentile_filter, uniform_filter1d
    w = max(5, int(width / step)) | 1
    b = max(1, w // 64)                                    # computed on the block-binned spectrum for speed
    n = len(R) // b * b
    Rb = R[:n].reshape(-1, b).mean(1)
    f = uniform_filter1d(percentile_filter(Rb, 25, size=max(5, w // b) | 1), max(3, w // b))
    return np.interp(np.arange(len(R)), np.arange(len(f)) * b + (b - 1) / 2, f)


def pick_peaks_13C(ppm, R, solvent_key, sf, mu, s):
    R = R - _local_baseline(R, abs(ppm[1] - ppm[0]), 1.0)
    mu, s = _noise(R)
    pos, h, _ = _raw_peaks(ppm, R, mu, s)
    if len(pos) == 0:
        return []
    o = np.argsort(h)[::-1]
    keep = []
    for i in o:                                            # merge peaks closer than 0,03 ppm, keeping the taller one
        if all(abs(pos[i] - pos[j]) >= 0.03 for j in keep):
            keep.append(i)
        if len(keep) >= 400:
            break
    keep = np.array(sorted(keep, key=lambda i: -pos[i]))
    pos, h = pos[keep], h[keep]
    tol = max(abs(ppm[1] - ppm[0]) * 2.5, 4.0 / sf)
    solvent_idx = _solvent_lines(pos, h, "13C", solvent_key, sf, tol)
    d = SOLVENTS.get(solvent_key)
    hmax = max([h[i] for i in range(len(pos)) if i not in solvent_idx] or [1.0])
    # height of the tallest solvent line around each solvent center
    hc = [(c, max([h[i] for i in solvent_idx if abs(pos[i] - c) < 1.0] or [0.0])) for c, _, _ in (d["c"] if d else [])]
    out = []
    for i in range(len(pos)):
        sn = h[i] / s
        flag, selected = "", sn >= 5
        near_solvent = [hh for c, hh in hc if abs(pos[i] - c) < 1.5]
        if i in solvent_idx:
            flag, selected = "solvent", False
        elif abs(pos[i]) < 0.3:
            flag, selected = "TMS", False
        elif near_solvent and h[i] < 0.02 * max(near_solvent):               # small line right next to solvent: usually noise on the solvent line base
            flag, selected = "near solvent", False
        elif not selected:
            flag = "weak"
        elif near_solvent:
            flag = "near solvent"
        out.append(dict(d=round(float(pos[i]), 2), sn=round(float(sn), 1), h=round(float(h[i] / hmax), 4),
                        selected=bool(selected), flag=flag))
    return out


def _multiplicity(xs, hs, sf, step):
    """Multiplicity label and J (Hz) of a signal from the positions (ppm, descending) and heights of its lines."""
    n = len(xs)
    if n == 1:
        return "s", []
    g = -np.diff(xs) * sf
    tol = max(0.6, 2.5 * step * sf)
    if n == 2:
        return "d", [round(float(g[0]), 1)]
    if n == 3 and abs(g[0] - g[1]) < tol and hs[1] >= max(hs[0], hs[2]):
        return "t", [round(float(g.mean()), 1)]
    if n == 4 and np.ptp(g) < tol and min(hs[1], hs[2]) > max(hs[0], hs[3]):
        return "q", [round(float(g.mean()), 1)]
    if n == 4 and abs(g[0] - g[2]) < tol and g[1] > tol:
        return "dd", [round(float(g[0] + g[1]), 1), round(float((g[0] + g[2]) / 2), 1)]
    return "m", []


def _is_symmetric(xs, hs, tol):
    c = (xs[0] + xs[-1]) / 2
    for x, hh in zip(xs, hs):
        d = np.abs(xs - (2 * c - x))
        j = int(np.argmin(d))
        if d[j] > tol or not (0.33 <= hh / hs[j] <= 3.0):
            return False
    return True


def _group_lines(xs, hs, sf, tol):
    """Group lines (descending) into multiplets: lines ≤ 8,5 Hz apart always share a signal (second-order multiplets such as
    phenyl stay one 'm' rather than being split into several 'd'); two clusters 8,5–18 Hz apart are merged when the union is symmetric (d/dd with large J),
    except two single lines > 12 Hz apart with unequal heights (usually two singlets); clusters > 18 Hz apart are never merged."""
    if len(xs) == 0:
        return []
    g = -np.diff(xs) * sf
    clusters = [[0, 1]]
    for i, v in enumerate(g):
        if v <= 8.5:
            clusters[-1][1] = i + 2
        else:
            clusters.append([i + 1, i + 2])
    k = 0
    while k < len(clusters) - 1:
        a, b = clusters[k]
        c, e = clusters[k + 1]
        gap = (xs[b - 1] - xs[c]) * sf
        two_singlets = b - a == 1 and e - c == 1 and gap > 12 and not (0.7 <= hs[a] / hs[c] <= 1.4)
        if gap <= 18 and not two_singlets and _is_symmetric(xs[a:e], hs[a:e], tol):
            clusters[k] = [a, e]
            del clusters[k + 1]
        else:
            k += 1
    return [tuple(x) for x in clusters]


def pick_peaks_1H(ppm, R, solvent_key, sf, mu, s):
    step = abs(ppm[1] - ppm[0])
    xs, hs, _ = _raw_peaks(ppm, R, mu, s, k=5, kp=3)
    if len(xs) == 0:
        return []
    o = np.argsort(-xs)
    xs, hs = xs[o], hs[o]
    tol = max(step * 2.5, 0.6 / sf)
    solvent_idx = _solvent_lines(xs, hs, "1H", solvent_key, sf, tol)
    # 13C satellites: lines ≤ 1,5 % of a strong line, J(C,H)/2 away from it with J 115–220 Hz
    satellites = set()
    for i in np.argsort(hs)[::-1][:40]:
        for j in range(len(xs)):
            dhz = abs(xs[j] - xs[i]) * sf
            if j != i and 57 <= dhz <= 110 and hs[j] <= 0.015 * hs[i]:
                satellites.add(j)
    excluded = solvent_idx | satellites
    keep = [i for i in range(len(xs)) if i not in excluded]
    out = []
    for flag_label, idx in (("solvent", sorted(solvent_idx)), ("¹³C satellite", sorted(satellites - solvent_idx)), ("", keep)):
        if not idx:
            continue
        x, hh = xs[idx], hs[idx]
        for a, b in (_group_lines(x, hh, sf, tol) if not flag_label else [(k, k + 1) for k in range(len(x))]):
            seg = slice(a, b)
            xa, ha = x[seg], hh[seg]
            sym = b - a == 1 or _is_symmetric(xa, ha, tol)
            dd = (xa[0] + xa[-1]) / 2 if sym else float(np.sum(xa * ha) / np.sum(ha))
            w = 2.0 / sf
            mlo, mhi = xa[-1] - w, xa[0] + w
            m = (ppm >= mlo) & (ppm <= mhi)
            integral = float(np.sum(R[m] - mu) * step)
            mult, J = _multiplicity(xa, ha, sf, step) if sym else ("m", [])
            if mult == "s":
                i0 = int(np.argmin(np.abs(ppm - xa[0])))
                half = (ha[0] + mu) / 2 + mu / 2
                l, r = i0, i0
                while l > 0 and R[l] > half:
                    l -= 1
                while r < len(R) - 1 and R[r] > half:
                    r += 1
                if (r - l) * step * sf > 4.0:
                    mult = "br s"
            out.append(dict(d=round(float(dd), 3), sn=round(float(ha.max() / s), 1), hmax=float(ha.max()), integral=integral,
                            mult=mult, J=J, n_lines=int(b - a), flag=flag_label))
    out.sort(key=lambda p: -p["d"])
    d = SOLVENTS.get(solvent_key)
    for p in out:
        if p["flag"]:
            continue
        if abs(p["d"]) < 0.03:
            p["flag"] = "TMS"
        elif d and d["water"] is not None and abs(p["d"] - d["water"]) < 0.15 and p["mult"] in ("s", "br s"):
            p["flag"] = "water?"
    main_peaks = [p for p in out if not p["flag"]]
    tmax = max([p["integral"] for p in main_peaks] or [1.0]) or 1.0
    big_integrals = sorted(p["integral"] for p in main_peaks if p["integral"] >= 0.08 * tmax)
    unit = float(np.median(big_integrals[: max(1, len(big_integrals) // 2)])) if big_integrals else tmax   # median of the smaller half: usually a 1-H signal
    hmax = max([p["hmax"] for p in main_peaks] or [1.0])
    impurities = IMPURITIES_1H.get(solvent_key, [])
    for p in out:
        p["selected"] = (not p["flag"]) and p["integral"] >= 0.08 * tmax and p["sn"] >= 5
        if not p["flag"] and not p["selected"]:
            p["flag"] = "weak"
        if not p["flag"] or p["flag"] == "weak":
            t = [label for c, label in impurities if abs(p["d"] - c) < 0.015]
            if t:
                p["impurities"] = "matches δ of a common impurity: " + ", ".join(t)
        p["nH"] = round(p["integral"] / unit) if unit > 0 and p["integral"] > 0 else 0
        p["h"] = round(p.pop("hmax") / hmax, 4)
        p["integral"] = round(p["integral"] / unit, 2) if unit > 0 else 0.0
    return out


# --------------------------------------------------------------------------- single experiment
def _downsample(ppm, R, y_scale, nuc):
    """Reduced spectrum for plotting: VUNG range only, BIN columns, each column (min, max), divided by 'ty' -> integers."""
    hi, lo = REGIONS[nuc]
    m = (ppm <= hi) & (ppm >= lo)
    if m.sum() >= 2:
        ppm, R = ppm[m], R[m]
    nb, n = BIN[nuc], len(R)
    if n <= nb:
        mn = mx = R
    else:                                                  # column edges evenly spaced over the whole range, no tail dropped
        e = np.linspace(0, n, nb + 1).astype(int)[:-1]
        mn, mx = np.minimum.reduceat(R, e), np.maximum.reduceat(R, e)
    v = np.empty(2 * len(mn))
    v[0::2], v[1::2] = mn, mx
    return dict(x=[round(float(ppm[0]), 4), round(float(ppm[n - 1]), 4)],
                y=np.clip(np.round(v / y_scale * 1000), -30000, 30000).astype(int).tolist())


def _result(algo, ppm, R, nuc, solvent_key, sf, extra=None):
    mu, s = _noise(R)
    peaks = pick_peaks_1H(ppm, R, solvent_key, sf, mu, s) if nuc == "1H" else pick_peaks_13C(ppm, R, solvent_key, sf, mu, s)
    pos = R - mu
    negative = float(-pos[pos < -3 * s].sum() / max(pos[pos > 3 * s].sum(), 1e-12)) if algo != "C" else None
    d = SOLVENTS.get(solvent_key)
    m = np.ones(len(ppm), bool)
    if d:
        for c, n, _ in (d["h"] if nuc == "1H" else d["c"]):
            m &= np.abs(ppm - c) > (0.1 if nuc == "1H" else 1.5)
        if nuc == "1H" and d["water"] is not None:
            m &= np.abs(ppm - d["water"]) > 0.15
    y_scale = float(np.percentile(pos[m], 99.98)) if m.any() else float(pos.max())
    y_scale = max(y_scale, 10 * s)
    label, description = ALGORITHMS[algo]
    result = dict(algo=algo, label=label, description=description, peaks=peaks, spectrum=_downsample(ppm, pos, y_scale, nuc),
              metrics=dict(n_peaks=sum(p["selected"] for p in peaks), noise=round(s / y_scale * 1000, 3),
                          negative=None if negative is None else round(negative * 100, 2)))
    if extra:
        result.update(extra)
    return result


def _consensus(results, nuc):
    tol = 0.01 if nuc == "1H" else 0.15
    for k in results:
        for p in k["peaks"]:
            p["n_confirm"] = sum(any(abs(q["d"] - p["d"]) <= tol for q in o["peaks"] if not q["flag"] or q["flag"] == "weak")
                          for o in results if o is not k)
        selected = [p for p in k["peaks"] if p["selected"]]
        k["metrics"]["consensus"] = round(100 * sum(p["n_confirm"] >= 1 for p in selected) / len(selected), 1) if selected else 0.0
    if not results:
        return None
    ordering = {"A": 0, "D": 1, "B": 2, "T": 3, "C": 4}
    # absolute value has no negative region to compare; counted as 3 % negative because broad line bases merge/miss closely spaced peaks
    return max(results, key=lambda k: (k["metrics"]["consensus"] - 2 * (3.0 if k["metrics"]["negative"] is None else k["metrics"]["negative"]),
                                   -ordering[k["algo"]]))["algo"]


def process_experiment(label, fileset):
    import nmrglue as ng
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="nmr_fid_") as tmp:
        for k in ("fid", "acqus"):
            with open(os.path.join(tmp, k), "wb") as f:
                f.write(fileset[k])
        try:
            dic, fid = ng.bruker.read(tmp, read_procs=False, read_pulseprogram=False)
        except Exception as e:
            raise FIDError(f"cannot read fid/acqus ({e})")
        a = dic["acqus"]
        procs = r1 = None
        if "procs" in fileset:
            os.makedirs(os.path.join(tmp, "pdata", "1"))
            for k in ("procs", "1r"):
                if k in fileset:
                    with open(os.path.join(tmp, "pdata", "1", k), "wb") as f:
                        f.write(fileset[k])
            try:
                if "1r" in fileset:
                    pd, r1 = ng.bruker.read_pdata(os.path.join(tmp, "pdata", "1"), read_acqus=False)
                    procs = pd["procs"]
                else:
                    procs = ng.bruker.read_jcamp(os.path.join(tmp, "pdata", "1", "procs"))
            except Exception:
                procs = r1 = None
    nuc = _jcamp_str(a.get("NUC1"))
    pp = _jcamp_str(a.get("PULPROG"))
    if int(a.get("PARMODE", 0) or 0) != 0 or fid.ndim != 1:
        raise FIDError("2D spectrum, skipped")
    if nuc not in ("1H", "13C"):
        raise FIDError(f"nucleus {nuc or '?'}: only ¹H and ¹³C are currently supported")
    if any(x in pp.lower() for x in ("dept", "jmod", "apt", "t1ir", "ir1d")):
        raise FIDError(f"pulse sequence {pp} (DEPT/APT/relaxation): not supported yet")
    if len(fid) < 256:
        raise FIDError("FID too short")
    solvent_key = _normalize_solvent(_jcamp_str(a.get("SOLVENT")))
    sw, sfo1, bf1 = float(a["SW_h"]), float(a["SFO1"]), float(a["BF1"])
    sf = float(procs["SF"]) if procs and procs.get("SF") else bf1
    grp = _grpdly(a)
    hz, S = _ft(fid, sw, grp, LB[nuc])
    ppm0 = ((sfo1 - sf) * 1e6 + hz) / sf
    S = S / (np.abs(S).max() or 1)
    warnings = []
    M = np.abs(S)
    M = M - _baseline(M)
    shift, ref_method = calibrate_shift(ppm0, M, nuc, solvent_key, sf)
    ppm = ppm0 + shift
    mask = _phase_mask(ppm, nuc, solvent_key)
    results = []
    # ¹³C also gets D (ACME, local baseline): tested 23/10/2026 on 39 ¹³C spectra, D fixes dilute samples with a dominant solvent tail but
    # broke 5 spectra that A handled well, so both are kept for the user to choose. ¹H has no D (it broke 12/21 DMSO crude-extract spectra).
    for algo in (("A", "D", "B", "C") if nuc == "13C" else ("A", "B", "C")):
        try:
            if algo in ("A", "D"):
                p0, p1 = _acme(S, mask, local_bg=algo == "D")
                R, extra = _phase(S, p0, p1).real, dict(phase=[round(p0, 1), round(p1, 1)])
            elif algo == "B":
                p0, p1, n_consistent, n_candidates = _phase_from_peaks(S, mask, nuc, sf, sw)
                R, extra = _phase(S, p0, p1).real, dict(phase=[round(p0, 1), round(p1, 1)], note=f"{n_consistent}/{n_candidates} peaks used for phasing")
            else:
                R, extra = np.abs(S), {}
            R = R - _baseline(R)
            results.append(_result(algo, ppm, R, nuc, solvent_key, sf, extra))
        except FIDError as e:
            warnings.append(f"{ALGORITHMS[algo][0]}: {e}")
    if r1 is not None and procs:
        try:
            si, off, swp, sfp = int(procs["SI"]), float(procs["OFFSET"]), float(procs["SW_p"]), float(procs["SF"])
            pt = off - np.arange(len(r1)) * swp / sfp / len(r1)
            R = np.asarray(r1, float)
            R = R / (np.abs(R).max() or 1)
            R = R - _baseline(R)
            sh2, ref_method2 = calibrate_shift(pt, R, nuc, solvent_key, sfp)
            results.append(_result("T", pt + sh2, R, nuc, solvent_key, sfp, dict(calibration=ref_method2, ref_shift=round(sh2, 4))))
        except Exception as e:
            warnings.append(f"TopSpin 1r: cannot read ({e})")
    suggested = _consensus(results, nuc)
    title = ""
    if "title" in fileset:
        title = fileset["title"].decode("utf-8", "replace").strip().splitlines()[0][:120] if fileset["title"].strip() else ""
    return dict(label=label, nuc=nuc, solvent=solvent_key, ui_solvent=SOLVENTS.get(solvent_key, {}).get("ui", ""), solvent_raw=_jcamp_str(a.get("SOLVENT")),
                mhz=round(sf, 2), pulse_program=pp, ns=int(a.get("NS", 0) or 0), title_line=title,
                calibration=ref_method, ref_shift=round(shift, 4), suggested=suggested, algorithms=results, warnings=warnings,
                seconds=round(time.time() - t0, 1))


# --------------------------------------------------------------------------- 2D: HSQC/HMQC, HMBC (11/11/2026)
# Absolute-value mode in both dimensions (no phasing: removes the most failure-prone step; the CH/CH2 sign of edited HSQC is not kept).
# F2: circular shift for group delay, window (HSQC cos², HMBC sine), zero filling, FT. F1 combined according to FnMODE (6 echo/antiecho, 4/5 States(-TPPI): each
# F2 channel gives one complex t1 series, squared magnitudes are summed so the F2 phase does not matter; 1 QF: direct complex FT), FT, FLIP (frequency changes
# sign). Checked 11/11/2026 on TDM62, TDH15 (500 MHz, acetone) and 5 crude extracts of 110TU (600/500 MHz, DMSO): axis direction matches the curated
# tables and TopSpin 2rr peaks. Axis referencing: HSQC by the solvent peak (CHD2 group, δC offset +0,28 vs CD3 due to the isotope effect: measured on
# acetone-d5, after referencing δC differs from 1D by −0,02 ppm); HMBC shifts F2/F1 to match δH/δC of HSQC peaks of the same sample (and δC of its ¹³C 1D): the axis
# from instrument parameters of QF-mode HMBC is off by ~+0,7 ppm in F1 for unknown reasons. Peak picking: local maxima ≥ 5σ (σ from the Rayleigh
# median) and ≥ 3 times the column's t1-noise band; HSQC flags ripples around strong peaks (envelope measured from the spectrum itself); vs curated tables:
# HSQC TDM62 24/35, TDH15 17/23; HMBC 162/165, 93/97.
SOLVENT_2D = {"CDCl3": [(7.26, 77.16)], "DMSO": [(2.50, 39.52)], "CD3OD": [(3.31, 49.00)], "acetone": [(2.05, 29.84)],
        "C6D6": [(7.16, 128.06)], "C5D5N": [(8.74, 150.35), (7.58, 135.91), (7.22, 123.87)], "CD3CN": [(1.94, 1.32)],
        "CD2Cl2": [(5.32, 53.84)]}
ISOTOPE_SHIFT = {"acetone": 0.28, "DMSO": 0.28, "CD3OD": 0.28, "CD3CN": 0.28, "CDCl3": 0.2, "CD2Cl2": 0.2, "C6D6": 0.2, "C5D5N": 0.2}
MERGE_TOL_2D = {"HSQC": (0.025, 0.5), "HMBC": (0.03, 0.5)}       # merge secondary maxima of the same cross peak (δH, δC)
SELECT_SNR_2D = {"HSQC": 6.0, "HMBC": 8.0}                       # S/N for preselection (lower: listed, not selected)
REGIONS_2D = {"HSQC": (11.0, -0.5, 175.0, -5.0), "HMBC": (11.0, -0.5, 225.0, -5.0)}   # image frame: F2 left, right, F1 top, bottom


def _sine2(n, off, pw):
    t = np.arange(n) / max(n - 1, 1)
    return np.sin(math.pi * off + math.pi * (1 - off) * t) ** pw


def _p2(n):
    return 1 << int(math.ceil(math.log2(max(n, 2))))


def _pb(y0, y1, y2):
    d = y0 - 2 * y1 + y2
    return 0.5 * (y0 - y2) / d if d else 0.0


def _transform_2d(a2, a1, ser, procs, proc2s, exp_type):
    fn = int(a1.get("FnMODE", 0) or 0)
    if fn == 0 and proc2s:
        fn = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6}.get(int(proc2s.get("MC2", -1)), 0)
    ser = np.asarray(ser)
    n1, n2 = ser.shape
    k = int(round(_grpdly(a2)))
    X = np.roll(ser, -k, axis=1)
    if k:
        X[:, n2 - k:] = 0
    off, pw = (0.5, 2) if exp_type == "HSQC" else (0.0, 1)
    X = X * _sine2(n2, off, pw)[None, :]
    zf2 = min(4096, max(1024, 2 * _p2(n2))) if exp_type == "HMBC" else min(2048, max(1024, _p2(2 * n2)))
    Z = np.zeros((n1, zf2), complex)
    Z[:, :min(n2, zf2)] = X[:, :zf2]
    X = np.fft.fftshift(np.fft.fft(Z, axis=1), axes=1)[:, ::-1]
    if fn == 6:
        n = 2 * (n1 // 2)
        a, b = X[0:n:2], X[1:n:2]
        channels = [(a + b).real + 1j * (a - b).imag, (a + b).imag - 1j * (a - b).real]
    elif fn in (4, 5):
        n = 2 * (n1 // 2)
        a, b = X[0:n:2], X[1:n:2]
        channels = [a.real + 1j * b.real, a.imag + 1j * b.imag]
        if fn == 5:
            for c in channels:
                c[1::2] *= -1
    elif fn == 1:
        channels = [X]
    else:
        raise FIDError(f"F1 acquisition mode FnMODE={fn} (TPPI/QSEQ) not supported yet")
    m1 = channels[0].shape[0]
    if m1 < 16:
        raise FIDError("too few t1 increments")
    zf1 = min(2048, max(512, 2 * _p2(m1)))
    w = _sine2(m1, off, pw)[:, None]
    A2 = 0
    for c in channels:
        z = np.zeros((zf1, zf2), complex)
        z[:m1] = c * w
        A2 = A2 + np.abs(np.fft.fftshift(np.fft.fft(z, axis=0), axes=0)) ** 2
    A = np.sqrt(A2)[::-1]
    sw2 = float(a2["SW_h"])
    sf2 = float(procs["SF"]) if procs and procs.get("SF") else float(a2["BF1"])
    hz2 = np.fft.fftshift(np.fft.fftfreq(zf2, 1 / sw2))[::-1]
    ax2 = ((float(a2["SFO1"]) - sf2) * 1e6 + hz2) / sf2
    sfo = float(a1["SFO1"])
    sf1 = float(proc2s["SF"]) if proc2s and proc2s.get("SF") else float(a1["BF1"])
    hz1 = -np.fft.fftshift(np.fft.fftfreq(zf1, 1 / (float(a1["SW"]) * sfo)))[::-1]
    ax1 = ((sfo - sf1) * 1e6 + hz1) / sf1
    return A[::-1].copy(), ax1[::-1].copy(), ax2, fn, n1, n2, sf2         # both ppm axes decrease with index


def _ripple_envelope(A, pk, along_axis, D):
    R = []
    for i, j in pk:
        v = A[:, j] if along_axis == 1 else A[i, :]
        c = i if along_axis == 1 else j
        ratios = []
        for d in range(1, D + 1):
            x = [v[c + s * d] for s in (-1, 1) if 0 <= c + s * d < len(v)]
            ratios.append(max(x) / A[i, j] if x else 0.0)
        R.append(ratios)
    if not R:
        return np.zeros(D + 1)
    e = np.percentile(np.array(R), 50, axis=0)
    return np.concatenate([[1.0], np.maximum.accumulate(e[::-1])[::-1]])


def _local_maxima_2d(A, ax1, ax2, s, exp_type):
    from scipy.ndimage import maximum_filter, median_filter
    nc = median_filter(np.median(A, axis=0), size=9)               # t1-noise band per F2 column
    c2 = max(3, int(round(0.012 / abs(ax2[0] - ax2[1]))) | 1)
    c1 = max(3, int(round(0.8 / abs(ax1[0] - ax1[1]))) | 1)
    loc = (A == maximum_filter(A, size=(c1, c2))) & (A > 5 * s) & (A > 3.0 * nc[None, :])
    ii, jj = np.nonzero(loc)
    o = np.argsort(A[ii, jj])[::-1][:1500]
    ii, jj = ii[o], jj[o]
    strong = [(i, j) for i, j in zip(ii, jj) if A[i, j] >= 40 * s][:25] if exp_type == "HSQC" else []
    D1, D2 = A.shape[0] // 3, int(round(0.4 / abs(ax2[0] - ax2[1])))
    m1, m2 = int(round(2.5 / abs(ax1[0] - ax1[1]))), int(round(0.04 / abs(ax2[0] - ax2[1])))
    e1, e2 = (_ripple_envelope(A, strong, 1, D1), _ripple_envelope(A, strong, 2, D2)) if strong else (None, None)
    out = []
    for i, j in zip(ii, jj):
        ripple = False
        for i2, j2 in strong:
            if A[i2, j2] <= A[i, j]:
                continue
            if abs(j2 - j) <= 1 and m1 <= abs(i2 - i) <= D1 and A[i, j] < 1.5 * e1[abs(i2 - i)] * A[i2, j2]:
                ripple = True; break
            if abs(i2 - i) <= 1 and m2 <= abs(j2 - j) <= D2 and A[i, j] < 1.5 * e2[abs(j2 - j)] * A[i2, j2]:
                ripple = True; break
        di = _pb(A[i - 1, j], A[i, j], A[i + 1, j]) if 0 < i < A.shape[0] - 1 else 0.0
        dj = _pb(A[i, j - 1], A[i, j], A[i, j + 1]) if 0 < j < A.shape[1] - 1 else 0.0
        out.append(dict(h=float(np.interp(j + dj, np.arange(len(ax2)), ax2)), c=float(np.interp(i + di, np.arange(len(ax1)), ax1)),
                        sn=float(A[i, j] / s), ripple=ripple))
    th, tc = MERGE_TOL_2D[exp_type]
    result = []
    for p in out:
        if not any(abs(p["h"] - q["h"]) < th and abs(p["c"] - q["c"]) < tc for q in result):
            result.append(p)
    return result


def _plausible_1j(dh, dc):
    if dh > 10.8 or dc < -10 or dc > 230:
        return False
    if dc >= 160 and not 7.5 <= dh <= 10.8:
        return False
    if dc < 60 and dh > 6.0:
        return False
    if 100 <= dc < 160 and dh < 3.5:
        return False
    return True


def _align_axis(vals, ref, width, step_size, tol, max_n=40):
    """Shift s within ±rong that makes the most values (strongest peaks first) coincide with the reference set; None if there is not enough data."""
    if len(ref) < 5 or len(vals) < 5:
        return None
    v = np.array(vals[:max_n])
    R = np.array(sorted(ref))
    best = (-1, 0.0)
    for s in np.arange(-width, width + 1e-9, step_size):
        sc = int(np.sum(np.min(np.abs(v[:, None] + s - R[None, :]), axis=1) < tol))
        if sc > best[0] or (sc == best[0] and abs(s) < abs(best[1])):
            best = (sc, float(s))
    return dict(ref_shift=best[1], matched=best[0], n_total=len(v))


def _image_2d(A, ax1, ax2, s, exp_type, peaks):
    """8-bit log(S/N) matrix (zlib, base64) within the VUNG2D frame (widened to fit peaks), block-binned by maximum to keep small peaks;
    the UI draws it itself so it can zoom and adjust intensity without calling the server again."""
    l, r, t, b = REGIONS_2D[exp_type]
    if peaks:
        l = max(l, max(p["h"] for p in peaks) + 0.3); r = min(r, min(p["h"] for p in peaks) - 0.3)
        t = max(t, max(p["c"] for p in peaks) + 5); b = min(b, min(p["c"] for p in peaks) - 5)
    l, r = min(l, float(ax2[0])), max(r, float(ax2[-1]))
    t, b = min(t, float(ax1[0])), max(b, float(ax1[-1]))
    j0, j1 = int(np.searchsorted(-ax2, -l)), int(np.searchsorted(-ax2, -r))
    i0, i1 = int(np.searchsorted(-ax1, -t)), int(np.searchsorted(-ax1, -b))
    S = A[i0:i1, j0:j1] / s
    W, H = 2048, 1024                                              # fine enough for the UI to zoom (11/11/2026: zoom + intensity boost)
    fy, fx = max(1, int(math.ceil(S.shape[0] / H))), max(1, int(math.ceil(S.shape[1] / W)))
    S = S[:S.shape[0] // fy * fy, :S.shape[1] // fx * fx]
    S = S.reshape(S.shape[0] // fy, fy, S.shape[1] // fx, fx).max(axis=(1, 3))
    hi = max(20.0, float(np.percentile([p["sn"] for p in peaks], 90))) if peaks else 150.0   # scale from the spectrum itself (HMBC is weaker than HSQC)
    # 8-bit log(S/N) encoding: q = 0 when S/N ≤ 0,5; q = 1…255 linear in log10(S/N / 0,5) up to lmax; the UI decodes and colors it
    lmax = max(hi * 4, float(S.max()), 10.0)
    q = np.where(S > 0.5, 1 + np.round(254 * np.log10(np.clip(S, 0.5, None) / 0.5) / math.log10(lmax / 0.5)), 0)
    q = np.clip(q, 0, 255).astype(np.uint8)
    nx, ny = S.shape[1], S.shape[0]
    center2 = [float(ax2[j0 + k * fx:j0 + (k + 1) * fx].mean()) for k in (0, nx - 1)]   # δ of the first and last block centers
    center1 = [float(ax1[i0 + k * fy:i0 + (k + 1) * fy].mean()) for k in (0, ny - 1)]
    return dict(q=base64.b64encode(zlib.compress(q.tobytes(), 6)).decode(), w=nx, h=ny, lmax=round(lmax, 2), hi=round(hi, 2),
                x=[round(center2[0], 4), round(center2[1], 4)], y=[round(center1[0], 3), round(center1[1], 3)], exp_type=exp_type)


def process_2d(label, fileset, reference=None):
    """HSQC/HMQC or HMBC. reference: dict(h=[δH], c=[δC]) from the HSQC / ¹³C 1D of the same sample (for HMBC axis referencing)."""
    import nmrglue as ng
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="nmr_2d_") as tmp:
        for k in ("ser", "acqus", "acqu2s"):
            with open(os.path.join(tmp, k), "wb") as f:
                f.write(fileset[k])
        try:
            dic, ser = ng.bruker.read(tmp, read_procs=False, read_pulseprogram=False)
        except Exception as e:
            raise FIDError(f"cannot read ser/acqus/acqu2s ({e})")
        pr = {}
        for k in ("procs", "proc2s"):
            if k in fileset:
                p = os.path.join(tmp, k)
                with open(p, "wb") as f:
                    f.write(fileset[k])
                try:
                    pr[k] = ng.bruker.read_jcamp(p)
                except Exception:
                    pass
    a2, a1 = dic["acqus"], dic["acqu2s"]
    pp = _jcamp_str(a2.get("PULPROG"))
    pl = pp.lower()
    exp_type = "HMBC" if "hmbc" in pl else "HSQC" if ("hsqc" in pl or "hmqc" in pl) else None
    if exp_type is None:
        raise FIDError(f"2D spectrum {pp}: only HSQC/HMQC and HMBC are currently supported")
    if _jcamp_str(a2.get("NUC1")) != "1H" or _jcamp_str(a1.get("NUC1")) != "13C":
        raise FIDError(f"{pp}: only ¹H–¹³C correlations are supported (F1 is {_jcamp_str(a1.get('NUC1')) or '?'})")
    if np.asarray(ser).ndim != 2:
        raise FIDError("ser data is not 2D")
    A, ax1, ax2, fn, n1, n2, sf2 = _transform_2d(a2, a1, ser, pr.get("procs"), pr.get("proc2s"), exp_type)
    s = float(np.median(A) / 1.1774)
    peaks = _local_maxima_2d(A, ax1, ax2, s, exp_type)
    solvent_key = _normalize_solvent(_jcamp_str(a2.get("SOLVENT")))
    s2 = s1 = 0.0
    ref_method, warnings = "instrument parameters", []
    if exp_type == "HSQC":
        for h0, c0 in SOLVENT_2D.get(solvent_key, []):
            cands = [p for p in peaks if abs(p["h"] - h0) < 0.1 and abs(p["c"] - c0) < 2.0 and p["sn"] >= 8]
            if cands:
                p = max(cands, key=lambda q: q["sn"])
                c0 += ISOTOPE_SHIFT.get(solvent_key, 0.0)
                s2, s1 = h0 - p["h"], c0 - p["c"]
                ref_method = f"solvent peak {h0:.2f}/{c0:.2f}"
                break
        else:
            warnings.append("no solvent peak found in HSQC: axis from instrument parameters, δC may be off by up to ~0,5 ppm")
    else:
        tc = reference or {}
        strong = [p for p in peaks if p["sn"] >= SELECT_SNR_2D["HMBC"]]
        k2 = _align_axis([p["h"] for p in strong], tc.get("h", []), 0.06, 0.002, 0.012)
        if k2 and k2["matched"] >= max(5, 0.25 * k2["n_total"]):
            s2 = k2["ref_shift"]
        k1 = _align_axis([p["c"] + 0 for p in strong], tc.get("c", []), 2.0, 0.02, 0.3)
        if k1 and k1["matched"] >= max(5, 0.25 * k1["n_total"]):
            s1 = k1["ref_shift"]
            ref_method = f"δH/δC matched to {tc.get('sources', 'HSQC of the same sample')} ({k1['matched']}/{k1['n_total']} strong peaks)"
        else:
            warnings.append("no HSQC (or ¹³C 1D) of the same sample for axis referencing: HMBC δC may be off by up to ~1 ppm; "
                            "select the whole sample folder including the HSQC")
    solvent_xy = [(h, c + ISOTOPE_SHIFT.get(solvent_key, 0.0)) for h, c in SOLVENT_2D.get(solvent_key, [])]
    hsqc_ref = list(zip((reference or {}).get("h", []), (reference or {}).get("c", []))) if (reference or {}).get("paired") else []
    # zip stops at the length of δH: only HSQC pairs, without the ¹³C 1D δC values appended after them
    # ¹J artifacts in HMBC: symmetric peak pairs at ±¹J/2 (55–95 Hz, ¹J 110–190 Hz) around an HSQC peak, same δC, similar intensities
    # (TDM62 11/11/2026: 4,689 + 4,372 around C-1' 4,524/106,08). Unpaired single peaks are not flagged (crowded sugar region).
    trace_1j = set()
    hs = [(p["h"] + s2, p["c"] + s1, n) for n, p in enumerate(peaks)]
    for a, b in hsqc_ref:
        flanks = [(h, n) for h, c, n in hs if abs(c - b) < 0.6 and 55 <= abs(h - a) * sf2 <= 95]
        for h, ka in flanks:
            for hb, kb in flanks:
                if kb != ka and (h - a) * (hb - a) < 0 and abs(abs(h - a) - abs(hb - a)) * sf2 < 12 \
                        and max(peaks[ka]["sn"], peaks[kb]["sn"]) < 3 * min(peaks[ka]["sn"], peaks[kb]["sn"]):
                    trace_1j |= {ka, kb}
    out = []
    for n, p in enumerate(peaks):
        h, c = round(p["h"] + s2, 3), round(p["c"] + s1, 2)
        flag = ""
        if any(abs(h - a) < 0.05 and abs(c - b) < 1.5 for a, b in solvent_xy):
            flag = "solvent"
        elif p["ripple"]:
            flag = "t1 ripple"
        elif exp_type == "HSQC" and not _plausible_1j(h, c):
            flag = "not ¹J-like"
        elif exp_type == "HMBC" and n in trace_1j:
            flag = "¹J artifact"
        elif not -5 <= c <= 235:
            flag = "out of range"
        selected = not flag and p["sn"] >= SELECT_SNR_2D[exp_type]
        if not flag and not selected:
            flag = "weak"
        out.append(dict(h=h, c=c, sn=round(p["sn"], 1), flag=flag, selected=selected))
    out.sort(key=lambda p: (-p["h"], -p["c"]))
    title = ""
    if "title" in fileset and fileset["title"].strip():
        title = fileset["title"].decode("utf-8", "replace").strip().splitlines()[0][:120]
    selected = [p for p in out if p["selected"]]
    return dict(label=label, spec_kind="2D", exp_type=exp_type, nuc="2D", solvent=solvent_key, ui_solvent=SOLVENTS.get(solvent_key, {}).get("ui", ""),
                solvent_raw=_jcamp_str(a2.get("SOLVENT")), mhz=round(sf2, 2), pulse_program=pp, ns=int(a2.get("NS", 0) or 0),
                td=f"{n1} × {n2}", fnmode=fn, title_line=title, calibration=ref_method, ref_shift=[round(s2, 4), round(s1, 3)], peaks=out[:600],
                image=_image_2d(A, ax1 + s1, ax2 + s2, s, exp_type, selected), warnings=warnings, seconds=round(time.time() - t0, 1))


def _sample_dir(label):
    return label.rsplit("/", 1)[0] if "/" in label else ""


def process(entries):
    """ds: [(path, bytes)] -> dict(experiments=[...], skipped=[...]). 1D first, then HSQC, then HMBC (HMBC axes referenced to
    the HSQC and ¹³C 1D in the same sample folder)."""
    exp_files = group_files(entries)
    if not exp_files:
        raise FIDError("No Bruker experiment found (need fid + acqus, or ser + acqus + acqu2s in the same folder).")
    exp_items = list(exp_files.items())
    rejected = []
    if len(exp_items) > LIMITS["experiments"]:
        rejected += [dict(label=t, reason=f"more than {LIMITS['experiments']} experiments at once") for t, _ in exp_items[LIMITS["experiments"]:]]
        exp_items = exp_items[:LIMITS["experiments"]]

    def spec_kind(fileset):
        if "fid" in fileset:
            return 0
        pp = re.search(rb"##\$PULPROG=\s*<([^>]*)>", fileset["acqus"])
        return 2 if pp and b"hmbc" in pp.group(1).lower() else 1
    out, ref = [], {}
    for label, fileset in sorted(exp_items, key=lambda x: spec_kind(x[1])):
        nm = label or "(selected folder)"
        try:
            if "fid" in fileset:
                t = process_experiment(nm, fileset)
                if t["nuc"] == "13C":
                    k = next((x for x in t["algorithms"] if x["algo"] == t["suggested"]), None)
                    if k:
                        r = ref.setdefault(_sample_dir(label), dict(h=[], c=[], paired=False, sources=[]))
                        r["c"] += [p["d"] for p in k["peaks"] if p["selected"]]
                        r["sources"].append("¹³C 1D")
            else:
                r = ref.get(_sample_dir(label))
                tc = None
                if r and (r["c"] or r["h"]):
                    tc = dict(h=r["h"], c=r["c"], paired=r["paired"], sources=" + ".join(dict.fromkeys(r["sources"])) + " of the same sample")
                t = process_2d(nm, fileset, tc)
                if t["exp_type"] == "HSQC":
                    r = ref.setdefault(_sample_dir(label), dict(h=[], c=[], paired=False, sources=[]))
                    ps = [p for p in t["peaks"] if p["selected"]]
                    if not r["paired"]:
                        # h, c of equal length are the HSQC δH–δC pairs (for the ¹J-artifact flag in HMBC); existing ¹³C 1D δC values come after, used only for F1 referencing
                        r["c"] = [p["c"] for p in ps] + r["c"]
                        r["h"] = [p["h"] for p in ps]
                        r["paired"] = True
                        r["sources"].insert(0, "HSQC")
            out.append(t)
        except FIDError as e:
            rejected.append(dict(label=nm, reason=str(e)))
        except Exception as e:
            rejected.append(dict(label=nm, reason=f"processing error: {e}"))
    ordering = {t: i for i, (t, _) in enumerate(exp_items)}
    out.sort(key=lambda t: ordering.get(t["label"], ordering.get("", 0)))
    return dict(experiments=out, skipped=rejected)


def from_request(req):
    """Request from the UI: {"zip": base64} or {"tep": [{"p": path, "b": base64}]}."""
    entries = []
    if req.get("zip"):
        entries = from_zip(base64.b64decode(req["zip"]))
    for t in req.get("files") or []:
        p = str(t.get("p") or "")
        if p.replace("\\", "/").rsplit("/", 1)[-1] in NEEDED_FILES:
            entries.append((p, base64.b64decode(t.get("b") or "")))
    if len(entries) > LIMITS["fileset"]:
        raise FIDError("Too many files.")
    return process(entries)


if __name__ == "__main__":
    for root in sys.argv[1:]:
        result = process(read_dir(root))
        for b in result["skipped"]:
            print("SKIPPED", b["label"], "-", b["reason"])
        for t in result["experiments"]:
            print(f"\n== {t['label']}  {t['nuc']} {t['solvent']} {t['mhz']} MHz {t['pulse_program']} NS {t['ns']} | reference: {t['calibration']} "
                  f"(shift {t['ref_shift']:+.4f}) | suggested {t['suggested']} | {t['seconds']} s")
            for c in t["warnings"]:
                print("   !", c)
            for k in t["algorithms"]:
                stats = k["metrics"]
                picked = [p for p in k["peaks"] if p["selected"]]
                fmt = (lambda p: f"{p['d']:.3f}{p.get('mult', '')}") if t["nuc"] == "1H" else (lambda p: f"{p['d']:.2f}")
                print(f"  {k['algo']} {k['label']:<14} phase {k.get('phase')}  picked {stats['n_peaks']:3d}  negative {stats['negative']}%  "
                      f"consensus {stats['consensus']}%  {k.get('note', '')}{k.get('calibration', '')}")
                print("     ", " ".join(fmt(p) for p in picked[:60]))
