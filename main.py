#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads an irregularly sampled vibration series (JSON: timestamps, values)
and writes {"label": ..., "onset_time": ...}.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data (rules A/B/C of the brief).

Method (pure stdlib, deterministic, no network, no clock):
  1. Drop low inactive ("floor") readings found by a log-gap split.
  2. Flag isolated sensor glitches (deviate from both neighbours).
  3. Apply rules A (<15 active readings) and B (active span <14 days).
  4. Spike scan: a localised elevation that recovers toward baseline.
  5. Two-model change-point fit on robust binned log-levels: a step
     (flat/flat) and a rise (flat/linear); the better fit wins.
  6. Onset is refined by a departure rule: the first reading that
     exceeds every level seen well before the change, and stays up.
  7. Rule C: a clear upward departure only at the very end, with 2-5
     elevated readings inside 7 days, is insufficient_data.
  8. A detected change is only reported when confirmed (>=6 readings
     before onset spanning >=10 days, >=7 at/after onset spanning
     >=14 days, with slack for onset error); otherwise insufficient_data.
"""

import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")
CHANGES = ("sustained_rise", "step_stable", "spike_recovery")

LOG3 = math.log(3.0)          # glitch deviation, in log units (~x2.7)
GAP_RATIO = 1.5               # floor split needs a >1.5x log gap
FLOOR_RATIO = 0.30            # floor median < 30% of active median
FLOOR_EXTREME = 0.10          # ... or < 10% even when not interleaved
FLOOR_MIN_FRAC = 0.08         # floor cluster must hold >=8% of readings
MIN_CHANGE = 0.12             # smallest log change worth calling a change
KINK_MARGIN = 1.05            # latest split within 5% of best SSE wins
TAIL_DAYS = 7.0               # rule C tail window


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def pct(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    i = int(q * (len(s) - 1))
    return s[i]


def wmean(pairs):
    """Weighted mean of (value, weight) pairs."""
    sw = sum(w for _, w in pairs)
    if sw <= 0:
        return 0.0
    return sum(v * w for v, w in pairs) / sw


def detect_floor(t, vals):
    """Boolean mask: True where a reading is a low inactive floor reading.

    A floor cluster is a tight low group separated from the active values
    by a large multiplicative gap, either interleaved in time with active
    readings (inactive periods scattered through the series) or at an
    extreme ratio (<10% of the active median, e.g. a long leading
    inactive stretch).  Candidate gaps are tried in ascending threshold
    order, so the lowest split (the floor) is taken before any higher
    level shift; a gap whose upper group holds fewer than 3 readings is
    a glitch, not a level.  Splits repeat while a valid low cluster
    remains.
    """
    n = len(vals)
    floor = [False] * n
    active = list(range(n))
    for _ in range(3):
        if len(active) < 8:
            break
        av = sorted(vals[i] for i in active)
        cands = []
        for k in range(len(av) - 1):
            if av[k] <= 0:
                continue
            r = av[k + 1] / av[k]
            if r > GAP_RATIO:
                cands.append((av[k], r))
        cands.sort()
        split = False
        for thresh, _r in cands:
            low = [vals[i] for i in active if vals[i] <= thresh]
            high = [vals[i] for i in active if vals[i] > thresh]
            # the upper group must be a real level, not 1-3 glitch
            # readings sitting above a gap
            if not low or len(high) < max(4, 0.05 * len(active)):
                continue
            if median(low) >= FLOOR_RATIO * median(high):
                continue
            if len(low) < max(3, FLOOR_MIN_FRAC * len(active)):
                continue
            low_t = [t[i] for i in active if vals[i] <= thresh]
            high_t = [t[i] for i in active if vals[i] > thresh]
            overlap = min(max(low_t), max(high_t)) - max(min(low_t),
                                                         min(high_t))
            span = max(max(low_t), max(high_t)) - min(min(low_t),
                                                      min(high_t))
            interleaved = span > 0 and overlap > 0.05 * span
            extreme = median(low) < FLOOR_EXTREME * median(high)
            if not interleaved and not extreme:
                continue
            for i in active:
                if vals[i] <= thresh:
                    floor[i] = True
            active = [i for i in active if vals[i] > thresh]
            split = True
            break
        if not split:
            break
    return floor


def detect_glitches(y, active):
    """Indices (into the full arrays) that are isolated glitches.

    A reading is a glitch when it deviates by more than LOG3 from the
    median of its neighbours on BOTH sides, so genuine steps (which agree
    with one side) are never flagged.  Glitches still count as active
    readings for rules A/B; they are only excluded from level estimates.
    """
    glitch = set()
    m = len(active)
    for pos, i in enumerate(active):
        if pos < 1 or pos > m - 2:
            continue
        left = [y[j] for j in active[max(0, pos - 4):pos]]
        right = [y[j] for j in active[pos + 1:pos + 5]]
        if len(left) < 2 or len(right) < 2:
            continue
        if (abs(y[i] - median(left)) > LOG3
                and abs(y[i] - median(right)) > LOG3):
            glitch.add(i)
    return glitch


def make_bins(t, y, idx):
    """Robust binned log-levels: (time, level, weight) per bin."""
    if not idx:
        return []
    t0, t1 = t[idx[0]], t[idx[-1]]
    nb = min(40, max(10, len(idx) // 3))
    span = t1 - t0
    width = span / nb if span > 0 else 1.0
    if width <= 0:
        width = 1.0
    buckets = {}
    for i in idx:
        b = int((t[i] - t0) / width)
        if b >= nb:
            b = nb - 1
        buckets.setdefault(b, []).append(i)
    bins = []
    for b in sorted(buckets):
        ii = buckets[b]
        bins.append((median([t[i] for i in ii]),
                     median([y[i] for i in ii]),
                     float(len(ii))))
    return bins


def sigma_diff(bins):
    """Noise scale from successive bin differences (robust to shifts)."""
    if len(bins) < 3:
        return 0.0
    diffs = [abs(bins[k + 1][1] - bins[k][1]) for k in range(len(bins) - 1)]
    return 1.4826 * median(diffs) / math.sqrt(2.0)


def drop_outlier_bins(bins, sig):
    """Drop bins that are isolated peaks (restart transients).

    A bin is dropped when its level exceeds BOTH immediate neighbours
    by more than max(0.08, 3 sigma).  A genuine step or spike survives:
    its bins agree with at least one neighbour.  The global maximum bin
    is never dropped: a short spike can occupy a single bin, and its
    peak is the series maximum.
    """
    if len(bins) < 4:
        return bins
    thr = max(0.08, 3.0 * sig)
    peak_i = max(range(len(bins)), key=lambda k: bins[k][1])
    keep = []
    for k, (bt, bl, w) in enumerate(bins):
        if k != peak_i and 0 < k < len(bins) - 1:
            if bl - bins[k - 1][1] > thr and bl - bins[k + 1][1] > thr:
                continue
        keep.append((bt, bl, w))
    return keep if len(keep) >= 6 else bins


def fit_change(bins):
    """Two-model change-point fit of binned levels.

    At every split, a step model (flat/flat) and a rise model
    (flat/linear with free intercept) are fitted; the better of the two
    is that split's score.  Among splits within KINK_MARGIN of the best
    score, the latest wins.  Returns a dict or None.
    """
    B = len(bins)
    if B < 6:
        return None
    flat = wmean([(bl, w) for _, bl, w in bins])
    sse0 = sum(w * (bl - flat) ** 2 for _, bl, w in bins)
    cands = []
    for c in range(2, B - 2):
        pre, post = bins[:c], bins[c:]
        if len(post) < 3:
            continue
        a = wmean([(bl, w) for _, bl, w in pre])
        sse_pre = sum(w * (bl - a) ** 2 for _, bl, w in pre)
        b = wmean([(bl, w) for _, bl, w in post])
        sse_step = sse_pre + sum(w * (bl - b) ** 2 for _, bl, w in post)
        sw = sum(w for _, _, w in post)
        mt = sum(bt * w for bt, _, w in post) / sw
        ml = sum(bl * w for _, bl, w in post) / sw
        num = sum(w * (bt - mt) * (bl - ml) for bt, bl, w in post)
        den = sum(w * (bt - mt) ** 2 for bt, _, w in post)
        slope = num / den if den > 0 else 0.0
        inter = ml - slope * mt
        sse_rise = sse_pre + sum(w * (bl - (inter + slope * bt)) ** 2
                                 for bt, bl, w in post)
        if sse_step <= sse_rise:
            model, sse = "step", sse_step
        else:
            model, sse = "rise", sse_rise
        cands.append({"c": c, "t": bins[c][0], "a": a, "b": b,
                      "slope": slope, "inter": inter, "model": model,
                      "sse": sse, "sse0": sse0})
    if not cands:
        return None
    best_sse = min(cd["sse"] for cd in cands)
    late = [cd for cd in cands if cd["sse"] <= best_sse * KINK_MARGIN]
    best = max(late, key=lambda cd: cd["c"])
    best["peak"] = max(bl for _, bl, _ in bins[best["c"]:])
    last = bins[-3:] if len(bins) >= 3 else bins[-1:]
    best["end"] = wmean([(bl, w) for _, bl, w in last])
    best["post_level"] = wmean([(bl, w) for _, bl, w in bins[best["c"]:]])
    best["sigma"] = sigma_diff(bins)
    return best


def spike_scan(bins, t, y, clean, thresh):
    """Localised elevation that recovers toward the earlier baseline.

    Returns a dict with base/peak levels and the elevated readings, or
    None.  A spike must be big, must recover most of the way, and its
    elevated readings must form one compact block (not cycles scattered
    through the series).
    """
    if len(bins) < 8 or len(clean) < 10:
        return None
    levels = [bl for _, bl, _ in bins]
    base = pct(levels, 0.25)
    # peak from a sliding 3-reading median, not bins and not raw
    # readings: a wide bin straddling a gap dilutes a short spike, while
    # a lone heavy-tail reading would poison a reading percentile
    if len(clean) >= 3:
        peak = max(median([y[clean[p]], y[clean[p + 1]], y[clean[p + 2]]])
                   for p in range(len(clean) - 2))
    else:
        peak = max(levels)
    if peak - base <= max(0.25, thresh):
        return None
    # end level: bins in the last 20% of the time span (not the last
    # bins by index: a long gap can put the spike among them).
    t_first, t_last = bins[0][0], bins[-1][0]
    late = [b for b in bins if b[0] >= t_last - 0.2 * (t_last - t_first)]
    if not late:
        late = [bins[-1]]
    end = wmean([(bl, w) for _, bl, w in late])
    # recovery as a fraction of the elevation, in amplitude (not log)
    # space: "recovers fully/mostly" is about the level, not its log
    if (math.exp(peak) - math.exp(end)) / (math.exp(peak)
                                           - math.exp(base)) < 0.55:
        return None
    cut = base + 0.5 * (peak - base)
    above = [i for i in clean if y[i] > cut]
    if len(above) < 3:
        return None
    # keep the one contiguous block (gaps <= 7 days) with the highest
    # median level: the global-max reading can be a heavy-tail outlier
    # elsewhere, so the peak reading must not pick the cluster.
    clusters = []
    cur = [above[0]]
    for i in above[1:]:
        if t[i] - t[cur[-1]] > 7.0:
            clusters.append(cur)
            cur = [i]
        else:
            cur.append(i)
    clusters.append(cur)
    elev = max(clusters,
               key=lambda cl: (len(cl), median([y[i] for i in cl])))
    # a recurring operating level visits the high level in several
    # separated blocks; a spike is one block only.  A block counts as
    # another visit only when its level sits above the midpoint between
    # the peak and the recovered end level: blocks near the end level
    # are the recovery itself, not a recurring level.  Lone readings
    # above the cut are heavy tails, not a level, so they do not count.
    mid = 0.5 * (peak + end)
    others = sum(len(cl) for cl in clusters
                 if cl is not elev and len(cl) >= 2
                 and median([y[i] for i in cl]) > mid)
    if others >= 3:
        return None
    if len(elev) < 3:
        return None
    if t[elev[-1]] - t[elev[0]] < 2.0:
        return None
    span = t[clean[-1]] - t[clean[0]]
    if span > 0 and t[elev[-1]] - t[elev[0]] > 0.35 * span:
        return None
    return {"base": base, "peak": peak, "end": end, "elev": elev}


def refine_onset(t, y, clean, bins, kink_t, sigma, margin_kind="rise",
                 search_back=21.0):
    """First reading that departs from every level seen well before the
    change, and stays up; falls back to the kink-time midpoint.

    The reference level is the 90th percentile of bin levels more than
    10 days before the kink, so recurring operating levels and restart
    transients seen earlier do not trigger an early onset.  A step needs
    a high margin (its signal is the abrupt jump, so the threshold must
    sit near the new level); a gradual rise needs a low one (its signal
    is the first departure from baseline).  A spike is localised, so its
    search window is short: the onset sits at the spike, not weeks
    before it.
    """
    ref = [bl for bt, bl, _ in bins if bt < kink_t - 10.0]
    if len(ref) < 3:
        ref = [bl for bt, bl, _ in bins if bt < kink_t]
    if not ref:
        ref = [bl for _, bl, _ in bins]
    a_hi = pct(ref, 0.90)
    diffs = [abs(ref[k + 1] - ref[k]) for k in range(len(ref) - 1)]
    sig = (1.4826 * median(diffs) / math.sqrt(2.0)) if diffs else sigma
    if margin_kind == "step":
        margin = max(0.15, 2.0 * sig)
    else:
        margin = max(0.05, 1.5 * sig)
    thr = a_hi + margin
    thr_half = a_hi + 0.5 * margin
    start = kink_t - search_back
    cand = [i for i in clean if t[i] >= start]
    for pos, i in enumerate(cand):
        if y[i] <= thr:
            continue
        # persistence is judged by the readings AFTER the candidate:
        # a lone peak must not validate itself
        nxt = [y[j] for j in cand[pos + 1:pos + 6]]
        if len(nxt) >= 3 and median(nxt) > thr_half:
            prev = [j for j in clean if t[j] < t[i]]
            if prev:
                return 0.5 * (t[prev[-1]] + t[i])
            return t[i]
    before = [i for i in clean if t[i] < kink_t]
    after = [i for i in clean if t[i] >= kink_t]
    if before and after:
        return 0.5 * (t[before[-1]] + t[after[0]])
    if after:
        return t[after[0]]
    if before:
        return t[before[-1]]
    return kink_t


def tail_departure(t, y, active, clean, glitch):
    """Rule C: clear upward departure only at the very end.

    Returns True when the last 2-5 elevated active readings (glitches
    excluded) sit within 7 days of the midpoint between the last
    pre-departure active reading and the first elevated tail reading.
    """
    if len(clean) < 10:
        return False
    cut = t[clean[0]] + 0.7 * (t[clean[-1]] - t[clean[0]])
    early = [y[i] for i in clean if t[i] <= cut]
    if len(early) < 8:
        return False
    base = median(early)
    sig = 1.4826 * median([abs(v - base) for v in early])
    thresh = max(MIN_CHANGE, 4.0 * sig)
    tail = []
    skipped = 0
    for i in reversed(clean):
        if y[i] > base + thresh:
            tail.append(i)
        elif skipped < 1 and tail:
            skipped += 1
        else:
            break
    if not 2 <= len(tail) <= 5:
        return False
    tail = sorted(tail)
    first_elev = tail[0]
    pre = [t[i] for i in active if t[i] < t[first_elev]]
    if not pre:
        return False
    mid = 0.5 * (pre[-1] + t[first_elev])
    if t[active[-1]] - mid >= TAIL_DAYS:
        return False
    # exclusions: restart transient (tail decays back), return to an
    # earlier high regime (tail level was seen before), lone glitch.
    tail_level = median([y[i] for i in tail])
    if pct(early, 0.95) >= tail_level - max(0.10, 2.0 * sig):
        return False
    if y[tail[-1]] < y[tail[0]] - 0.5 * (y[tail[0]] - base):
        return False
    return True


def confirmed(active_t, onset):
    """Change confirmation: support before and after the onset."""
    pre_n = sum(1 for x in active_t if x < onset)
    pre_span = (onset - active_t[0]) if pre_n else 0.0
    post_n = sum(1 for x in active_t if x >= onset)
    post_span = (active_t[-1] - onset) if post_n else 0.0
    return (pre_n >= 5 and pre_span >= 8.0
            and post_n >= 6 and post_span >= 12.0)


def classify(t, vals):
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    y = [math.log(v) if v > 0 else 0.0 for v in vals]
    floor = detect_floor(t, vals)
    active = [i for i in range(n) if not floor[i]]
    # Rule A: fewer than 15 active readings.
    if len(active) < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days.
    if t[active[-1]] - t[active[0]] < 14.0:
        return "insufficient_data", None
    glitch = detect_glitches(y, active)
    clean = [i for i in active if i not in glitch]
    if len(clean) < 8:
        return "insufficient_data", None
    bins = make_bins(t, y, clean)
    if len(bins) < 6:
        return "no_change", None
    sig = sigma_diff(bins)
    bins = drop_outlier_bins(bins, sig)
    sig = sigma_diff(bins)
    thresh = max(0.10, 2.0 * sig)
    active_t = [t[i] for i in active]

    # --- spike first: it is the most distinctive shape -------------
    spike = spike_scan(bins, t, y, clean, thresh)
    if spike is not None:
        first_bin_t = min(t[i] for i in spike["elev"])
        onset = refine_onset(t, y, clean, bins, first_bin_t, sig, "rise",
                             7.0)
        if confirmed(active_t, onset):
            return "spike_recovery", onset

    # --- step / sustained rise --------------------------------------
    kink = fit_change(bins)
    if kink is not None:
        mag = kink["post_level"] - kink["a"]
        change = mag > thresh and kink["sse"] <= 0.85 * kink["sse0"]
        if change:
            post = bins[kink["c"]:]
            half = max(1, len(post) // 2)
            first_half = wmean([(bl, w) for _, bl, w in post[:half]])
            last_q = post[-max(1, len(post) // 4):]
            last_third = wmean([(bl, w) for _, bl, w in last_q])
            rise_total = kink["slope"] * (bins[-1][0] - kink["t"])
            slope_gate = max(0.20, 2.5 * sig)
            level_gate = max(0.08, 2.0 * sig)
            if kink["model"] == "step" or rise_total < slope_gate or \
                    last_third - first_half < level_gate:
                label = "step_stable"
            else:
                label = "sustained_rise"
            onset = refine_onset(t, y, clean, bins, kink["t"], sig,
                                 "step" if label == "step_stable"
                                 else "rise")
            if confirmed(active_t, onset):
                return label, onset
            # a change was seen but cannot be confirmed
            return "insufficient_data", None

    # --- no confirmed change: rule C, else no_change ----------------
    if tail_departure(t, y, active, clean, glitch):
        return "insufficient_data", None
    return "no_change", None


def process(indir, outdir):
    names = sorted(fn for fn in os.listdir(indir) if fn.endswith(".in"))
    for fn in names:
        stem = fn[:-3]
        with open(os.path.join(indir, fn), "r", encoding="utf-8") as f:
            data = json.load(f)
        ts = data["timestamps"]
        vs = data["values"]
        label, onset = classify(ts, vs)
        if label in CHANGES:
            if onset is None:
                onset = ts[0]
            onset = min(max(onset, ts[0]), ts[-1])
            onset = round(float(onset), 4)
        else:
            onset = None
        out = {"label": label, "onset_time": onset}
        os.makedirs(outdir, exist_ok=True)
        with open(os.path.join(outdir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out, separators=(",", ":")) + "\n")


def main():
    indir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if not os.path.isdir(indir):
        sys.stderr.write("no input dir: %s\n" % indir)
        return 1
    process(indir, outdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
