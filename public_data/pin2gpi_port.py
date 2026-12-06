#!/usr/bin/env python3
"""Python port of PIN2GPI (Ghislieri et al. 2025, J NeuroEng Rehabil 22:161, doi:10.1186/s12984-025-01683-z),
written for a head-to-head comparison only. It is NOT part of the gait_analysis.py software.

Source: PIN2GPI.m from https://github.com/Biolab-PoliTO/PIN2GPI (MATLAB, dated 07-02-2025; the repository has no
licence file, so its code is not copied here: this is an independent re-implementation of the published steps).

Steps, as in PIN2GPI.m and the paper's Methods:
  1. input channels amplitude-normalised to [0, 1] by the global maximum (paper: "normalized with respect to the
     global maximum between 0 and 1");
  2. per cluster (heel, 5th metatarsal head, 1st metatarsal head): mean of its channels, MATLAB smooth(.., 11);
  3. first derivative [0; diff], MATLAB smooth(..) with the default 5-sample span;
  4. maxima and minima of the derivative with findpeaks(.., 'MinPeakHeight', 0.01);
  5. activation window from each maximum to the largest-magnitude minimum before the next maximum; if there is
     none, the higher of the two maxima starts the window and the next minimum ends it (the last maximum opens
     no window, as in the MATLAB loop);
  6. 4-level phases: H heel only, F heel + forefoot, P forefoot only, S none (codes 1-4).
Gait-cycle rule of the paper (after Agostini et al.), used by the "+cycle" variant: a cycle runs from one initial
contact after swing to the next; with M = median cycle duration, a = 0.8, b = 1.2, cycles with only two
sub-phases and shorter than a*M are merged with the next one if the total stays <= b*M, then any cycle shorter
than a*M is merged with the next under the same condition.
"""
import numpy as np
from scipy.signal import find_peaks


def matlab_smooth(y, span=5):
    """MATLAB smooth(y, span), moving-average method: the window shrinks symmetrically near both ends."""
    y = np.asarray(y, float)
    n = y.size
    span = int(span)
    if span % 2 == 0:
        span -= 1
    h = (span - 1) // 2
    c = np.r_[0.0, np.cumsum(y)]
    i = np.arange(n)
    w = np.minimum(np.minimum(i, n - 1 - i), h)              # half-width available at each sample
    return (c[i + w + 1] - c[i - w]) / (2 * w + 1)


def matlab_findpeaks(y, min_height):
    """Local maxima above min_height; a flat peak is reported at its first sample (MATLAB behaviour)."""
    idx, prop = find_peaks(y, height=min_height, plateau_size=1)
    loc = prop["left_edges"]
    return y[loc], loc


def activation(sig_norm_mean):
    """Activation window (0/1 per sample) of one cluster, steps 2-5."""
    s = matlab_smooth(sig_norm_mean, 11)
    der = matlab_smooth(np.r_[0.0, np.diff(s)])              # default span 5
    max_pk, max_loc = matlab_findpeaks(der, 0.01)
    min_pk, min_loc = matlab_findpeaks(-der, 0.01)
    min_pk = -min_pk
    act = np.zeros(s.size, bool)
    for i in range(len(max_loc) - 1):
        cur, nxt = max_loc[i], max_loc[i + 1]
        v = np.where((min_loc > cur) & (min_loc < nxt))[0]
        if v.size:
            end = min_loc[v[np.argmax(np.abs(min_pk[v]))]]
        else:
            if max_pk[i] < max_pk[i + 1]:
                cur = nxt
            later = min_loc[min_loc > cur]
            if not later.size:
                continue                                      # MATLAB: empty range, nothing set
            end = later[0]
        act[cur:end] = True
    return act


def phases(data, clusters):
    """data: N x M channels (any non-negative scale); clusters: dict heel/head5/head1 -> list of column indices.
    Returns the 4-level signal (1 H, 2 F, 3 P, 4 S)."""
    x = np.clip(np.asarray(data, float), 0, None)
    gmax = x.max()
    x = x / gmax if gmax > 0 else x
    a = {k: activation(x[:, cols].mean(1)) for k, cols in clusters.items()}
    fore = a["head1"] | a["head5"]
    out = np.full(x.shape[0], 4)
    out[a["heel"] & ~fore] = 1
    out[a["heel"] & fore] = 2
    out[~a["heel"] & fore] = 3
    return out


def contact_events(ph):
    """Initial contacts (swing -> any stance phase) and final contacts (stance -> swing), as sample indices."""
    st = (ph != 4).astype(int)
    d = np.diff(np.r_[0, st, 0])
    return np.where(d == 1)[0], np.where(d == -1)[0]


def cycle_rule(ph, alpha=0.8, beta=1.2):
    """Initial contacts that start gait cycles after the paper's merging rule (indices)."""
    ic, _ = contact_events(ph)
    if len(ic) < 3:
        return ic
    starts = list(ic)

    def n_sub(a, b):                                          # distinct phase codes in the cycle [a, b)
        return len(np.unique(ph[a:b]))

    for only_two in (True, False):
        dur = np.diff(starts)
        M = np.median(dur)
        k = 0
        while k < len(starts) - 2:
            a, b, c = starts[k], starts[k + 1], starts[k + 2]
            short = (b - a) < alpha * M
            cond = short and (n_sub(a, b) == 2 if only_two else True)
            if cond and (c - a) <= beta * M:
                del starts[k + 1]                             # merge cycle k with the next one
                continue
            k += 1
    return np.array(starts)


def events(ph, fs, t0=0.0, cycles=False):
    """Heel strike and toe-off times (s). cycles=False: every swing->stance / stance->swing transition of the
    4-level signal (the released code has no further step). cycles=True: cycle starts after the paper's rule, and
    for each cycle the last stance->swing transition before the next cycle start."""
    ic, fc = contact_events(ph)
    if not cycles:
        return t0 + ic / fs, t0 + fc / fs
    st = cycle_rule(ph)
    to = []
    for k, a in enumerate(st):
        b = st[k + 1] if k + 1 < len(st) else len(ph)
        f = fc[(fc > a) & (fc <= b)]
        if f.size:
            to.append(f[-1])
    return t0 + st / fs, t0 + np.array(to, int) / fs
