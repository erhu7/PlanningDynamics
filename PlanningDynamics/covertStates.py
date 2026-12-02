"""
Single-neuron activity around covert planning states (Fig. 5b, c).

1. compute_lono_posteriors: leave-one-neuron-out (LONO) plan vs. choice decoders (slow) -> data/LONO_posteriors/
2. save_state_table: per-neuron covert states from the LONO decoders -> data/covert_state_tables/
3. build_cache: null draws (random choice-fixation times) and raw spike trains -> data/covert_state_cache/
4. binned_test (Fig. 5c) / sliding_test (Fig. 5b): covert states vs. null, per neuron and null resample

    cache = load_cache(fname)
    res = binned_test(cache, bins=[(-700, -350), (-350, 0), (0, 350), (350, 700)],
                      state_query="duration >= 60 & full_window")
    p = correct_pvalues(res["p"], "bonferroni")   # (n_iters, n_neurons, n_bins)
"""
import os
import pickle
from copy import deepcopy

import numpy as np
import pandas as pd
from scipy.stats import norm
from tqdm import tqdm

from PlanningDynamics import utils
from PlanningDynamics import bootstrapPosteriors as bP

LONO_DIR = utils.DATA_DIR / "LONO_posteriors"
CACHE_DIR = utils.DATA_DIR / "covert_state_cache"
W = 750  # half-width (ms) of the window stored around each covert-state onset / null time


def _session_name(fname):
    return os.path.basename(fname).split(".")[0]


# ----------------------------------------------------------------------------------------
# 1. Leave-one-neuron-out decoder posteriors
# ----------------------------------------------------------------------------------------
def lono_posteriors_path(fname):
    return LONO_DIR / f"{_session_name(fname)}_LONO_state_posteriors.pkl"


def bootstrap_leave_one_neuron_out(data, Xy_func, n_bootstraps, n_samples_per_class):
    """Plan vs. choice posteriors for every neuron, from bootstrapped decoders trained without that neuron.
    Returns {neuron: {trial: (n_timepoints, 2) array of [mean, sd] across bootstraps of P(plan)}}, 10 ms steps."""
    X, y, X_by_trial = Xy_func(data)
    trials = data.trial_df.query("trialerror == 0").trial.values
    n_classes = len(np.unique(y))
    n_neurons = X.shape[1]
    posteriors = {}
    step_size = 10
    for minibatch in tqdm(bP.batch_trials(trials, 10)):
        train_idx = bP.train_idx_for_minibatch(X_by_trial, minibatch)
        X_boot, y_boot = bP.bootstrap_distribution(X[train_idx], y[train_idx], n_bootstraps=n_bootstraps,
                                                   n_samples_per_class=n_samples_per_class)
        for neuron in range(n_neurons):
            posteriors.setdefault(neuron, {})
            loo_idx = (np.arange(n_neurons) != neuron).flatten()
            models = []
            for j in range(n_bootstraps):
                model = bP.make_classifier()
                model.fit(X_boot[j, :, loo_idx].T, y_boot)
                models.append(deepcopy(model))
            for trial in minibatch:
                t = np.arange(0, data.trial_spikes[trial].neural.shape[0], step_size).astype(np.int16)
                X_trial = utils.matrix_square_window(data.trial_spikes[trial].neural, [75, 75], step_size)
                trial_post = np.zeros([n_bootstraps, len(t), n_classes])
                for j in range(n_bootstraps):
                    trial_post[j, ...] = models[j].predict_proba(X_trial[:, loo_idx])
                posteriors[neuron][trial] = np.vstack([trial_post[..., 1].mean(axis=0),
                                                       trial_post[..., 1].std(axis=0)]).T
    return posteriors


def compute_lono_posteriors(fname, n_bootstraps=100, n_samples_per_class=1000, overwrite=False):
    """Compute and save the LONO posteriors of one session (slow: run overnight on a large machine)."""
    from PlanningDynamics.dataClass import nwbWrapper
    path = lono_posteriors_path(fname)
    if path.exists() and not overwrite:
        return path
    data = nwbWrapper(fname, region="OFC")
    post = bootstrap_leave_one_neuron_out(data, bP.data_for_state_model, n_bootstraps, n_samples_per_class)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(post, f, protocol=pickle.HIGHEST_PROTOCOL)
    return path


# ----------------------------------------------------------------------------------------
# 2. Cache: covert states, null draws and raw spike trains per neuron
# ----------------------------------------------------------------------------------------
def cache_path(fname):
    return CACHE_DIR / f"{_session_name(fname)}_covert_state_cache.pkl"


def _windows(S, centers, w, e_lo, e_hi, lo=None, hi=None):
    """Spike counts of sorted global spike times S in [center - w + e_lo, center - w + e_hi), optionally
    restricted to global [lo, hi). centers: any shape -> (*centers.shape, len(e_lo))."""
    shape = np.shape(centers)
    centers = np.asarray(centers, dtype=np.int64).reshape(-1, 1)
    a = centers - w + np.asarray(e_lo, dtype=np.int64)[None, :]
    b = centers - w + np.asarray(e_hi, dtype=np.int64)[None, :]
    if lo is not None:
        lo = np.asarray(lo, dtype=np.int64).reshape(-1, 1)
        hi = np.asarray(hi, dtype=np.int64).reshape(-1, 1)
        a, b = np.clip(a, lo, hi), np.clip(b, lo, hi)
    return (np.searchsorted(S, b) - np.searchsorted(S, a)).reshape(shape + (len(e_lo),))


STATE_TABLE_DIR = utils.DATA_DIR / "covert_state_tables"
STATE_COLUMNS = ["unit", "trial", "state_on", "state_off", "duration", "step", "current_value", "dist",
                 "ml_start_time"]


def state_table_path(fname):
    return STATE_TABLE_DIR / f"{_session_name(fname)}_LONO_covert_states.csv.gz"


def _trial_info(data, trial, w=W):
    """Per-trial quantities used for state detection and for drawing null times."""
    _d = data.trial_spikes[trial]
    n_time = _d.neural.shape[0]
    steps = data.choice_df.query("trial == @trial")
    ts = utils.trial_ts(_d)
    start = int(ts["ml_start_time"])
    ct = np.concatenate([np.arange(a, b) for a, b in zip((steps.fix_on - start).values,
                                                          (steps.fix_off - start).values)])
    ct = ct[ct < ts["reward"] - 500]
    ct = ct[(ct >= w) & (ct + w <= n_time)]
    gd = steps["graph_distance"].values
    return dict(n_time=n_time, timesteps=np.arange(0, n_time, 10).astype(np.int64),
                step_on=steps["fix_on"].values - ts["ml_start_time"],
                step_off=steps["fix_off"].values - ts["ml_start_time"],
                choice_times=ct.astype(np.int64), graph_distance=gd,
                current_value=4 - np.clip(gd, 0, 3), ml_start_time=ts["ml_start_time"])


def lono_covert_states(fname, data=None, posteriors=None, prob_threshold=0.5, duration_threshold=3,
                       overlap_threshold=0.75):
    """
    Covert planning states of every neuron, detected with the LONO decoder that excludes that neuron: 95% CI lower
    bound of P(plan) > prob_threshold for >= duration_threshold 10-ms steps, overlapping a choice fixation by
    >= overlap_threshold. Returns one DataFrame (STATE_COLUMNS); times in ms from trial start.
    """
    from PlanningDynamics.dataClass import nwbWrapper
    data = nwbWrapper(fname, region="OFC") if data is None else data
    if posteriors is None:
        with open(lono_posteriors_path(fname), "rb") as f:
            posteriors = pickle.load(f)
    trials = data.trial_df.query("trialerror == 0").trial.values
    info = {trial: _trial_info(data, trial) for trial in trials}
    rows = []
    for unit in range(data.n_cells):
        for trial in trials:
            inf, post = info[trial], posteriors[unit][trial]
            states = bP.find_states(post[:, 0] - 1.96 * post[:, 1], prob_threshold=prob_threshold,
                                    duration_threshold=duration_threshold, step_size=1)
            if states is None:
                continue
            states = inf["timesteps"][states]
            dur = (states[:, 1] - states[:, 0]).reshape(-1, 1)
            overlap = np.maximum(0, np.minimum(states[:, [1]], inf["step_off"][None, :])
                                 - np.maximum(states[:, [0]], inf["step_on"][None, :]))
            sid, fid = np.where(overlap.astype(float) / dur >= overlap_threshold)
            for s, fx in zip(sid, fid):
                rows.append((unit, trial, int(states[s, 0]), int(states[s, 1]), int(dur[s, 0]), int(fx),
                             inf["current_value"][fx], inf["graph_distance"][fx], inf["ml_start_time"]))
    return pd.DataFrame(rows, columns=STATE_COLUMNS)


def save_state_table(fname, overwrite=False, **kwargs):
    """Write the per-neuron covert-state table of one session."""
    path = state_table_path(fname)
    if path.exists() and not overwrite:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    lono_covert_states(fname, **kwargs).to_csv(path, index=False)
    return path


def load_state_table(fname):
    return pd.read_csv(state_table_path(fname))


def build_cache(fname, n_iters=1000, w=W, seed=0, states=None):
    """
    Covert states, null draws and spike trains for every neuron of one session.

    states: per-neuron covert-state table; default load_state_table(fname), else detected from the LONO posteriors.
    Null draws: a random correct trial, then a random time in one of its choice fixations (>= w ms after trial start,
    < reward - 500 ms); one per covert state per iteration.
    """
    from PlanningDynamics.dataClass import nwbWrapper
    rng = np.random.default_rng(seed)
    data = nwbWrapper(fname, region="OFC")
    if states is None:
        states = (load_state_table(fname) if state_table_path(fname).exists()
                  else lono_covert_states(fname, data=data))

    trials = data.trial_df.query("trialerror == 0").trial.values
    n_cells = data.n_cells

    # per-trial information + all spikes on one concatenated time axis
    info, spikes = {}, [[] for _ in range(n_cells)]
    offsets = np.zeros(len(trials), dtype=np.int64)
    lengths = np.zeros(len(trials), dtype=np.int64)
    off = 0
    for k, trial in enumerate(trials):
        _d = data.trial_spikes[trial]
        info[trial] = _trial_info(data, trial, w)
        n_time = info[trial]["n_time"]
        offsets[k], lengths[k] = off, n_time
        tt, cc = np.nonzero(_d.neural)
        mult = _d.neural[tt, cc].astype(np.int64)
        tt, cc = np.repeat(tt, mult), np.repeat(cc, mult)
        order = np.argsort(cc, kind="stable")
        tt, cc = tt[order], cc[order]
        bounds = np.searchsorted(cc, np.arange(n_cells + 1))
        for u in range(n_cells):
            spikes[u].append(tt[bounds[u]:bounds[u + 1]] + off)
        off += n_time
    spikes = [np.concatenate(s).astype(np.int32) for s in spikes]
    trial_pos = {trial: k for k, trial in enumerate(trials)}

    n_ct = np.array([len(info[t]["choice_times"]) for t in trials])
    usable = np.flatnonzero(n_ct > 0)
    ct_flat = np.concatenate([offsets[k] + info[t]["choice_times"] for k, t in enumerate(trials)])
    ct_start = np.concatenate([[0], np.cumsum(n_ct)[:-1]])

    by_unit = {u: g.drop(columns="unit").reset_index(drop=True) for u, g in states.groupby("unit")}
    empty = pd.DataFrame(columns=STATE_COLUMNS[1:])

    units = []
    for unit in tqdm(range(n_cells), desc=_session_name(fname)):
        meta = by_unit.get(unit, empty).copy()
        n = len(meta)
        k = np.array([trial_pos[t] for t in meta.trial.values], dtype=np.int64)
        on = meta.state_on.values.astype(np.int64)
        meta["center"] = (offsets[k] + on).astype(np.int32)        # global time of state onset
        meta["trial_start"] = offsets[k].astype(np.int32)          # global [start, stop) of its trial
        meta["trial_stop"] = (offsets[k] + lengths[k]).astype(np.int32)
        meta["full_window"] = (on >= w) & (on + w <= lengths[k])    # +/- w ms fits inside the trial
        ti = usable[rng.integers(0, len(usable), n_iters * n)]
        ci = rng.integers(0, n_ct[ti])
        boot_centers = ct_flat[ct_start[ti] + ci].astype(np.int32).reshape(n_iters, n)
        units.append(dict(unit=unit, n_states=n, meta=meta, boot_centers=boot_centers))

    params = dict(fname=os.path.basename(fname), sbj=data.sbj, session=data.session, w=w, n_iters=n_iters,
                  seed=seed, n_cells=n_cells)
    return dict(params=params, units=units, spikes=spikes, trials=trials,
                trial_offsets=offsets, trial_lengths=lengths)


def save_cache(fname, overwrite=False, **kwargs):
    path = cache_path(fname)
    if path.exists() and not overwrite:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    cache = build_cache(fname, **kwargs)
    with open(path, "wb") as f:
        pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_cache(fname):
    with open(cache_path(fname), "rb") as f:
        return pickle.load(f)


# ----------------------------------------------------------------------------------------
# raw spikes back out of the cache
# ----------------------------------------------------------------------------------------
def covert_spikes(cache, unit, rows=None):
    """(n_states, 2w) spikes aligned to each covert-state onset (index w = onset); zero outside the trial."""
    w = cache["params"]["w"]
    meta = cache["units"][unit]["meta"]
    meta = meta if rows is None else meta.iloc[rows]
    e = np.arange(2 * w)
    return _windows(cache["spikes"][unit], meta.center.values, w, e, e + 1,
                    meta.trial_start.values, meta.trial_stop.values).astype(np.uint8)


def null_spikes(cache, unit, iters=0, n=None):
    """(len(iters), n, 2w) spikes around the null draws of the given bootstrap iterations."""
    w = cache["params"]["w"]
    C = cache["units"][unit]["boot_centers"][np.atleast_1d(iters)]
    C = C if n is None else C[:, :n]
    e = np.arange(2 * w)
    return _windows(cache["spikes"][unit], C, w, e, e + 1).astype(np.uint8)


# ----------------------------------------------------------------------------------------
# 3. Tests
# ----------------------------------------------------------------------------------------
def sample_times(n_time, step_size):
    return np.arange(0, n_time, step_size) + step_size // 2


def _edges(n_time, window_size, t):
    return np.clip(t - window_size, 0, n_time), np.clip(t + window_size + 1, 0, n_time)


def smooth_rates(D, window_size, step_size=None, t=None):
    """Firing rate (Hz) in a boxcar of half-width window_size around sample points t, along the last axis
    (equivalent to utils.movmean(D, window_size)[:, t] * 1000)."""
    n_time = D.shape[-1]
    t = sample_times(n_time, step_size) if t is None else t
    cs = np.zeros(D.shape[:-1] + (n_time + 1,))
    np.cumsum(D, axis=-1, out=cs[..., 1:])
    lo, hi = _edges(n_time, window_size, t)
    return (cs[..., hi] - cs[..., lo]) / (hi - lo) * 1000


def ttest_counts(X, R, equal_var=True):
    """Two-sided independent-samples t-test per column. X: (n1, T), R: (B, n2, T) -> p: (B, T).
    Identical to scipy.stats.ttest_ind(X, R[b], axis=0, equal_var=equal_var).pvalue."""
    from scipy.stats import t as t_dist
    X, R = np.asarray(X, float), np.asarray(R, float)
    n1, n2 = X.shape[0], R.shape[1]
    m1, m2 = X.mean(0)[None], R.mean(1)
    v1, v2 = X.var(0, ddof=1)[None], R.var(1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        if equal_var:
            df = n1 + n2 - 2
            se = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / df * (1 / n1 + 1 / n2))
        else:
            a, b = v1 / n1, v2 / n2
            se = np.sqrt(a + b)
            df = (a + b) ** 2 / (a ** 2 / (n1 - 1) + b ** 2 / (n2 - 1))
        return 2 * t_dist.sf(np.abs((m1 - m2) / se), df)


def mannwhitney_counts(X, R):
    """Two-sided Mann-Whitney U per column for integer data (asymptotic, tie- and continuity-corrected, as
    scipy.stats.mannwhitneyu uses for n > 8). X: (n1, T), R: (B, n2, T) -> p: (B, T)."""
    X, R = np.asarray(X, np.int64), np.asarray(R, np.int64)
    n1, T = X.shape
    B, n2, _ = R.shape
    K = int(max(X.max(initial=0), R.max(initial=0))) + 1
    tK = np.arange(T) * K
    hX = np.bincount((X + tK).ravel(), minlength=T * K).reshape(T, K).astype(float)
    hR = np.bincount((R + tK + (np.arange(B) * T * K)[:, None, None]).ravel(),
                     minlength=B * T * K).reshape(B, T, K).astype(float)
    U1 = (hX[None] * (np.cumsum(hR, -1) - hR + 0.5 * hR)).sum(-1)
    n = n1 + n2
    tc = hX[None] + hR
    s = np.sqrt(n1 * n2 / 12 * ((n + 1) - (tc ** 3 - tc).sum(-1) / (n * (n - 1))))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (np.maximum(U1, n1 * n2 - U1) - n1 * n2 / 2 - 0.5) / s
        return np.clip(2 * norm.sf(z), 0, 1)


TESTS = {"ttest": lambda X, R: ttest_counts(X, R, True),
         "welch": lambda X, R: ttest_counts(X, R, False),
         "mannwhitneyu": mannwhitney_counts}


def _units_and_rows(cache, units, state_query):
    ids = range(cache["params"]["n_cells"]) if units is None else units
    for j, unit in enumerate(ids):
        u = cache["units"][unit]
        rows = (np.arange(u["n_states"]) if state_query is None
                else np.flatnonzero(u["meta"].eval(state_query).values))
        yield j, unit, u, rows


def binned_test(cache, bins=((-700, -350), (-350, 0), (0, 350), (350, 700)), test="ttest", state_query=None,
                n_iters=None, units=None, chunk=200):
    """
    Covert states vs. null times in bins [start, stop) ms from state onset, per neuron and null resample.
    Uses spike counts (equal-width bins, so equivalent to rates). With state_query, the null uses the first n_selected
    draws. Returns dict(p=(n_iters, n_neurons, n_bins), n_states).
    """
    fn = TESTS[test]
    w = cache["params"]["w"]
    n_iters = cache["params"]["n_iters"] if n_iters is None else n_iters
    bins = np.asarray(bins, dtype=np.int64)
    e_lo, e_hi = bins[:, 0] + w, bins[:, 1] + w
    n_units = cache["params"]["n_cells"] if units is None else len(units)
    p = np.full((n_iters, n_units, len(bins)), np.nan)
    n_used = np.zeros(n_units, dtype=int)
    for j, unit, u, rows in _units_and_rows(cache, units, state_query):
        n = n_used[j] = len(rows)
        if n == 0:
            continue
        S, meta = cache["spikes"][unit], u["meta"].iloc[rows]
        X = _windows(S, meta.center.values, w, e_lo, e_hi, meta.trial_start.values, meta.trial_stop.values)
        for i0 in range(0, n_iters, chunk):
            it = np.arange(i0, min(i0 + chunk, n_iters))
            p[it, j] = fn(X, _windows(S, u["boot_centers"][it, :n], w, e_lo, e_hi))
    return dict(p=p, bins=bins, n_states=n_used)


def sliding_test(cache, window_size=50, step_size=10, test="ttest", state_query=None, n_iters=1, units=None,
                 chunk=100):
    """Covert states vs. null times in a sliding boxcar window (half-width window_size ms, step step_size ms).
    Returns dict(p=(n_iters, n_neurons, n_t), t_ms=time from state onset, n_states)."""
    fn = TESTS[test]
    w = cache["params"]["w"]
    t = sample_times(2 * w, step_size)
    e_lo, e_hi = _edges(2 * w, window_size, t)
    n_units = cache["params"]["n_cells"] if units is None else len(units)
    p = np.full((n_iters, n_units, len(t)), np.nan)
    n_used = np.zeros(n_units, dtype=int)
    for j, unit, u, rows in _units_and_rows(cache, units, state_query):
        n = n_used[j] = len(rows)
        if n == 0:
            continue
        S, meta = cache["spikes"][unit], u["meta"].iloc[rows]
        X = _windows(S, meta.center.values, w, e_lo, e_hi, meta.trial_start.values, meta.trial_stop.values)
        for i0 in range(0, n_iters, chunk):
            it = np.arange(i0, min(i0 + chunk, n_iters))
            p[it, j] = fn(X, _windows(S, u["boot_centers"][it, :n], w, e_lo, e_hi))
    return dict(p=p, t_ms=t - w, n_states=n_used)


def fdr_bh(p, axis=-1):
    """Benjamini-Hochberg adjusted p-values along `axis` (as statsmodels multipletests 'fdr_bh'); NaN kept."""
    p = np.moveaxis(np.asarray(p, dtype=float), axis, -1)
    m = p.shape[-1]
    order = np.argsort(p, axis=-1)
    q = np.take_along_axis(p, order, axis=-1) * m / np.arange(1, m + 1)
    q = np.minimum(np.minimum.accumulate(q[..., ::-1], axis=-1)[..., ::-1], 1)
    out = np.empty_like(q)
    np.put_along_axis(out, order, q, axis=-1)
    out[np.isnan(p)] = np.nan
    return np.moveaxis(out, -1, axis)


def correct_pvalues(p, method="bonferroni", axis=-1):
    """Multiple-comparison correction along `axis`: 'bonferroni', 'fdr_bh' or None."""
    if method is None:
        return np.asarray(p, dtype=float)
    if method == "fdr_bh":
        return fdr_bh(p, axis=axis)
    if method == "bonferroni":
        p = np.asarray(p, dtype=float)
        return np.minimum(p * np.sum(~np.isnan(p), axis=axis, keepdims=True), 1)
    raise ValueError("method must be 'bonferroni', 'fdr_bh' or None")
