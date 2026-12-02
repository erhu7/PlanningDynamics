"""
Microsaccade detection and Supplemental Fig. 14d-f.

Detection (Engbert & Kliegl 2003) in each choice fixation (1 kHz): 5-sample velocity, Gaussian smoothing (sigma = 3),
per-axis threshold of 6 median-based SDs, runs > 12 samples; microsaccades within 50 ms of fixation onset/offset dropped.

(d) microsaccade_table, goal_alignment_ttest
(e) covert_state_microsaccades, state_microsaccade_ttest
(f) fixation_microsaccade_table, fixation_onset_probability, sliding_ttest
"""
import numpy as np
import pandas as pd
from itertools import product
from scipy import stats
from scipy.ndimage import gaussian_filter1d

from PlanningDynamics import utils
from PlanningDynamics import bootstrapPosteriors as bP


# =====================================================================================================
# Detection
# =====================================================================================================
def velocity(a):
    """5-sample moving-window velocity; the first and last two samples copy their nearest valid neighbour."""
    future = np.vstack([np.roll(a, i) for i in (-2, -1)])
    past = np.vstack([np.roll(a, i) for i in (2, 1)])
    v = (future.sum(axis=0) - past.sum(axis=0)) / 6
    v[:2] = v[2]
    v[-2:] = v[-3]
    return v


def detect_microsaccade(x, y, sigma=3, lam=6, duration_threshold=12):
    """(n, 2) array of (start, end) sample indices of microsaccades in one eye trace, or None."""
    v = lambda a: gaussian_filter1d(velocity(a), sigma)
    v_x, v_y = v(x), v(y)
    thresh = lambda a: lam * np.sqrt(np.median(a ** 2) - np.median(a) ** 2)
    idx = (np.abs(v_x) >= thresh(v_x)) | (np.abs(v_y) >= thresh(v_y))
    seq = utils.find_consecutive_sequences(idx)
    if seq is None:
        return None
    return seq[seq[:, 1] - seq[:, 0] > duration_threshold]


def microsaccade_angle(x, y, ms_start_stop):
    """Direction (degrees) of the displacement from microsaccade onset to offset."""
    dx = x[ms_start_stop[1]] - x[ms_start_stop[0]]
    dy = y[ms_start_stop[1]] - y[ms_start_stop[0]]
    return np.rad2deg(np.arctan2(dy, dx))


def node_centers(step_length=5.4):
    """(2, 16) array of node centres (degrees of visual angle) on the 4 x 4 task grid."""
    node_x = -((5 / 2) - np.arange(1, 5)) * step_length
    node_y = -(np.arange(1, 5) - 5 / 2) * step_length
    centers = np.zeros([2, 16])
    for i, (y_center, x_center) in enumerate(product(node_y, node_x)):
        centers[:, i] = [x_center, y_center]
    return centers


def grid_step_length(fname):
    """Node spacing in degrees: 5.4 for the 4x4 (Neuropixels) sessions, 4.35 for subject B's earlier sessions."""
    return 5.4 if "4x4" in fname else 4.35


def node_angle_to_goal(node, target, step_length=5.4):
    """Direction (degrees) from the centre of `node` to the centre of `target` on the task grid."""
    centers = node_centers(step_length=step_length)
    d = centers[:, int(target)] - centers[:, int(node)]
    return np.rad2deg(np.arctan2(d[1], d[0]))


def _trial_start(data, trial):
    return int(data.trial_df[data.trial_df.trial == trial].start_time.values[0])


def fixation_microsaccades(data, edge=50):
    """
    One row per microsaccade detected during the choice fixations of a session (nwbWrapper, to_load="all").
    ms_on / ms_off are in ms from fixation onset; fix_on / fix_off are absolute (MonkeyLogic) times.
    Microsaccades within `edge` ms of the fixation onset or offset are dropped.
    """
    rows = []
    for _, row in data.choice_df.iterrows():
        trial, step = int(row.trial), int(row.step)
        d = data.trial_spikes[trial]
        t0 = _trial_start(data, trial)
        fix_on, fix_off = int(row.fix_on - t0), int(row.fix_off - t0)
        x, y = d.eyes[fix_on:fix_off, 0], d.eyes[fix_on:fix_off, 1]
        if len(x) < 5:
            continue
        ms_times = detect_microsaccade(x, y)
        if ms_times is None:
            continue
        for on, off in ms_times:
            rows.append(dict(trial=trial, step=step, node=int(row.node), target=int(row.target),
                             fix_on=row.fix_on, fix_off=row.fix_off, fix_dur=fix_off - fix_on,
                             ms_on=int(on), ms_off=int(off),
                             ms_angle=microsaccade_angle(x, y, (on, off)),
                             ms_amplitude=float(np.hypot(x[off] - x[on], y[off] - y[on]))))
    ms_df = pd.DataFrame(rows)
    if ms_df.empty:
        return ms_df
    return ms_df[(ms_df.ms_on >= edge) & ((ms_df.fix_dur - ms_df.ms_off) >= edge)].reset_index(drop=True)


# =====================================================================================================
# (d) Direction relative to the goal
# =====================================================================================================
def microsaccade_table(data):
    """Microsaccades made while fixating a non-goal node, with the grid direction to the goal (degrees)."""
    ms_df = fixation_microsaccades(data).query("node != target").copy()
    step_length = grid_step_length(data.fname)
    ms_df["target_angle"] = [node_angle_to_goal(n, t, step_length) for n, t in zip(ms_df.node, ms_df.target)]
    ms_df["sbj"], ms_df["session"] = data.sbj, data.session
    return ms_df.reset_index(drop=True)


def goal_alignment_ttest(ms_df, max_amp=2.0):
    """
    cos(microsaccade angle - goal angle) (+1 = toward the goal), excluding microsaccades > max_amp degrees.
    Returns one-sample t-tests against 0, pooled over microsaccades (as reported) and over session means.
    """
    d = ms_df if max_amp is None else ms_df[ms_df.ms_amplitude <= max_amp]
    g = np.cos(np.deg2rad(d.ms_angle.values) - np.deg2rad(d.target_angle.values))
    pooled = stats.ttest_1samp(g, 0)
    sess_means = pd.Series(g).groupby(d.session.values).mean()
    by_session = stats.ttest_1samp(sess_means.values, 0)
    return dict(n=len(g), n_excluded=len(ms_df) - len(d), mean=g.mean(), sem=g.std(ddof=1) / np.sqrt(len(g)),
                t=pooled.statistic, df=len(g) - 1, p=pooled.pvalue, cos=g,
                session_means=sess_means, t_session=by_session.statistic, df_session=len(sess_means) - 1,
                p_session=by_session.pvalue)


# =====================================================================================================
# (e) Microsaccades during covert planning states vs. matched choice states
# =====================================================================================================
def matched_choice_states(data, covert_states, state_posteriors):
    """
    For each fixation with a covert planning state, the periods of the same fixation in which the plan vs. choice
    decoder reports the choice state (95% CI lower bound of P(choice) > 0.5, >= 30 ms). Times in ms from trial start.
    """
    out = []
    for _, row in covert_states.iterrows():
        trial, step = row.trial, row.step
        step_on, step_off = (data.choice_df.query("trial == @trial & step == @step")
                             .iloc[0][["fix_on", "fix_off"]]) - row.ml_start_time
        ts = state_posteriors["timesteps"][trial]
        t_idx = np.where((ts > step_on) & (ts < step_off))[0]
        trace = state_posteriors["posteriors"][trial][:, t_idx, 0]
        lower_bound = trace.mean(axis=0) - trace.std(axis=0) * 1.96
        states = bP.find_states(lower_bound, 0.5, 3, 1)
        if states is not None:
            states = states * 10 + ts[t_idx[0]]
            _df = pd.DataFrame(states, columns=["state_on", "state_off"])
            _df["ml_start_time"] = row.ml_start_time
            _df["trial"], _df["step"] = row.trial, row.step
            _df["duration"] = (_df["state_off"] - _df["state_on"]).astype(int)
            out.append(_df)
    return pd.concat(out).reset_index(drop=True) if out else pd.DataFrame()


def microsaccade_in_state(states, ms_df):
    """For each state (row of `states`), whether a microsaccade started between its onset and offset.
    `ms_df` needs ms_on_ml_time (absolute microsaccade onset time)."""
    in_state = np.zeros(len(states), dtype=bool)
    by_fix = {k: g.ms_on_ml_time.values for k, g in ms_df.groupby(["trial", "step"])}
    for i, row in enumerate(states.itertuples()):
        t = by_fix.get((row.trial, row.step))
        if t is None:
            continue
        on = row.state_on + row.ml_start_time
        in_state[i] = np.any((t >= on) & (t <= on + row.duration))
    return in_state


MATCHED_STATES_PATH = utils.DATA_DIR / "matched_choice_states.csv.gz"


def save_matched_states(fnames, covert_states_dict, min_duration=60, path=MATCHED_STATES_PATH):
    """
    Matched choice states of every session in one table (column `session` = NWB file name).
    covert_states_dict: {NWB file name: covert-state DataFrame}.
    """
    from PlanningDynamics.dataClass import nwbWrapper
    import os
    tables = []
    for sbj in fnames:
        for fname in fnames[sbj]:
            name = os.path.basename(fname)
            data = nwbWrapper(fname, region="OFC")
            covert = covert_states_dict[name].query("duration >= @min_duration")
            state_post = bP.load_posteriors(fname, vars_to_load=["state"])["state"]
            m = matched_choice_states(data, covert, state_post)
            m.insert(0, "session", name)
            tables.append(m)
            del data, state_post
    out = pd.concat(tables, ignore_index=True)
    out.to_csv(path, index=False)
    return out


def load_matched_states(path=MATCHED_STATES_PATH):
    return pd.read_csv(path)


def covert_state_microsaccades(data, covert_states, matched_states, min_duration=60):
    """P(microsaccade during state) for the covert planning states (>= min_duration) and the matched choice states
    (from save_matched_states / matched_choice_states) of one session."""
    ms_df = fixation_microsaccades(data)
    ms_df["ms_on_ml_time"] = ms_df.ms_on + ms_df.fix_on
    covert = covert_states.query("duration >= @min_duration")
    return dict(ms_in_covert=microsaccade_in_state(covert, ms_df),
                ms_in_match=microsaccade_in_state(matched_states, ms_df))


def state_microsaccade_ttest(session_results):
    """Paired t-test across sessions of P(microsaccade) in covert vs. matched choice states.
    `session_results`: list of covert_state_microsaccades() outputs for one subject."""
    covert = np.array([r["ms_in_covert"].mean() for r in session_results])
    match = np.array([r["ms_in_match"].mean() for r in session_results])
    res = stats.ttest_rel(covert, match)
    return dict(covert=covert, match=match, t=res.statistic, df=len(covert) - 1, p=res.pvalue)


# =====================================================================================================
# (f) Microsaccade probability from fixation onset, fixations with vs. without a covert state
# =====================================================================================================
def fixation_microsaccade_table(data, covert_states, min_duration=60):
    """
    One row per choice fixation: has_cs (contains a covert planning state >= min_duration) and, if it contains a
    microsaccade, the onset time of its first microsaccade (ms_on_ml_time, absolute; 0 if none).
    """
    ms_df = fixation_microsaccades(data)
    ms_df["ms_on_ml_time"] = ms_df.ms_on + ms_df.fix_on
    cs = covert_states.query("duration >= @min_duration")
    has_cs = set(zip(cs.trial, cs.step))
    first_ms = ms_df.groupby(["trial", "step"]).ms_on_ml_time.min()
    df = data.choice_df[["trial", "step", "fix_on", "fix_off"]].copy()
    keys = list(zip(df.trial, df.step))
    df["has_cs"] = [int(k in has_cs) for k in keys]
    df["ms_on_ml_time"] = [first_ms.get(k, 0) for k in keys]
    df["has_ms"] = (df.ms_on_ml_time > 0).astype(int)
    return df.reset_index(drop=True)


def fixation_onset_probability(fix_df, start=-800, stop=800, bin_size=50, step_size=50):
    """P(first microsaccade in bin) from fixation onset, for fixations without (row 0) and with (row 1) a covert
    state. Returns (t, P) with P of shape (2, n_bins); t is the bin start (ms from fixation onset)."""
    lower = np.arange(start, stop - bin_size // 2, step_size)
    upper = lower + bin_size
    P = np.zeros([2, len(lower)])
    for k in (0, 1):
        sub = fix_df[fix_df.has_cs == k]
        t_ms = (sub.query("has_ms == 1").ms_on_ml_time - sub.query("has_ms == 1").fix_on).values
        P[k] = [np.sum((t_ms >= lo) & (t_ms < hi)) / len(sub) for lo, hi in zip(lower, upper)]
    return lower, P


def sliding_ttest(P_sessions, alpha=0.05):
    """t-test across sessions at each time bin between fixations without and with a covert state, Bonferroni
    corrected across bins. P_sessions: (n_sessions, 2, n_bins)."""
    t, p = stats.ttest_ind(P_sessions[:, 0, :], P_sessions[:, 1, :], axis=0)
    return dict(t=t, p=p, p_bonferroni=np.minimum(p * P_sessions.shape[-1], 1),
                significant=p < alpha / P_sessions.shape[-1])
