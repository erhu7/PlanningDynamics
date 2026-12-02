"""
Values decoded during covert planning states (Fig. 5d, 5g; Supplemental Figs. 13, 15).

conditional_value_data / _summary: planned-vs-current value distributions for overt planning, covert planning states
    and matched choice states, and their KL divergence to overt planning (Fig. 5d, Supp. Fig. 13e).
covert_value_decoding / weighted_value_difference: planning value decoder applied to covert states, and the weighted
    decoded-minus-current value difference (Fig. 5g, Supp. Fig. 15).

The data functions take minutes per session; `cache_path` saves and reloads the result.
"""
import os
import pickle

import numpy as np
from sklearn.metrics import confusion_matrix

from PlanningDynamics import utils, graph
from PlanningDynamics import bootstrapPosteriors as bP
from PlanningDynamics.dataClass import nwbWrapper

RESULTS_DIR = utils.DATA_DIR / "results"
CONDITIONAL_VALUE_PATH = RESULTS_DIR / "conditional_value.pkl"
COVERT_VALUE_DECODING_PATH = RESULTS_DIR / "covert_value_decoding.pkl"


def _cached(cache_path, refit, compute):
    if cache_path is not None and os.path.exists(cache_path) and not refit:
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    out = compute()
    if cache_path is not None:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(out, f)
    return out


def _session_covert_states(covert_states_dict, fname):
    cs_fname = [f for f in covert_states_dict if os.path.basename(fname) in f][0]
    return covert_states_dict[cs_fname].query("duration >= 60")


# --------------------------------------------------------------------------------------------------------------------
# Conditional value distributions and KL divergence (Fig. 5d, Supplemental Fig. 13e)
# --------------------------------------------------------------------------------------------------------------------

def _matched_posteriors(covert_states_session, post, matched_choice_states):
    """Plan-decoder posteriors averaged over each covert state and over the longest matched choice state (>= 60 ms) of
    the same fixation. Fixations without a matched choice state are skipped."""
    trial = None
    post_during_state = []
    post_outside_state = []
    current_value = []

    for _, row in covert_states_session.reset_index().iterrows():
        if trial != row.trial:
            trial = row.trial
            plan_trace = post["plan"]["posteriors"][trial]

        step = row.step
        matched_states = matched_choice_states.query("(trial == %i & step == %i) & (duration >= 60)" % (trial, step))
        if matched_states.empty:
            continue

        matched_state = matched_states.iloc[np.argmax(matched_states.duration)]
        state_on, state_off = int(row.state_on/10), int(row.state_off/10)
        match_on, match_off = int(matched_state.state_on/10), int(matched_state.state_off/10)

        post_during_state.append(plan_trace[:, state_on:state_off, :].mean(axis=1))
        post_outside_state.append(plan_trace[:, match_on:match_off, :].mean(axis=1))
        current_value.append(row.current_value)

    return np.array(post_during_state), np.array(post_outside_state), np.array(current_value)


def _bhv_cm(plan_data):
    current_node_distance = plan_data["df"].apply(lambda row: graph.distance(row.node_on, row.target), axis=1)
    current_node_value = utils.distance_to_value(current_node_distance)
    plan_value = utils.distance_to_value(plan_data["df"].graph_distance.values)
    return confusion_matrix(current_node_value, plan_value).T[:, :3]


def _confusion_matrices(plan_data, post_during_state, post_outside_state, current_value, n_bootstraps=1000):
    """Planned-value x current-value count matrices for every bootstrap of the planning value decoder."""
    state_cms = np.zeros((n_bootstraps, 4, 3))
    match_cms = np.zeros((n_bootstraps, 4, 3))
    pred_during_state = post_during_state.argmax(axis=2) + 1
    pred_outside_state = post_outside_state.argmax(axis=2) + 1
    for i in range(n_bootstraps):
        state_cms[i] = confusion_matrix(current_value, pred_during_state[:, i]).T[:, :3]
        match_cms[i] = confusion_matrix(current_value, pred_outside_state[:, i]).T[:, :3]
    return dict(state_cms=state_cms, match_cms=match_cms, bhv_cm=_bhv_cm(plan_data))


def conditional_value_data(fnames, covert_states_dict, matched_states, cache_path=None, refit=False):
    """
    Per-session planned x current value counts: bhv_cm (overt planning), state_cms (covert states) and match_cms
    (matched choice states), the last two per decoder bootstrap. Needs the plan posteriors.
    """
    def run(fname):
        data = nwbWrapper(fname, region="OFC")
        covert_states = _session_covert_states(covert_states_dict, fname)
        plan_data = utils.get_plan_data(data)
        post = bP.load_posteriors(fname, vars_to_load=["plan"])
        session_matched = matched_states[matched_states.session == os.path.basename(fname)]
        post_during_state, post_outside_state, current_value = _matched_posteriors(covert_states, post, session_matched)
        return _confusion_matrices(plan_data, post_during_state, post_outside_state, current_value)

    return _cached(cache_path, refit, lambda: utils.iterate_subjects(fnames, run))


def conditional_value_summary(fig_data):
    """
    Pool the count matrices over sessions and normalize each column (current value) to a conditional distribution.
    Returns {subject: dict(bhv_cm, state_cms, match_cms, state_kls, match_kls)}, where state_cms / match_cms are
    (n_bootstraps, 4, 3) and the KL divergences are to the overt (behavioral) distribution, one per bootstrap.
    """
    out = {}
    for sbj in fig_data:
        state_cms = np.concatenate([s["state_cms"][np.newaxis, ...] for s in fig_data[sbj]]).sum(axis=0)
        match_cms = np.concatenate([s["match_cms"][np.newaxis, ...] for s in fig_data[sbj]]).sum(axis=0)
        bhv_cm = np.array([s["bhv_cm"] for s in fig_data[sbj]]).sum(axis=0)
        bhv_cm = bhv_cm / bhv_cm.sum(axis=0, keepdims=True)

        n_bootstraps = state_cms.shape[0]
        state_kls = np.zeros(n_bootstraps)
        match_kls = np.zeros(n_bootstraps)
        for i in range(n_bootstraps):
            state_cms[i] = state_cms[i] / state_cms[i].sum(axis=0, keepdims=True)
            match_cms[i] = match_cms[i] / match_cms[i].sum(axis=0, keepdims=True)
            state_kls[i] = utils.kl_divergence(state_cms[i].flatten(), bhv_cm.flatten())
            match_kls[i] = utils.kl_divergence(match_cms[i].flatten(), bhv_cm.flatten())
        out[sbj] = dict(bhv_cm=bhv_cm, state_cms=state_cms, match_cms=match_cms,
                        state_kls=state_kls, match_kls=match_kls)
    return out


# --------------------------------------------------------------------------------------------------------------------
# Value decoded during covert planning states (Fig. 5g, Supplemental Fig. 15)
# --------------------------------------------------------------------------------------------------------------------

def _covert_state_spike_table(data, covert_states):
    spike_table = np.zeros((covert_states.shape[0], data.n_cells))
    for i, row in covert_states.reset_index().iterrows():
        spike_table[i, :] = data.trial_spikes[row.trial].neural[int(row.state_on):int(row.state_off)].mean(axis=0)
    return spike_table, covert_states.current_value.values


def covert_value_decoding(fnames, covert_states_dict, n_bootstraps=1000, samples_per_class=250, cache_path=None,
                          refit=False):
    """
    For each bootstrap, train the planning value decoder on a class-balanced resample of overt planning fixations,
    predict the value of each covert planning state, and cross-validate on the overt fixations (5-fold).
    """
    from sklearn.model_selection import cross_val_predict
    from sklearn.utils import resample

    def run(fname):
        data = nwbWrapper(fname, region="OFC")
        covert_states = _session_covert_states(covert_states_dict, fname)
        plan_data = utils.get_plan_data(data)
        X_covert, y_covert = _covert_state_spike_table(data, covert_states)
        X = plan_data["spikes"]
        y = utils.distance_to_value(plan_data["df"].graph_distance.values)
        model = bP.make_classifier()

        bootstrap_cm_covert = np.zeros([n_bootstraps, 4, 4])
        bootstrap_cm_overt = np.zeros([n_bootstraps, 4, 4])
        covert_value_diff = np.zeros([n_bootstraps, X_covert.shape[0]])
        overt_value_diff = np.zeros([n_bootstraps, samples_per_class*4])
        covert_pred = np.zeros([n_bootstraps, X_covert.shape[0]])
        covert_post = np.zeros([n_bootstraps, X_covert.shape[0], 4])

        for j in range(n_bootstraps):
            X_balanced, y_balanced = [], []
            for i in range(1, 5):
                X_sample, y_sample = resample(X[y == i], y[y == i], n_samples=samples_per_class, random_state=j,
                                              replace=True)
                X_balanced.append(X_sample)
                y_balanced.append(y_sample)
            X_balanced = np.concatenate(X_balanced)
            y_balanced = np.concatenate(y_balanced)

            model.fit(X_balanced, y_balanced)
            y_pred_covert = model.predict(X_covert)
            y_pred_overt = cross_val_predict(model, X_balanced, y_balanced, cv=5, verbose=0, n_jobs=1)
            bootstrap_cm_covert[j] = confusion_matrix(y_covert, y_pred_covert, normalize="true")
            bootstrap_cm_overt[j] = confusion_matrix(y_balanced, y_pred_overt, normalize="true")
            covert_value_diff[j] = y_pred_covert - y_covert
            overt_value_diff[j] = y_pred_overt - y_balanced
            covert_pred[j, ...] = y_pred_covert
            covert_post[j, ...] = model.predict_proba(X_covert)

        return dict(covert_cm=bootstrap_cm_covert, overt_cm=bootstrap_cm_overt, covert_diff=covert_value_diff,
                    overt_diff=overt_value_diff, covert_df=covert_states, covert_pred=covert_pred,
                    covert_true=y_covert)

    return _cached(cache_path, refit, lambda: utils.iterate_subjects(fnames, run))


def weighted_value_difference(fig_data):
    """
    Pool sessions and compute, for each bootstrap, the conditional value distribution (decoded vs. current value) and
    the weighted value difference sum(A * B), where B[i, j] = i - j.
    Returns {subject: dict(covert_value_diff, overt_value_diff, covert_cm, overt_cm)}; covert_cm is the
    bootstrap-averaged (decoded x current) matrix and overt_cm the per-bootstrap (true x decoded) matrices.
    """
    sbj_res = {}
    B = np.array([i - np.arange(4) for i in range(4)])
    for sbj in fig_data:
        covert_pred_all = np.concatenate([s["covert_pred"] for s in fig_data[sbj]], axis=1)
        covert_true_all = np.concatenate([s["covert_true"] for s in fig_data[sbj]])
        overt_cm_all = np.mean(np.array([s["overt_cm"] for s in fig_data[sbj]]), axis=0)
        n_bootstraps = covert_pred_all.shape[0]

        covert_cm_all = []
        overt_weighted_value_diff = np.zeros([n_bootstraps])
        covert_weighted_value_diff = np.zeros([n_bootstraps])
        for i in range(n_bootstraps):
            A = confusion_matrix(y_true=covert_true_all, y_pred=covert_pred_all[i], normalize="true").T
            covert_cm_all.append(A)
            covert_weighted_value_diff[i] = np.sum(A * B)
            overt_weighted_value_diff[i] = np.sum(overt_cm_all[i].T * B)
        sbj_res[sbj] = dict(covert_value_diff=covert_weighted_value_diff,
                            overt_value_diff=overt_weighted_value_diff,
                            overt_cm=overt_cm_all,
                            covert_cm=np.mean(np.array(covert_cm_all), axis=0))
    return sbj_res
