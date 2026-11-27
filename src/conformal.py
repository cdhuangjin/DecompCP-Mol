"""Weighted split conformal sets with the candidate's probability mass at infinity."""
import numpy as np


def weighted_cutoff(scores, calibration_weights, candidate_weights, alpha):
    scores = np.asarray(scores, dtype=float)
    weights = np.asarray(calibration_weights, dtype=float)
    candidates = np.asarray(candidate_weights, dtype=float)
    if scores.ndim != 1 or weights.shape != scores.shape or not 0 < alpha < 1:
        raise ValueError("Invalid score vector, calibration weights or alpha")
    if not all(np.isfinite(a).all() for a in (scores, weights, candidates)):
        raise ValueError("Nonfinite scores or weights")
    if np.any(weights < 0) or np.any(candidates <= 0):
        raise ValueError("Weights must be nonnegative and candidate mass positive")
    order = np.argsort(scores)
    cumulative = np.cumsum(weights[order])
    total = cumulative[-1] if len(weights) else 0.
    target = (1-alpha)*(total+candidates)
    index = np.searchsorted(cumulative, target, side="left")
    return np.append(scores[order], np.inf)[index]


def residual_intervals(y_cal, pred_cal, scale_cal, w_cal, pred_test, scale_test, w_test, alpha):
    sc, st = np.asarray(scale_cal), np.asarray(scale_test)
    if not np.all(np.isfinite(sc) & (sc > 0)) or not np.all(np.isfinite(st) & (st > 0)):
        raise ValueError("Scales must be strictly positive and finite")
    scores = np.abs(np.asarray(y_cal)-pred_cal)/sc
    radius = weighted_cutoff(scores, w_cal, w_test, alpha)*st
    return np.column_stack((pred_test-radius, pred_test+radius))


def class_sets(y_cal, prob_cal, w_cal, prob_test, w_test, alpha):
    y_cal, prob_cal, w_cal, prob_test = map(np.asarray,(y_cal,prob_cal,w_cal,prob_test))
    columns = []
    for label in range(prob_test.shape[1]):
        mask = y_cal == label
        q = weighted_cutoff(1-prob_cal[mask,label], w_cal[mask], w_test, alpha)
        columns.append(1-prob_test[:,label] <= q)
    return np.column_stack(columns)
