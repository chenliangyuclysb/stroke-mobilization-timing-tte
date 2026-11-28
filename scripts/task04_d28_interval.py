"""Cluster-robust intervals for the locked primary fit with fixed weights."""

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.special import expit
from scipy.stats import norm

from task03_common import StepError
from task04_endpoint import fit_locked_outcome, outcome_fit_summary, prepare_outcome_fit


def _clustered_coefficient_covariance(data, parameters):
    design = data.design
    clone_count, parameter_count = design.shape
    cluster_ids, cluster_index = np.unique(data.patient_indices, return_inverse=True)
    cluster_count = len(cluster_ids)
    if cluster_count < 2 or clone_count <= parameter_count:
        raise StepError('主区间的有效患者聚类或模型自由度不足。')

    fitted = expit(design @ parameters)
    hessian = design.T @ ((data.weights * fitted * (1 - fitted))[:, None] * design)
    clone_scores = (data.weights * (data.observed - fitted))[:, None] * design
    cluster_scores = np.zeros((cluster_count, parameter_count))
    np.add.at(cluster_scores, cluster_index, clone_scores)
    try:
        influence = cho_solve(cho_factor(hessian), cluster_scores.T)
    except (ValueError, LinAlgError):
        raise StepError('主区间的加权结局模型信息矩阵无法求解。') from None

    # Standard CR1 small-sample correction, with fitted clones as rows and patients as clusters.
    correction = cluster_count / (cluster_count - 1) * (clone_count - 1) / (clone_count - parameter_count)
    return correction * (influence @ influence.T)


def estimate_main_intervals(baseline, weights, outcome, *, confidence_level=0.95):
    """Return the unchanged estimates and normal delta intervals conditional on the observed baseline."""
    data = prepare_outcome_fit(baseline, weights, outcome)
    parameters = fit_locked_outcome(data)
    summary, intervals, _ = margin_intervals(data, parameters, confidence_level=confidence_level)
    return summary, intervals


def margin_intervals(data, parameters, *, confidence_level=0.95, covariance=None):
    """Use fixed-weight patient scores for risks, difference, and log-risk-ratio."""
    if not 0 < confidence_level < 1:
        raise StepError('主区间的置信水平无效。')
    summary = outcome_fit_summary(data, parameters)
    if covariance is None:
        covariance = _clustered_coefficient_covariance(data, parameters)

    risk_a, risk_b, risk_difference, risk_ratio = summary[:4]
    prediction = data.prediction.reshape(2, -1, len(parameters))
    probability = expit(prediction @ parameters)
    risk_gradients = ((probability * (1 - probability))[:, :, None] * prediction).mean(axis=1)
    gradient_a, gradient_b = risk_gradients
    gradients = np.vstack((gradient_a, gradient_b, gradient_a - gradient_b,
                           gradient_a / risk_a - gradient_b / risk_b))
    variances = np.einsum('ij,jk,ik->i', gradients, covariance, gradients)
    if not np.isfinite(variances).all() or np.any(variances < 0):
        raise StepError('主区间的聚类稳健方差无效。')
    margin = norm.isf((1 - confidence_level) / 2) * np.sqrt(variances)
    centers = np.array([risk_a, risk_b, risk_difference, np.log(risk_ratio)])
    intervals = np.stack((centers - margin, centers + margin))
    intervals[:, 3] = np.exp(intervals[:, 3])
    if not np.isfinite(intervals).all():
        raise StepError('主区间含非有限值。')
    return summary, intervals, variances
