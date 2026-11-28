"""Jeffreys-penalized logistic probabilities for the D15 risk set."""

import numpy as np
from scipy.linalg import qr, solve_triangular
from scipy.optimize import root
from scipy.special import expit


class FirthModelError(Exception):
    """A fit error whose message contains no input values."""

    def __init__(self, message, *, failure_type="unclassified"):
        super().__init__(message)
        self.failure_type = failure_type


def _penalized_state(basis, response, coefficients):
    predictor = basis @ coefficients
    probability = expit(predictor)
    variance = probability * expit(-predictor)
    q, r = qr(basis * np.sqrt(variance)[:, None], mode="economic")
    information_root = np.abs(np.diag(r))
    if np.any(information_root == 0):
        raise FirthModelError("Firth 模型的加权信息矩阵不可逆。", failure_type="singular_information")
    log_likelihood = -np.logaddexp(0, np.where(response, -predictor, predictor)).sum()
    objective = log_likelihood + np.log(information_root).sum()
    leverage = np.sum(q * q, axis=1)
    score = basis.T @ (response - probability + leverage * (0.5 - probability))
    return objective, score, r, probability


def fit_firth_logistic(matrix, event, *, max_iterations=500, score_tolerance=1e-8, max_step_halvings=40, diagnostics=None):
    """Fit the Firth adjusted score and return probabilities in input row order."""
    design = np.asarray(matrix, dtype=float)
    response = np.asarray(event, dtype=float)
    if (design.ndim != 2 or response.shape != (len(design),) or not response.size
            or not np.isfinite(design).all() or not np.isin(response, [0, 1]).all()):
        raise FirthModelError("Firth 模型的设计矩阵或二值响应无效。", failure_type="invalid_input")
    if max_iterations < 1 or max_step_halvings < 1 or score_tolerance <= 0:
        raise FirthModelError("Firth 模型的数值设置无效。", failure_type="invalid_input")

    scales = np.linalg.norm(design, axis=0)
    usable = scales > 0
    if not usable.any():
        raise FirthModelError("Firth 模型的设计矩阵缺少可估计的列。", failure_type="insufficient_rank")
    # An orthonormal basis preserves the fitted linear predictor under exact aliases.
    q, r, _ = qr(design[:, usable] / scales[usable], mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(r))
    rank = np.count_nonzero(diagonal > max(design.shape) * np.finfo(float).eps * diagonal[0])
    if diagnostics is not None:
        diagnostics.update(rows=len(response), events=int(response.sum()), design_columns=design.shape[1],
                           zero_columns=int((~usable).sum()), rank=int(rank), max_iterations=int(max_iterations))
    basis = q[:, :rank]
    coefficients = np.zeros(rank)
    state = _penalized_state(basis, response, coefficients)
    for iteration in range(max_iterations):
        objective, score, information, probabilities = state
        if diagnostics is not None:
            diagnostics["iterations"] = iteration
        if np.max(np.abs(score)) <= score_tolerance:
            if diagnostics is not None:
                diagnostics.update(converged=True, solver="adjusted_score_line_search")
            return probabilities
        intermediate = solve_triangular(information, score, trans="T")
        direction = solve_triangular(information, intermediate)
        ascent = float(score @ direction)
        rounding = 8 * np.finfo(float).eps * max(abs(objective), 1)
        step = 1.0
        while step >= 2.0 ** -max_step_halvings:
            candidate = coefficients + step * direction
            try:
                proposed = _penalized_state(basis, response, candidate)
            except (FirthModelError, ValueError, np.linalg.LinAlgError):
                step *= 0.5
                continue
            if proposed[0] >= objective + 1e-4 * step * ascent - rounding:
                coefficients, state = candidate, proposed
                break
            step *= 0.5
        else:
            break

    # Near a maximum, the objective can round to the same value before its
    # adjusted score reaches tolerance. Finish on the same score equations.
    def adjusted_score(candidate):
        return _penalized_state(basis, response, candidate)[1]

    try:
        if diagnostics is not None:
            diagnostics["solver"] = "adjusted_score_root_refinement"
        refined = root(adjusted_score, coefficients, options={"maxfev": max_iterations})
        if diagnostics is not None:
            diagnostics["refinement_evaluations"] = int(refined.nfev)
        objective, score, _, probabilities = _penalized_state(basis, response, refined.x)
    except (FirthModelError, ValueError, np.linalg.LinAlgError):
        raise FirthModelError("Firth 模型无法完成调整得分方程的数值求解。", failure_type="numerical_error") from None
    rounding = 8 * np.finfo(float).eps * max(abs(state[0]), 1)
    if objective >= state[0] - rounding and np.max(np.abs(score)) <= score_tolerance:
        if diagnostics is not None:
            diagnostics["converged"] = True
        return probabilities
    raise FirthModelError("Firth 模型在设定迭代次数内未收敛。", failure_type="non_convergence")
