"""Jeffreys-penalized binomial regression for the prespecified S16 analysis."""

import numpy as np
from scipy.linalg import cholesky, qr, solve_triangular
from scipy.optimize import minimize, root
from scipy.special import expit, log_expit


class JeffreysFitError(Exception):
    """A failed fit, with a fixed message safe for aggregate reporting."""

    def __init__(self, message, *, reason):
        super().__init__(message)
        self.reason = reason


def _logit_terms(eta, event):
    log_p = log_expit(eta)
    log_q = log_expit(-eta)
    probability = expit(eta)
    score = event * expit(-eta) - (1 - event) * probability
    log_information = log_p + log_q
    return log_p, log_q, score, log_information, 1 - 2 * probability


def _cloglog_terms(eta, event):
    rate = np.exp(eta)
    log_q = -rate
    # If exp(eta) underflows, log(p) still has the finite limit eta + o(1).
    log_p = eta.copy()
    positive = rate > 0
    log_p[positive] = np.log(-np.expm1(log_q[positive]))
    success_score = np.exp(eta + log_q - log_p)
    score = event * success_score - (1 - event) * rate
    log_information = 2 * eta + log_q - log_p
    return log_p, log_q, score, log_information, 2 - rate - success_score


def _penalized_state(basis, event, offset, weights, log_weights, terms, coefficients):
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        eta = basis @ coefficients + offset
        log_p, log_q, score, information, log_information_derivative = terms(eta, event)
        log_information = log_weights + information
        scale = np.max(log_information)
        likelihood = np.dot(weights, event * log_p + (1 - event) * log_q)
        if not (np.isfinite(likelihood) and np.isfinite(scale) and np.isfinite(log_information_derivative).all()):
            return None
        weighted_basis = basis * np.exp(0.5 * (log_information - scale))[:, None]
        try:
            factor = cholesky(weighted_basis.T @ weighted_basis, lower=True, check_finite=False)
            standardized = solve_triangular(factor, weighted_basis.T, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return None
        leverage = np.einsum("ij,ij->j", standardized, standardized)
        half_log_determinant = np.log(factor.diagonal()).sum() + 0.5 * len(coefficients) * scale
        adjusted_score = basis.T @ (weights * score + 0.5 * leverage * log_information_derivative)
        objective = float(likelihood + half_log_determinant)
    if np.isfinite(objective) and np.isfinite(adjusted_score).all():
        return objective, adjusted_score
    return None


def fit_jeffreys(matrix, event, *, link, offset=None, weights=None, max_iterations=500, score_tolerance=1e-8):
    """Return coefficients maximizing l(beta) + 0.5 log det I(beta).

    The information is expected Fisher information with frequency weights and
    the full offset in the linear predictor. The logit case is Firth logistic.
    Zero or aliased columns get zero coefficients in the QR parameterization.
    For external prediction with aliases, the caller must verify estimability.
    """
    design = np.asarray(matrix, dtype=float)
    event = np.asarray(event, dtype=float)
    offset = np.zeros_like(event) if offset is None else np.asarray(offset, dtype=float)
    weights = np.ones_like(event) if weights is None else np.asarray(weights, dtype=float)
    terms = {"logit": _logit_terms, "cloglog": _cloglog_terms}.get(link)
    if (design.ndim != 2 or not design.size or event.shape != (len(design),)
            or offset.shape != event.shape or weights.shape != event.shape or terms is None
            or not all(np.isfinite(array).all() for array in (design, event, offset, weights))
            or np.any((event < 0) | (event > 1)) or np.any(weights <= 0)
            or not isinstance(max_iterations, int) or max_iterations < 1
            or not np.isfinite(score_tolerance) or score_tolerance <= 0):
        raise JeffreysFitError("Invalid binomial data or Jeffreys fitting options.", reason="invalid_input")

    scales = np.linalg.norm(design, axis=0)
    nonzero = np.flatnonzero(scales > 0)
    if not len(nonzero):
        raise JeffreysFitError("The weighted binomial design has no estimable columns.", reason="rank_deficient")
    basis, triangular, pivot = qr(design[:, nonzero] / scales[nonzero], mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(triangular))
    threshold = max(design.shape) * np.finfo(float).eps * diagonal[0]
    rank = np.count_nonzero(diagonal > threshold)
    basis = np.ascontiguousarray(basis[:, :rank])
    log_weights = np.log(weights)

    def state(coefficients):
        return _penalized_state(basis, event, offset, weights, log_weights, terms, coefficients)

    def objective(coefficients):
        current = state(coefficients)
        return (-current[0], -current[1]) if current is not None else (np.inf, np.zeros(rank))

    start = np.zeros(rank)
    if state(start) is None:
        raise JeffreysFitError("The initial penalized binomial objective is not finite.", reason="other")
    fit = minimize(objective, start, method="BFGS", jac=True,
                   options={"maxiter": max_iterations, "gtol": score_tolerance})
    result = fit.x
    current = state(result)
    if current is not None and np.linalg.norm(current[1], ord=np.inf) > score_tolerance:
        # BFGS can stop at floating-point objective precision before the score
        # meets tolerance. Refine only against the same penalized score.
        def adjusted_score(coefficients):
            trial = state(coefficients)
            return trial[1] if trial is not None else np.full(rank, np.nan)

        refined = root(adjusted_score, result, options={"maxfev": max_iterations})
        trial = state(refined.x)
        rounding = 16 * np.finfo(float).eps * max(abs(current[0]), 1)
        if trial is not None and trial[0] >= current[0] - rounding:
            result, current = refined.x, trial
    if current is None or np.linalg.norm(current[1], ord=np.inf) > score_tolerance:
        raise JeffreysFitError("The penalized binomial score did not converge.", reason="nonconvergence")
    kept = nonzero[pivot[:rank]]
    parameters = np.zeros(design.shape[1])
    parameters[kept] = solve_triangular(triangular[:rank, :rank], result, check_finite=False) / scales[kept]
    if not np.isfinite(parameters).all():
        raise JeffreysFitError("The penalized binomial coefficients are not finite.", reason="other")
    return parameters


def verify_public_benchmark():
    """Reproduce independent R reference fits for the published MASS dose example."""
    # Dose data from https://cran.r-universe.dev/MASS/doc/manual.html (dose.p).
    # Reference fits independently maximize sum(dbinom(..., log=TRUE)) +
    # 0.5 * logdet(X' W X) using base R's optim and binomial family functions.
    # The varying exposure offset is added to exercise the cloglog implementation.
    dose = np.tile(np.arange(6), 2)
    dead = np.array([1, 4, 9, 13, 18, 20, 0, 2, 6, 10, 12, 16])
    design = np.column_stack((np.ones(12), np.repeat([1, 0], 6), dose))
    weights = np.full(len(dead), 20)
    references = (
        ("logit", None, [-3.3948055281, 1.0766707242, 1.0399748065]),
        ("cloglog", np.log(0.75 + dose / 10), [-2.6187998147, 0.8030280900, 0.6174372116]),
    )
    error = max(float(np.max(np.abs(fit_jeffreys(design, dead / weights, link=link,
                                                offset=offset, weights=weights) - reference)))
                for link, offset, reference in references)
    if error > 5e-8:
        raise JeffreysFitError("The published example did not match the independent reference fit.", reason="other")
    return error


if __name__ == "__main__":
    print(f"Public MASS dose example: maximum coefficient difference {verify_public_benchmark():.3g}.")
