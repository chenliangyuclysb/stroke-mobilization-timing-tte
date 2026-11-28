"""Patient-level bootstrap orchestration for TASK_04."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing import get_context
from numbers import Integral
import os
import warnings

import numpy as np

from task03_common import StepError
from task04_endpoint import OutcomeModelFailure, estimate_outcome
from task04_weights import WeightModelFailure, fit_weights, resample_patients


_WEIGHT_MODELS = frozenset({'a_firth', 'b_denominator', 'b_numerator'})
_OUTCOME_MODELS = frozenset({'outcome', 'standardization'})
_FAILURE_TYPES = frozenset({'nonconvergence', 'rank_deficient', 'separation', 'nonfinite_weights', 'empty_level', 'other'})
_WEIGHT_TYPE_ALIASES = {
    'degenerate_response': 'empty_level',
    'insufficient_rank': 'rank_deficient',
    'singular_information': 'rank_deficient',
    'non_convergence': 'nonconvergence',
    'line_search_failure': 'nonconvergence',
    'invalid_weight': 'nonfinite_weights',
    'non_finite_estimate': 'other',
    'boundary_probability': 'other',
    'numerical_error': 'other',
    'unclassified': 'other',
}
_OUTCOME_TYPE_ALIASES = {
    'no_retained_known_clones': 'empty_level',
    'single_outcome_level': 'empty_level',
    'unsupported_design': 'rank_deficient',
    'separation_check_failure': 'other',
    'numerical_failure': 'other',
    'boundary_prediction': 'other',
    'nonfinite_prediction': 'other',
}
_STRUCTURAL_FAILURE_TYPES = frozenset({'invalid_input', 'unexpected_node_state'})


class BootstrapExecutionError(StepError):
    """An infrastructure or contract failure, distinct from a failed model fit."""


@dataclass(frozen=True)
class _Inputs:
    baseline: object
    risk: object
    outcome: object
    settings: object
    supplement: object
    seed: int
    numerical: object = None
    s16_options: object = None


@dataclass(frozen=True)
class _FailedFit:
    model: str
    failure_type: str


_worker_inputs = None


def _initialize_worker(inputs):
    global _worker_inputs
    _worker_inputs = inputs


def _failure_label(error, stage):
    model = getattr(error, 'model', None)
    category = getattr(error, 'failure_type', None)
    if type(model) is str and type(category) is str and category not in _STRUCTURAL_FAILURE_TYPES:
        if isinstance(error, WeightModelFailure) and stage == '权重模型' and model in _WEIGHT_MODELS:
            reason = getattr(error, 'reason', _WEIGHT_TYPE_ALIASES.get(category, category))
        elif isinstance(error, OutcomeModelFailure) and stage == '结局模型' and model in _OUTCOME_MODELS:
            reason = _OUTCOME_TYPE_ALIASES.get(category, category)
        else:
            reason = None
        if type(reason) is str and reason in _FAILURE_TYPES:
            return _FailedFit(model, reason)
    raise BootstrapExecutionError(f'Bootstrap 的{stage}返回无效的拟合失败分类。') from None


def _attempt(inputs, attempt):
    stage = '患者重抽样'
    try:
        random = np.random.default_rng(np.random.SeedSequence(inputs.seed, spawn_key=(attempt,)))
        count = len(inputs.baseline)
        positions = random.integers(0, count, size=count)
        baseline, risk, outcome = resample_patients(inputs.baseline, inputs.risk, inputs.outcome, positions)
        stage = '权重模型'
        if inputs.s16_options is None:
            options = inputs.numerical or {}
            weight_options = {'numerical': options['weights']} if 'weights' in options else {}
            weights = fit_weights(baseline, risk, inputs.settings, inputs.supplement, **weight_options)
            stage = '结局模型'
            outcome_options = {'numerical': options['endpoint']} if 'endpoint' in options else {}
            result = estimate_outcome(baseline, weights, outcome, **outcome_options)
        else:
            from task04_s16 import fit_s16_outcome, fit_s16_weights

            # External estimation warnings must not expose row-level diagnostics.
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                weights = fit_s16_weights(baseline, risk, inputs.settings, inputs.supplement,
                                          penalized_options=inputs.s16_options)
                stage = '结局模型'
                result = fit_s16_outcome(baseline, weights, outcome, penalized_options=inputs.s16_options)
        if len(result) != 7:
            raise ValueError
        estimates = np.asarray(result[:4], dtype=float)
        if estimates.shape != (4,) or not np.all(np.isfinite(estimates)):
            raise ValueError
        return estimates
    except (WeightModelFailure, OutcomeModelFailure) as error:
        return _failure_label(error, stage)
    except Exception:
        raise BootstrapExecutionError(f'Bootstrap 的{stage}发生技术错误。') from None


def _worker_attempt(attempt):
    if _worker_inputs is None:
        raise BootstrapExecutionError('Bootstrap 工作进程未完成初始化。')
    return _attempt(_worker_inputs, attempt)


@contextmanager
def _limit_child_blas_threads():
    names = ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
    previous = {name: os.environ.get(name) for name in names}
    try:
        for name in names:
            os.environ[name] = '1'
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _collect(run, repeats, batch_size, log, privacy_threshold, *, fixed_attempts=False):
    successful = []
    counts_by_pair = Counter()
    failed = cursor = previous_report = 0
    progress_interval = max(1, repeats // 20)

    def display(n):
        return str(n) if n >= privacy_threshold else f'<{privacy_threshold}'

    completed = 0
    while completed < repeats:
        # This launches at most the number of still-needed successes, so there
        # are no speculative attempts past the last success among the results.
        stops = cursor + min(batch_size, repeats - completed)
        for estimates in run(range(cursor, stops)):
            if isinstance(estimates, _FailedFit):
                failed += 1
                counts_by_pair[estimates.model, estimates.failure_type] += 1
            else:
                successful.append(estimates)
        cursor = stops
        completed = cursor if fixed_attempts else len(successful)
        if log is not None and (cursor - previous_report >= progress_interval or completed == repeats):
            if fixed_attempts:
                log(f'Bootstrap 已尝试 {display(cursor)} / {display(repeats)} 次。拟合失败 {display(failed)} 次。')
            else:
                log(f'Bootstrap 已完成 {display(len(successful))} / {display(repeats)} 个有效重复。'
                    f'拟合失败并重抽 {display(failed)} 次。')
            previous_report = cursor
    if cursor != len(successful) + failed or sum(counts_by_pair.values()) != failed:
        raise BootstrapExecutionError('Bootstrap 重复及失败计数校验未通过。')
    estimates = np.stack(successful) if successful else np.empty((0, 4))
    return estimates, failed, dict(sorted(counts_by_pair.items()))


def bootstrap(baseline, risk, outcome, settings, supplement, *, repetitions, seed, workers, log=None,
              privacy_threshold=10, diagnostics=False, numerical=None, s16_options=None, fixed_attempts=False):
    """Fit the locked or S16 pipeline to a target count of valid draws or attempts."""
    if (any(isinstance(value, bool) or not isinstance(value, Integral) or value <= 0
            for value in (repetitions, workers, privacy_threshold))
            or isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0 or len(baseline) == 0
            or (log is not None and not callable(log)) or type(diagnostics) is not bool
            or type(fixed_attempts) is not bool
            or (s16_options is not None and (not isinstance(s16_options, dict) or numerical is not None))
            or (numerical is not None and (not isinstance(numerical, dict)
                                           or set(numerical).difference({'weights', 'endpoint'})
                                           or any(not isinstance(values, dict) for values in numerical.values())))):
        raise BootstrapExecutionError('Bootstrap 的采样参数或基线输入无效。')
    inputs = _Inputs(baseline, risk, outcome, settings, supplement, int(seed), numerical, s16_options)
    repetitions, workers, privacy_threshold = map(int, (repetitions, workers, privacy_threshold))
    if workers == 1:
        def run_serial(attempts):
            return (_attempt(inputs, attempt) for attempt in attempts)

        result = _collect(run_serial, repetitions, 1, log, privacy_threshold, fixed_attempts=fixed_attempts)
    else:
        with _limit_child_blas_threads():
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'),
                                     initializer=_initialize_worker, initargs=(inputs,)) as pool:
                def run_parallel(attempts):
                    return pool.map(_worker_attempt, attempts, chunksize=1)

                result = _collect(run_parallel, repetitions, 4 * workers, log, privacy_threshold,
                                  fixed_attempts=fixed_attempts)
    return result if diagnostics else result[:2]
