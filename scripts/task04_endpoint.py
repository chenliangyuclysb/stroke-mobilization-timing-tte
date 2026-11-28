"""Local D25 endpoint linkage and the SAP's primary weighted outcome model."""

from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
from scipy.linalg import qr, solve_triangular
from scipy.optimize import linprog
from scipy.special import expit
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import PerfectSeparationError, PerfectSeparationWarning

from task03_common import StepError, sql_literal


NUMERICAL_ERRORS = (RuntimeWarning, FloatingPointError, np.linalg.LinAlgError, ValueError)


class OutcomeModelFailure(StepError):
    """A retryable fit or standardization failure suitable for aggregate diagnostics."""

    def __init__(self, message, *, model, failure_type):
        super().__init__(message)
        self.model = model
        self.failure_type = failure_type


@dataclass(frozen=True)
class OutcomeFitData:
    design: np.ndarray
    observed: np.ndarray
    weights: np.ndarray
    prediction: np.ndarray
    patient_indices: np.ndarray
    unknown_count: int


def _disposition_groups(config):
    groups = config.get('outcome_definition') or {}
    normalized = {}
    for name in ('adverse', 'favorable', 'unknown'):
        labels = groups.get(name)
        if not isinstance(labels, list) or not labels or any(not isinstance(x, str) or not x.strip() for x in labels):
            raise StepError('主要结局的出院去向分组配置无效。')
        normalized[name] = tuple(label.strip().upper() for label in labels)
    labels = [label for group in normalized.values() for label in group]
    if len(set(labels)) != len(labels):
        raise StepError('主要结局的出院去向分组包含重复取值。')
    return {group: ', '.join(map(sql_literal, labels)) for group, labels in normalized.items()}


def load_outcome(ctx, baseline):
    """Read one classified outcome per D25 baseline row, retaining its index."""
    groups = _disposition_groups(ctx.config)
    if (baseline.empty or baseline.index.name != 'stay_id' or not baseline.index.is_unique
            or baseline.index.hasnans or 't0' not in baseline or baseline['t0'].isna().any()):
        raise StepError('主要结局的 D25 基线索引或时间零点无效。')
    population_key = ctx.config['task_03']['design_final']['population_key']
    if population_key != 'analysis_population_d25':
        raise StepError('主要结局的数据范围未指向已锁定的 D25 人群。')

    keys = pd.DataFrame({'position': np.arange(len(baseline)), 'stay_id': baseline.index,
                         't0': baseline['t0'].to_numpy()})
    with ctx.connect() as db:
        ctx.bind_parquet(db, 'endpoint_population', ctx.derived(population_key))
        db.register('endpoint_baseline', keys)
        db.execute('''
            CREATE TEMP TABLE endpoint_index AS
            SELECT b.position, p.subject_id, p.hadm_id
            FROM endpoint_baseline b JOIN endpoint_population p
              ON p.stay_id = b.stay_id AND p.t0 = b.t0 AND p.era_role = 'primary'
        ''')
        population_n, matched, positions, people, admissions = db.execute('''
            SELECT (SELECT count(*) FROM endpoint_population), count(*), count(DISTINCT position),
                   count(DISTINCT subject_id), count(DISTINCT hadm_id)
            FROM endpoint_index
        ''').fetchone()
        if any(count != len(baseline) for count in (population_n, matched, positions, people, admissions)):
            raise StepError('主要结局的索引住院与完整 D25 主分析基线未能一一对应。')

        ctx.bind_parquet(db, 'endpoint_admissions', ctx.parquet('hosp', 'admissions'))
        db.execute(f'''
            CREATE TEMP TABLE endpoint_classified AS
            WITH disposition AS (
                SELECT p.position, a.hadm_id IS NOT NULL AS found, a.hospital_expire_flag AS death_flag,
                       nullif(upper(trim(a.discharge_location)), '') AS location
                FROM endpoint_index p LEFT JOIN endpoint_admissions a USING (subject_id, hadm_id)
            )
            SELECT position, found, death_flag IS NOT NULL AND death_flag NOT IN (0, 1) AS bad_death_flag,
                   CASE WHEN death_flag = 1 OR location IN ({groups['adverse']}) THEN 1
                        WHEN location IN ({groups['favorable']}) THEN 0
                        WHEN location IS NULL OR location IN ({groups['unknown']}) THEN NULL
                        ELSE -1 END AS outcome
            FROM disposition
        ''')
        count, positions, matches, invalid = db.execute('''
            SELECT count(*), count(DISTINCT position), count(*) FILTER (WHERE found),
                   count(*) FILTER (WHERE bad_death_flag OR outcome = -1)
            FROM endpoint_classified
        ''').fetchone()
        if count != len(baseline) or positions != count or matches != count:
            raise StepError('结局来源与 D25 主分析索引住院未能一一对应。')
        if invalid:
            raise StepError('D25 主要结局存在未映射去向或超出定义的死亡标记。')
        outcome = db.execute('SELECT outcome FROM endpoint_classified ORDER BY position').fetchdf()['outcome']
    return pd.Series(outcome.array, index=baseline.index, dtype='Float64', name='outcome')


def _outcome_design(baseline):
    if not {'insurance', 'stroke_type', 'ich_infratentorial'}.issubset(baseline.columns):
        raise StepError('主要结局模型缺少已锁定的基线协变量。')
    stroke = baseline['stroke_type'].astype('string')
    if not stroke.isin(('ischemic', 'ich')).all():
        raise StepError('主要结局模型的卒中类型无效。')
    ich = stroke.eq('ich')
    insurance = baseline['insurance'].astype('string').str.strip().replace('', pd.NA)
    insurance_dummies = pd.get_dummies(insurance, dummy_na=insurance.isna().any(), drop_first=True, dtype=float)
    try:
        infra = baseline['ich_infratentorial'].where(ich, False).astype('boolean')
    except (TypeError, ValueError):
        raise StepError('主要结局模型的幕下部位标记无效。') from None
    infra_dummies = np.column_stack((infra.fillna(False).to_numpy(dtype=float), infra.isna().to_numpy(dtype=float)))
    stroke_indicator = ich.to_numpy(dtype=float)
    return np.column_stack((np.ones(len(baseline)), insurance_dummies, stroke_indicator, infra_dummies,
                            infra_dummies * stroke_indicator[:, None]))


def _reduced_design(observed, prediction):
    try:
        _, triangular, order = qr(observed, mode='economic', pivoting=True)
    except NUMERICAL_ERRORS:
        raise OutcomeModelFailure('主要结局的模型矩阵分解失败。', model='outcome',
                                  failure_type='other') from None
    tolerance = max(observed.shape) * np.finfo(float).eps
    diagonal = np.abs(np.diag(triangular))
    rank = int(np.sum(diagonal > tolerance * diagonal[0]))
    kept = order[:rank]
    aliases = order[rank:]
    if aliases.size:
        try:
            relation = solve_triangular(triangular[:rank, :rank], triangular[:rank, rank:])
            reconstruction = prediction[:, kept] @ relation
        except NUMERICAL_ERRORS:
            raise OutcomeModelFailure('主要结局标准化的模型矩阵核查失败。', model='standardization',
                                      failure_type='other') from None
        if not np.allclose(prediction[:, aliases], reconstruction, rtol=tolerance, atol=tolerance):
            raise OutcomeModelFailure('保留且已知结局的克隆无法估计两种策略在全基线人群中的预测。',
                                      model='standardization', failure_type='rank_deficient')
    return observed[:, kept], prediction[:, kept]


def _check_separation(design, observed):
    # A separating direction has nonnegative signed margins and at least one positive margin.
    # Scaling the direction makes their sum at least one, so this is a feasibility check.
    signed = design * (2 * observed - 1)[:, None]
    constraints = -np.vstack((signed, signed.sum(axis=0)))
    upper = np.zeros(len(design) + 1)
    upper[-1] = -1
    try:
        result = linprog(np.zeros(design.shape[1]), A_ub=constraints, b_ub=upper,
                         bounds=(None, None), method='highs')
    except NUMERICAL_ERRORS:
        raise OutcomeModelFailure('主要结局的加权逻辑回归分离检查失败。', model='outcome',
                                  failure_type='other') from None
    if result.success:
        raise OutcomeModelFailure('主要结局的加权逻辑回归存在完全或准完全分离。', model='outcome',
                                  failure_type='separation')
    if result.status != 2:
        raise OutcomeModelFailure('主要结局的加权逻辑回归分离检查失败。', model='outcome',
                                  failure_type='other')


def _fit_outcome(observed, design, sample_weights):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', PerfectSeparationWarning)
            warnings.simplefilter('error', RuntimeWarning)
            fit = sm.GLM(observed, design, family=sm.families.Binomial(), freq_weights=sample_weights).fit()
    except (PerfectSeparationError, PerfectSeparationWarning):
        raise OutcomeModelFailure('主要结局的加权逻辑回归存在完全或准完全分离。', model='outcome',
                                  failure_type='separation') from None
    except NUMERICAL_ERRORS:
        raise OutcomeModelFailure('主要结局的加权逻辑回归无法稳定估计。', model='outcome',
                                  failure_type='other') from None
    if not fit.converged:
        raise OutcomeModelFailure('主要结局的加权逻辑回归未收敛。', model='outcome',
                                  failure_type='nonconvergence')
    return fit.params


def _standardized_probabilities(prediction, parameters):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            probabilities = expit(prediction @ parameters)
    except NUMERICAL_ERRORS:
        raise OutcomeModelFailure('主要结局的标准化预测计算失败。', model='standardization',
                                  failure_type='other') from None
    if not np.isfinite(probabilities).all():
        raise OutcomeModelFailure('主要结局的标准化概率含非有限值。', model='standardization',
                                  failure_type='other')
    if np.any((probabilities <= 0) | (probabilities >= 1)):
        raise OutcomeModelFailure('主要结局的标准化预测给出边界概率。', model='standardization',
                                  failure_type='other')
    return probabilities


def prepare_outcome_fit(baseline, weights, outcome, *, require_both_outcomes=True, covariates=None,
                        strategy_modifiers=None):
    """Build the locked clone fit and two full-cohort prediction matrices."""
    if (baseline.empty or not baseline.index.is_unique or baseline.index.hasnans
            or not isinstance(outcome, pd.Series) or not outcome.index.equals(baseline.index)
            or not outcome.dropna().isin((0, 1)).all() or set(weights) != {'A', 'B'}):
        raise StepError('主要结局、权重策略或基线样本索引无效。')

    if covariates is None:
        covariates = _outcome_design(baseline)
    else:
        covariates = np.asarray(covariates, dtype=float)
        if covariates.ndim != 2 or len(covariates) != len(baseline) or not np.isfinite(covariates).all():
            raise StepError('主要结局模型的基线设计矩阵无效。')
    modifiers = np.empty((len(baseline), 0)) if strategy_modifiers is None else np.asarray(strategy_modifiers, dtype=float)
    if modifiers.ndim != 2 or len(modifiers) != len(baseline) or not np.isfinite(modifiers).all():
        raise StepError('主要结局模型的策略交互矩阵无效。')
    design_by_arm = {
        strategy: np.column_stack((covariates, np.full(len(baseline), indicator), indicator * modifiers))
        for strategy, indicator in (('A', 1.0), ('B', 0.0))
    }
    targets = outcome.to_numpy(dtype=float, na_value=np.nan)
    arms = []
    for strategy, arm_design in design_by_arm.items():
        arm = weights[strategy]
        if not isinstance(arm, pd.Series) or not arm.index.is_unique:
            raise StepError('主要结局模型的策略权重索引无效。')
        positions = baseline.index.get_indexer(arm.index)
        try:
            values = arm.to_numpy(dtype=float, na_value=np.nan)
        except (TypeError, ValueError):
            raise StepError('主要结局模型的策略权重无效。') from None
        if (positions < 0).any() or not np.isfinite(values).all() or (values <= 0).any():
            raise StepError('主要结局模型的策略权重或样本索引无效。')
        known = np.isfinite(targets[positions])
        if not known.any():
            raise OutcomeModelFailure('至少一种策略缺少保留且结局已知的克隆。', model='outcome',
                                      failure_type='empty_level')
        observed = positions[known]
        arms.append((observed, values[known], arm_design[observed]))

    patient_indices = np.concatenate([arm[0] for arm in arms])
    observed = targets[patient_indices]
    if require_both_outcomes and not (np.any(observed == 0) and np.any(observed == 1)):
        raise OutcomeModelFailure('保留且已知结局的克隆仅有一个结局水平。', model='outcome',
                                  failure_type='empty_level')
    design = np.vstack([arm[2] for arm in arms])
    sample_weights = np.concatenate([arm[1] for arm in arms])
    prediction = np.vstack(tuple(design_by_arm.values()))
    design, prediction = _reduced_design(design, prediction)
    return OutcomeFitData(design, observed, sample_weights, prediction, patient_indices, int(np.isnan(targets).sum()))


def fit_locked_outcome(data):
    """Fit the original maximum-likelihood weighted logistic regression."""
    _check_separation(data.design, data.observed)
    return _fit_outcome(data.observed, data.design, data.weights)


def outcome_fit_summary(data, parameters):
    """Standardize fitted probabilities over the complete empirical baseline distribution."""
    probabilities = _standardized_probabilities(data.prediction, parameters)
    risk_a, risk_b = (float(values.mean()) for values in np.split(probabilities, 2))
    return (risk_a, risk_b, risk_a - risk_b, risk_a / risk_b, len(data.patient_indices),
            len(np.unique(data.patient_indices)), data.unknown_count)


def estimate_outcome(baseline, weights, outcome):
    """Return A and B risks, A−B, A/B, fitted clone and patient counts, and unknown outcomes."""
    data = prepare_outcome_fit(baseline, weights, outcome)
    return outcome_fit_summary(data, fit_locked_outcome(data))
