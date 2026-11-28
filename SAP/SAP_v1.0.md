# Statistical Analysis Plan

**Timing of out-of-bed mobilization after clinical stabilization in patients with acute stroke requiring intensive care: a target trial emulation using MIMIC-IV**

| Item | Content |
|---|---|
| Document status | **Version 1.0. Approved by the principal investigator (Liangyu Chen) on 2026-11-28; locked before any outcome analysis.** |
| Draft date | 2026-11-28 |
| Principal investigator | Liangyu Chen, Cixi People's Hospital, Wenzhou Medical University |
| Data | MIMIC-IV v3.1; MIMIC-IV-Note v2.2; MIMIC-IV-ED v2.2 (PhysioNet credentialed access) |
| Registration | Not prospectively registered. This SAP is finalized and version-locked (git commit hash and SHA-256 recorded) before any outcome analysis. It will be provided as a supplementary file. |
| Decision log | config/decisions_01.md, decisions_02.md, decisions_03.md (decisions D1–D25, all dated, all made before outcome analysis) |
| Reporting guidelines | TARGET (2025); RECORD |

## 0. Outcome-blinding statement

All design steps (cohort construction, exposure derivation, eligibility at time zero, covariates, weight models and design diagnostics) were completed without access to outcomes by exposure group. Before this SAP is locked, the only outcome information computed was (i) overall counts of the three disposition classes in the full cohort (n = 2,817), and (ii) the total number of adverse outcomes in the analysis population (one number, not stratified by strategy). No outcome was tabulated by strategy, by adherence status, or by any covariate.

## 1. Objective

To estimate, among adults with acute ischemic stroke or intracerebral hemorrhage receiving ICU-level neurocritical care who have reached prespecified observable activity conditions, the per-protocol effect of first out-of-bed (OOB) mobilization within 24 hours versus no OOB mobilization during the first 24 hours on adverse discharge disposition.

## 2. Specification of the target trial and its emulation

| Component | Target trial | Emulation in MIMIC-IV |
|---|---|---|
| Eligibility | Adults (≥18 y) with acute ischemic stroke or ICH in an ICU-level unit, ≥24 h after hospital admission, meeting observable activity conditions, not yet mobilized out of bed, not invasively ventilated, GCS motor ≥5, not on comfort measures | Section 3; time zero (t0) is the first 12-h evaluation node satisfying all criteria |
| Strategies | A: first OOB within 24 h after t0. B: no OOB during the first 24 h after t0, then usual care | OOB = JH-HLM level ≥4 recorded in the ICU (Section 4.3) |
| Allowed deviations (A) | Not mobilized because conditions are no longer met, death, ICU discharge or transition to comfort measures within 24 h | Decision D4 (Section 4.4) |
| Assignment | Randomized | Cloning at t0; adjustment for baseline and time-varying confounding by inverse probability of censoring weights (IPCW) |
| Start of follow-up | Assignment | t0 |
| End of strategy constraints | ICU discharge | Transfer out of the ICU ends strategy constraints; clones are not censored at transfer (primary) |
| Follow-up | Until hospital discharge; 90 days | Hospital discharge time; date of death (patients.dod) |
| Primary outcome | Adverse discharge disposition | Section 4.5 |
| Causal contrast | Per-protocol effect | Clone–censor–weight (CCW) |
| Effect measures | Risk difference (primary), risk ratio | Standardized risks from a weighted outcome model |

## 3. Study population

### 3.1 Data years

- Primary analysis: admissions with approximate year 2017–2019 (JH-HLM documentation covers ≥95% of observable 12-h blocks; discharge summaries available).
- 2020–2022: temporal replication cohort, **descriptive only** (decision D24; effect estimation not performed because weighted balance failed after the prespecified remedy; no discharge summaries).
- 2014–2016: descriptive only (JH-HLM documented in 47% of observable 12-h blocks in true ICUs, so exposure cannot be classified reliably).

### 3.2 Cohort construction (in order)

1. Hospital admissions with principal diagnosis (seq_num = 1) of acute ischemic stroke (ICD-9 43301, 43311, 43321, 43331, 43381, 43391, 43401, 43411, 43491; ICD-10 I63) or ICH (ICD-9 431; ICD-10 I61); age ≥18 at admission (anchor_age + admission year − anchor_year).
2. Exclusions (any diagnosis position): subarachnoid hemorrhage (430, I60); traumatic intracranial injury (851–854; S06 except S06.0); brain tumor (191, 198.3, 225.0, 237.5; C71, C79.3, D33, D43).
3. First ICU stay within the earliest qualifying stroke admission, entered within 24 h of hospital admission; ICU-level units include true ICUs, Neuro Intermediate and Neuro Stepdown.
4. Exclude admissions from a skilled nursing facility.
5. One admission per patient (the earliest qualifying admission in 2014–2022), assigned to its data period.
6. Time zero found (Section 4.2).
7. D18: at t0, no invasive mechanical ventilation and GCS motor score ≥5 (otherwise a structural positivity violation: in each of these strata, fewer than 10 patients were mobilized out of bed within 24 h, in both the primary and the replication periods).
8. D7: patients with an external ventricular or lumbar drain in place at any evaluation node from the first node to the earlier of ICU discharge and t0 + 48 h are excluded, because drain status was fully determinable in only 17/43 (39.5%) of such patients (threshold 70%).
9. D25: in-hospital-onset stroke confirmed by blinded chart review is excluded (<10 patients excluded at this step).

Primary analysis population: **451 patients** (design-stage count).

## 4. Definitions

### 4.1 Time grid

Evaluation nodes every 12 h starting 24 h after hospital admission, restricted to the ICU stay; each node uses the preceding 4 h of data (lookback window).

### 4.2 Observable activity conditions and time zero

A node is *eligible* when all of the following are met in the lookback window: MAP 65–110 mmHg; HR 50–130/min; SpO₂ ≥90%; FiO₂ ≤0.6 (missing FiO₂ treated as met; 21–100 read as percent, 0.21–1 as fraction); PEEP ≤10 cmH₂O; RR ≤30/min; ICP <20 mmHg when monitored; no new vasopressor start or dose increase within the preceding 2 h (continuous infusions of norepinephrine, epinephrine, phenylephrine, dopamine, vasopressin, angiotensin II; gaps ≤30 min treated as continuous); GCS decline <2 points versus the most recent complete GCS 12–20 h earlier (eye + motor when verbal is "No Response-ETT"); RASS −2 to +1 when recorded; if RASS is not recorded and the patient is neither invasively ventilated nor on a continuous sedative or analgesic infusion, GCS eye-opening ≥3 is used instead (TASK_02 decision 15); external ventricular or lumbar drains clamped or removed (status valid for ≤12 h); not on comfort measures only (Code Status itemid 223758). HR, MAP, SpO₂ and GCS must be observed; otherwise the node is *unknown*.

Conditions in the original protocol that could not be operationalized from structured data and are therefore not used: bed-rest orders; stable follow-up imaging after ICH; blood-pressure treatment targets; post-thrombectomy immobilization period; active bleeding; planned surgery.

**Time zero (t0)**: the first eligible node at which the patient has no prior JH-HLM record of level ≥4. Patients already mobilized before their first eligible node are not eligible.

### 4.3 Exposure

OOB mobilization = JH-HLM (itemids 229321, 229319) level ≥4 (transfer to chair/commode or higher); level = leading digit of the recorded value (2a, 2b, 2c → 2; 2c "lift to chair/bed" is a mechanical lift and does not count). The RN daily mobility goal (229742) is a goal, not an activity, and is not used. Time of OOB = charttime of the first qualifying record after t0 during the ICU stay; a record at the same time as ICU discharge counts as an ICU mobilization.

### 4.4 Strategy adherence and artificial censoring

- Clone A is artificially censored at t0 + 24 h if no OOB has been recorded in (t0, t0 + 24 h] and no allowed reason occurred. Allowed reasons (D4): any evaluation node in the grace period classified as not eligible, death, ICU discharge, or transition to comfort measures. A node classified as unknown is not an allowed reason.
- Clone B is artificially censored at the time of the first OOB record in (t0, t0 + 24 h].
- ICU discharge ends strategy constraints; clones are not censored at ICU discharge (primary analysis).
- A death within the grace period counts toward each strategy with which the clone was still compatible at the time of death.

### 4.5 Outcomes

**Primary outcome**: adverse discharge disposition, defined as discharge to a skilled nursing facility, chronic/long-term acute care, hospice, or in-hospital death (discharge_location "DIED" or hospital_expire_flag = 1). Favorable: home, home health care, acute rehabilitation, assisted living. Unknown: other acute hospital, other or psychiatric facility, against medical advice, or missing.

**Secondary outcomes**
1. Each component of the primary outcome (SNF, LTAC, hospice, in-hospital death).
2. In-hospital death.
3. All-cause death within 90 days after t0 (patients.dod; patients without a recorded date of death are assumed alive).
4. Discharge home (home or home health care).
5. Discharge disposition as an ordinal scale: home; home health care; acute rehabilitation or assisted living; SNF or LTAC; hospice or death.

**Safety outcomes** (within 72 h after t0, structured data only)
1. GCS decline ≥2 points from the t0 value (eye + motor if intubated).
2. New invasive mechanical ventilation.
3. New vasopressor initiation.
4. Death.

Falls, hemorrhagic transformation and hematoma expansion are not analyzed because no validated structured source is available.

Length of stay and AM-PAC scores are not analyzed as outcomes (AM-PAC Basic Mobility recorded at least once in 10.4% of the analysis population).

### 4.6 Covariates

Baseline (at or before t0): age; sex; race group; insurance; marital status; language; stroke type; in-hospital thrombolysis (eMAR administration, ED Pyxis dispensing, or ICD-10-PCS 3E03317 / ICD-9 99.10; catheter-clearance doses ≤2 mg excluded); thrombolysis at an outside hospital (Z92.82 / V45.88 or discharge-summary text); thrombectomy (ICD-10-PCS 03C[GHJKLPQ][34]Z[Z7], ICD-9 39.74); outside-hospital transfer; admission location; GCS eye and motor; worst limb strength (0–5, missing); RASS or eye-opening substitute category; CAM-ICU status; MAP, HR, SpO₂, RR, FiO₂, PEEP; vasopressor; ICP monitoring; care unit group; hours from admission to t0 (24 / 36 / ≥48); PT or OT consult before t0; DNR/DNI (yes / no / not documented); Elixhauser score (van Walraven; excluding paralysis, other neurological disorders, fluid and electrolyte disorders, coagulopathy and weight loss); dementia (Quan Charlson); discharge to SNF, LTAC, rehabilitation or home health after any admission in the 365 days before the index admission; intraventricular hemorrhage and infratentorial location from the first head CT report (ICH only; interacted with stroke type).

Time-varying (at the start of each 12-h block in the strategy window): GCS, RASS or eye-opening category, MAP, HR, SpO₂, FiO₂, invasive ventilation, vasopressor, drain status, node status (eligible / unknown).

NIHSS is documented in too few discharge summaries (22% extracted; the term appears in 42% of summaries; exact agreement with blinded manual review below 95%) and is used only in a sensitivity analysis. Premorbid function could not be extracted from text because the Social History section was empty in 88.7% of summaries; the structured proxies above are used instead.

## 5. Statistical analysis

### 5.1 Weights (fixed at the design stage; not modified after outcome analysis begins)

- **Clone B**: pooled complementary log-log model for OOB in each 12-h block, with offset log(observable hours/12); predictors: baseline covariates plus time-varying covariates at block start; prespecified restricted cubic splines (knots at the 10th, 50th and 90th percentiles; linear when fewer than 3 distinct knots). Weight = ∏ (1 − ĥ_numerator)/(1 − ĥ) over blocks at risk; frozen after ICU discharge or death.
- **Clone A**: clones that are mobilized or have an allowed reason in the first 12-h block receive weight 1. For clones still at risk at t0 + 12 h, a Firth-penalized logistic model estimates the probability of OOB or an allowed reason in the second block (predictors: prespecified core baseline set plus covariates at the t0 + 12 h node; sparse levels merged); weight = p̄/p̂, where p̄ comes from an intercept-only model in the same risk set.
- Stabilized weights are truncated at the 1st and 99th percentiles within each strategy.

### 5.2 Primary analysis

- Clone-level data restricted to clones not artificially censored, each with its final weight.
- Weighted logistic regression of the primary outcome on strategy plus the prespecified doubly robust adjustment set (covariates with weighted absolute SMD >0.10 at the design stage): **insurance; infratentorial location (× stroke type)**.
- Standardized risks under each strategy are obtained by averaging predicted probabilities over the baseline covariate distribution of all 451 patients. Primary estimate: risk difference R_A − R_B (negative values favor strategy A); also risk ratio R_A/R_B.
- Patients with unknown discharge disposition are excluded from the outcome model only (their clones still contribute to weight estimation); their number is reported.

### 5.3 Confidence intervals

Nonparametric bootstrap with 500 replicates, resampling patients (both clones together) with replacement. In each replicate, all weight models (including Firth estimation, sparse-level merging rules and truncation thresholds), the outcome model and the standardization are re-estimated. Percentile 95% confidence intervals. Replicates in which a model fails to converge are recorded and replaced; their number is reported.

### 5.4 Missing data

Primary analysis: the design-stage coding is retained (categorical variables with an explicit missing or "not documented" level; continuous variables with median imputation plus a missing indicator; FiO₂ = 0.21 and PEEP = 0 when missing in non-ventilated patients). Sensitivity analysis: multiple imputation by chained equations (m = 20) for covariates coded with missing indicators, with the full weighting and outcome procedure applied in each imputed dataset and results combined by Rubin's rules (bootstrap standard errors with 200 replicates per imputation).

### 5.5 Design diagnostics (completed before outcome analysis)

Positivity: both strategies observed in every propensity score quintile. Effective sample size (Kish) at the end of the grace period: strategy A 307.7 of 327 (94.1%); strategy B 201.0 of 262 (76.7%). Maximum stabilized weight after truncation: A 2.12; B 3.98. All weighted absolute SMDs ≤0.20; two exceeded 0.10 (insurance 0.101; infratentorial location 0.115) and form the doubly robust adjustment set. Delay window: the prespecified rule required ≥300 per-protocol patients in both strategies for a 48-h window; strategy B with 48 h had 198, so the 24-h window is primary.

### 5.6 Secondary and safety outcomes

Binary secondary and safety outcomes are analyzed with the same weights, doubly robust adjustment set, standardization and bootstrap as the primary outcome. The ordinal disposition outcome is analyzed with weighted proportional odds regression (common odds ratio with bootstrap CI). Secondary and safety outcomes are interpreted as supportive.

### 5.7 Prespecified subgroups (exploratory)

Stroke type (ischemic vs ICH); age (<75 vs ≥75 years); care unit (true ICU vs Neuro Intermediate or Stepdown). Weights are estimated in the full population; the outcome model adds a strategy × subgroup interaction; standardized risk differences within each subgroup and their difference are reported with bootstrap CIs. No subgroup result is interpreted as confirmatory.

### 5.8 Sensitivity analyses

Each sensitivity analysis that changes the population, exposure or censoring re-estimates the weights with the prespecified model and is reported only if the design gate is met (Kish ESS ≥50% of the unweighted number in both strategies and all weighted absolute SMDs ≤0.20); otherwise it is reported as not estimable, with descriptive results.

| # | Analysis |
|---|---|
| S1 | Strategy B with a 48-h window (A vs B-48), with its prespecified doubly robust set (rass_eye_score, PEEP, race group, marital status, admission location) |
| S2 | ICU discharge within the strategy window censors both clones, with IPCW for discharge (predictors: GCS, RASS or eye category, vasopressor, oxygen requirement, baseline covariates) |
| S3 | Unknown evaluation nodes count as allowed reasons for strategy A |
| S4 | Strict RASS rule (RASS required at every node; no eye-opening substitute) |
| S5 | Unknown discharge disposition counted as adverse |
| S6 | Unknown discharge disposition counted as not adverse |
| S7 | Exclude patients monitored only after thrombolysis (thrombolysis, no thrombectomy, and no ventilation, vasopressor or drain before t0) |
| S8 | Exclude outside-hospital transfers |
| S9 | True ICUs only |
| S10 | OOB threshold JH-HLM ≥3 (sitting at the edge of the bed) |
| S11 | OOB threshold JH-HLM ≥5 (standing) |
| S12 | OOB time moved to the preceding JH-HLM record (JH-HLM records the highest level since the last documentation) |
| S13 | Weights truncated at the 5th/95th percentiles; untruncated weights |
| S14 | Multiple imputation (Section 5.4) |
| S15 | Ischemic stroke with an extracted admission NIHSS, adding NIHSS to the weight and outcome models (exploratory) |

### 5.9 Bias analysis

E-values for the primary risk ratio and for the confidence limit closer to the null.

### 5.10 Descriptive analyses

Study flow (TARGET/RECORD diagram); baseline characteristics at t0 by observed early OOB status (unweighted) and weighted SMDs; cumulative incidence of first OOB after t0 with ICU discharge and death as competing events, by stroke type and care unit; highest JH-HLM level within 48 h; the same descriptive measures for the 2020–2022 cohort and the excluded ventilated / GCS-motor-≤4 patients (baseline only for the latter).

### 5.11 Interpretation

The primary analysis is the only confirmatory analysis. No adjustment for multiple comparisons is made; secondary, safety, subgroup and sensitivity results are interpreted as supportive or exploratory. A confidence interval including zero will be reported as no clear evidence of a difference, not as evidence of equivalence. Results are reported in full regardless of direction.

## 6. Deviations from the original protocol (version 4)

| Protocol v4 | This SAP | Reason |
|---|---|---|
| Primary period 2014–2019 | 2017–2019; 2014–2016 descriptive | JH-HLM documented in 47% of observable blocks in 2014–2016 true ICUs |
| RASS required | Eye-opening substitute when not ventilated or sedated | RASS is rarely charted in awake patients; requiring it delayed or blocked t0 |
| Population included ventilated patients | No invasive ventilation and GCS motor ≥5 at t0 | Structural positivity violation |
| Patients with drains retained if status determinable | Excluded | Patient-level determinability 39.5% (<70%) |
| NIHSS as core confounder | Sensitivity analysis only | Extraction 22%; agreement <95% |
| Premorbid function from text; premorbid dependence excluded | Structured proxies; no text-based exclusion | Social History empty in 88.7% of summaries |
| Delay window 24 or 48 h by rule | 24 h | Prespecified rule (B-48 per-protocol 198 < 300) |
| Temporal replication 2020–2022 | Descriptive only | Weighted balance failed after the prespecified remedy |
| AM-PAC functional outcome | Not analyzed | Coverage 10.4% |
| Several activity conditions (bed rest, imaging, procedures) | Not used | Not identifiable from structured data |
| Weekend covariate | Not used | MIMIC-IV date shifting does not preserve the day of the week |
| Subgroups NIHSS ≤16 / >16 and ventilation | Care unit subgroup instead | NIHSS sparsely documented; ventilated patients excluded |
| Weight model unspecified | Firth model for strategy A; one prespecified balance round; doubly robust adjustment | Separation in the initial model (coding artifact corrected) and residual imbalance |

## 7. Software, reproducibility and data governance

Python 3.11 (DuckDB, pandas, statsmodels, NumPy, SciPy) on a local workstation. All scripts, configuration and decision logs are version-controlled; this SAP is committed before any outcome script is run, and the commit hash and SHA-256 checksum are recorded. Patient-level data never leave the local machine; AI coding assistants receive only aggregate outputs, with counts below 10 masked, in line with the PhysioNet data use agreement. Code will be made available on reasonable request or in a public repository without data.
