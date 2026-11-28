# SAP amendments through v1.3

## SAP amendment v1.1

**2026-11-28. Computational amendment to SAP v1.0 §5.3 approved by the principal investigator under D26.**

### Reason for amendment

The primary analysis under SAP v1.0 had 3,206 failed bootstrap attempts out of 3,706 attempts (86.51%) before obtaining 500 successful replicates. The resulting confidence intervals were withdrawn. This amendment was decided after the primary point estimates were seen.

### Computational implementation

The strategy B complementary log-log denominator model's IRLS iteration limit increased from 100 to 500. The absolute deviance tolerance is fixed at the original value of 10⁻⁸. The existing removal of all-zero and aliased design columns and the D15 sparse-level rules continue to operate within each resample. Unobserved categorical levels contribute no indicator columns. The estimands, model specifications, covariates, weight definitions, outcome definition and standardization population follow SAP v1.0.

The original-sample standardized risks, risk difference and risk ratio were reproduced against the original report and matched the original estimates to four decimal places on the probability or ratio scale. The original report displayed the risk ratio to three decimal places. The comparison at four decimal places used the reproduced original fit.

### Validation and disposition

The original fake-outcome replay had 2,636 failures in 3,136 attempts. After the computational change, 2,426 of 2,926 attempts failed (82.91%) while obtaining 500 valid replicates. The dominant failures were nonfinite weights from the strategy B denominator (1,459), complete or quasi-complete separation in the outcome model (884), and nonconvergence of the strategy B denominator (83).

The amended computation exceeded the D26 maximum failure rate of 5%. The real-outcome bootstrap stopped at the validation gate. The original point estimates remain available in the primary analysis report. Its confidence intervals are withdrawn and no replacement confidence intervals were produced.

The locked SAP v1.0 file remains as originally approved.

## SAP amendment v1.2

**2026-11-28. Principal investigator decision D28 on primary confidence intervals and sensitivity analysis S16.**

### Rationale and timing

The principal investigator withdrew D27. D28 was decided after viewing the original primary point estimates and the now-withdrawn confidence intervals. The new primary interval method was specified before calculating or seeing any of the new intervals.

The SAP v1.0 implementation discarded and replaced 3,206 failed bootstrap attempts out of 3,706 (86.51%). In the D26 simulated-outcome validation, separation and nonfinite weights together accounted for more than 80% of attempts, making the original bootstrap procedure infeasible. The original confidence intervals are withdrawn. This includes the original risk-difference interval of −10.36 to 0.34 percentage points.

### Primary interval

The point estimates use the locked SAP v1.0 procedure in the original sample. The primary 95% intervals use a patient-clustered robust sandwich covariance for the weighted outcome regression. Clones from the same patient contribute to the same cluster. The final weights, truncation thresholds and observed standardization covariates are held fixed. Predictive-margin variances use the joint delta-method covariance for the two risks. The risk-difference interval is calculated on the original scale and the risk-ratio interval on the log scale and then exponentiated. These intervals are primary regardless of whether they contain the null.

### Sensitivity analysis S16

Strategy A retains its Firth model. Both strategy B cloglog models use the Jeffreys-prior penalized likelihood and retain their original offset. The weighted outcome model uses Firth logistic regression. The original sample and every resample use the same estimators. Strategy B weights are accumulated in log space and the within-strategy P1/P99 definition remains on the original weight scale.

The penalized estimator will be verified on public examples before use on study data. The gate consists of 500 simulated-outcome bootstrap attempts. A failure rate no greater than 5% permits the real-outcome analysis, with 500 valid patient-level bootstrap replicates and 95% percentile intervals. Otherwise S16 is reported as not estimable.

## SAP amendment v1.3

**2026-11-28. Principal investigator decision D29 on the remaining prespecified analyses.**

The investigator made this amendment after seeing the primary and S16 results and before seeing the remaining phase-two results. The approach applies to every prespecified result, irrespective of direction.

For SAP sections 5.6–5.8, originally planned bootstrap intervals use the D28 patient-clustered sandwich covariance and the delta method. If a binary outcome model separates or fails to converge in the original sample, use weighted Firth logistic regression with the same weights. If a sensitivity analysis requires re-estimated weights and the weight models separate, fail to converge or produce nonfinite weights, apply the S16 penalized fitting rules. Mark the fallback and report the analysis as not estimable if it still fails.

Any analysis with fewer than 10 events among uncensored clones in either strategy reports masked descriptive counts only. The ordinal discharge outcome uses a weighted proportional-odds model with a sandwich interval. A nonconvergent ordinal model is reported as not estimable. S14 computes a sandwich variance in each imputed dataset and combines estimates using Rubin’s rules. Every analysis that re-estimates weights must meet the design criteria of at least 50% Kish effective sample size in each strategy and a maximum absolute SMD of 0.20. When either criterion fails, report the descriptive diagnostics and mark the effect as not estimable.

Phase two reports secondary outcomes, 72-hour safety outcomes, prespecified subgroup estimates and interactions, S1–S15, E-values, descriptive outputs, participant flow and the consolidated results table, in that order. Counts under 10 are masked and figures omit time points with fewer than 10 patients at risk.

### D30 decisions within amendment v1.3

**2026-11-28. The principal investigator confirmed D29 and resolved the outstanding implementation questions after the six binary secondary analyses and before seeing the remaining corresponding results.**

1. **Ordinal discharge destination.** In each strategy's uncensored clones, both sides of every cumulative split must have at least 10 observations. If any split fails, merge the least frequent category into the less frequent of its neighbors, retaining at least three categories. If the resulting splits still lack support, report the effect as not estimable. Report the final grouping. The ordinal analysis is exploratory.
2. **72-hour safety.** The window is (t0, t0+72 h]. GCS, invasive ventilation and vasopressor events are observed in the index ICU and in subsequent ICU stays intersecting the window. Time outside an ICU generates no event and is not counted as unknown. Report the median observed ICU hours in each strategy. GCS decline of at least two points compares a complete same-charttime assessment with the t0 node. Use eye plus motor scores if either assessment is intubated. Use starts of invasive ventilation item 225792. Count a new included vasopressor, an included vasopressor started while not infused at t0, or a restart following a gap over 30 minutes. Time inpatient deaths by deathtime and include an out-of-hospital death with a dod date no later than the date containing t0+72 h.
3. **S2.** Estimate the additional ICU-transfer censoring weight in each strategy's window using a pooled complementary-log-log model with 12-hour intervals and offset log(observed hours/12). The denominator includes the core baseline variables and GCS, RASS or eye-score category, vasopressor use, FiO2 and SpO2. The stabilized numerator includes interval terms only. Multiply the transfer and original deviation weights before calculating within-strategy P1/P99 truncation. Apply D29 penalization if separation occurs.
4. **S4.** Re-evaluate D7 and D18 using strict t0 and re-extract covariates at strict t0. Preserve documented D25 adjudications. For new cases, apply the D3 keyword-positive exclusion. Report overlap and changes from the primary population.
5. **S14.** Impute baseline covariates previously handled by an explicit missing level or indicator. Retain the design-stage coding of time-varying covariates. Use predictive mean matching for continuous and ordered variables, logistic regression for binary variables and multinomial logistic regression for unordered factors. Include the observed primary outcome and observed out-of-bed activity within 24 hours as predictors. Generate 20 datasets under a fixed seed. Apply the design gate individually and pool all 20 with Rubin's rules. Flag the design gate as failed if fewer than 18 pass.
6. **S10–S12.** Reassess pre-t0 activity, t0, D7 and D18 using the revised JH-HLM thresholds for S10 and S11, retain existing D25 adjudications, and apply the D3 keyword-positive exclusion to newly qualifying cases. Report the changes in population. In S12 retain the original eligibility. Use the nearest preceding JH-HLM record of any level as the first out-of-bed time, with a floor of t0 plus one minute. Use that floor when the prior record is absent or at or before t0.

All other D29 conditions and the reporting order apply.
