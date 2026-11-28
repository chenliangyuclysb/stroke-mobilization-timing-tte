# SAP amendments through v1.2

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
