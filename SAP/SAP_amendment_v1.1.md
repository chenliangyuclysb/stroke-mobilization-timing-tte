# SAP amendment v1.1

**2026-11-28. Computational amendment to SAP v1.0 §5.3 approved by the principal investigator under D26.**

## Reason for amendment

The primary analysis under SAP v1.0 had 3,206 failed bootstrap attempts out of 3,706 attempts (86.51%) before obtaining 500 successful replicates. The resulting confidence intervals were withdrawn. This amendment was decided after the primary point estimates were seen.

## Computational implementation

The strategy B complementary log-log denominator model's IRLS iteration limit increased from 100 to 500. The absolute deviance tolerance is fixed at the original value of 10⁻⁸. The existing removal of all-zero and aliased design columns and the D15 sparse-level rules continue to operate within each resample. Unobserved categorical levels contribute no indicator columns. The estimands, model specifications, covariates, weight definitions, outcome definition and standardization population follow SAP v1.0.

The original-sample standardized risks, risk difference and risk ratio were reproduced against the original report and matched the original estimates to four decimal places on the probability or ratio scale. The original report displayed the risk ratio to three decimal places. The comparison at four decimal places used the reproduced original fit.

## Validation and disposition

The original fake-outcome replay had 2,636 failures in 3,136 attempts. After the computational change, 2,426 of 2,926 attempts failed (82.91%) while obtaining 500 valid replicates. The dominant failures were nonfinite weights from the strategy B denominator (1,459), complete or quasi-complete separation in the outcome model (884), and nonconvergence of the strategy B denominator (83).

The amended computation exceeded the D26 maximum failure rate of 5%. The real-outcome bootstrap stopped at the validation gate. The original point estimates remain available in the primary analysis report. Its confidence intervals are withdrawn and no replacement confidence intervals were produced.

The locked SAP v1.0 file remains as originally approved.
