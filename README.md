# Timing of out-of-bed mobilization after clinical stability in stroke intensive care

This repository contains the analysis code for a target trial emulation in adults admitted to intensive care with acute ischemic stroke or intracerebral hemorrhage. The primary comparison begins at the first eligible assessment and compares a strategy allowing mobilization within 24 hours with a strategy deferring mobilization for 24 hours. The primary outcome is adverse discharge destination. The SAP and amendments describe eligibility, strategy exceptions, weighting and inference.

**This repository contains no patient-level data.** The public history begins with a disclosure-reviewed snapshot. The original research repository, source data, clinical narratives, individual dates, review materials and operational logs stay in the credentialed environment. Field names in code identify the inputs a credentialed analyst must supply.

## Data access

Create a PhysioNet account, request credentialed access, complete the training specified on the project pages and sign the applicable data use agreements. Obtain each resource directly from PhysioNet and keep the files in an access-controlled local environment. The study uses [MIMIC-IV v3.1](https://physionet.org/content/mimiciv/3.1/), [MIMIC-IV-ED v2.2](https://physionet.org/content/mimic-iv-ed/2.2/) and [MIMIC-IV-Note v2.2](https://physionet.org/content/mimic-iv-note/2.2/).

## Run order in the original study

The original pipeline ran on Windows with Python 3.11. Use the paths and parameters in `config/config.yaml`. Resolve relative paths from the project root. Configure an interpreter and the licensed input archives on the analysis machine. Runtime dependencies include DuckDB, pandas, PyArrow, NumPy, SciPy, statsmodels, openpyxl, PyYAML, matplotlib, Pillow and tqdm. The numbered files in `scripts/` are entry points. Modules beginning with `task` are imported by those entry points.

| Stage | Entry points and dependencies |
| --- | --- |
| Prepare local data | Run `01a_unzip_verify.py`, `01b_to_parquet.py` and `01c_inventory.py` in order to verify the inputs, convert the source tables and inventory coverage. |
| Reconstruct eligibility and exposure | Run `02_0_extract_items.py`, then `02a_cohort.py`, `02b_time_grid.py` and `02c_exposure.py`. Use `02f_design_diagnostics.py` for design summaries. Generate the blinded workbook with `02d_review_workbook.py` and score it with `02e_score_review.py` after local manual review. |
| Audit the design | `03a_note_features.py` and `03b_covariates.py` build the local inputs. The `03e` through `03m` scripts implement the successive population, coverage, drainage, weighting and replication decisions. Use `03c_note_review_workbook.py` and, after blinded local review, `03d_score_note_review.py`. `03o_d25_population.py` finalizes the population using the review decisions. |
| Estimate outcomes | The locked pipeline ran `04_primary_analysis.py simulation` before `04_primary_analysis.py primary`. `04_d26_bootstrap.py` diagnoses the superseded bootstrap. `04_d28_analysis.py main` computes the adopted primary interval. Its `simulation` and `real` modes implement the penalized sensitivity analysis, subject to the simulation gate. `04_d29_phase2.py` implements the remaining analyses. |
| Prepare tables and figures | `05_manuscript.py` reads the study outputs to prepare manuscript tables and figures. |

The historical SAP gate checks a blob in the original Git history. The D28 comparison likewise reads a historical primary report. Replaying these checks requires the original controlled archive, and reproducing the final cohort requires the completed local reviews. The public checkout alone cannot reproduce those steps. The repository includes the disclosure-controlled [validation results](outputs/aggregate/05_validation_for_manuscript.md) and the [primary and secondary estimates](outputs/aggregate/manuscript/table_2_primary_and_secondary.csv).

## SAP provenance

The original SAP v1.0 lock commit is `03346e345d9c886b52faf707f2f323ee3d258d61`. Its original SHA-256 is `ea1781bc202b66efccc16de87fbf268e88c27a602009196e23da511eb17c3a38`. The retained record places this commit before the first recorded comparison of real outcomes between strategies. Aggregate outcome counts across the cohort were already available during design. A local Git timestamp does not independently establish the date of first analysis. The original commit identifiers refer to the controlled archive. File-level provenance for v1.0 and the amendments is recorded in the [SAP verification record](outputs/aggregate/SAP_provenance.md).

## License

The original project code is available under the MIT License. The Quan/Elixhauser mapping material and specified configuration entries have separate license terms. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). PhysioNet data are governed by their own access agreements.
