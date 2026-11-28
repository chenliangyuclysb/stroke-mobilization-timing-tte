# Local handling of credentialed study data

Run analyses inside your authorized PhysioNet data environment. Keep the raw archives, extracted files, all patient-level derivatives, review keys, workbooks, exact review results and logs local. Run the scripts from this repository with a local environment configured in `config/config.yaml`. Supply the licensed inputs under the relative paths in that configuration.

Never print, paste, display, upload or commit individual records, identifiers, dates of clinical events or clinical notes. Do not inspect source rows or patient-level review materials with terminal tools or external services. Only the designated local scoring scripts may read completed review forms. The study used local human adjudication before finalizing eligibility. An independent reproduction requires that step.

Release only aggregate results after checking count suppression and complementary suppression across **all** released materials. Suppress counts below ten. Withhold percentages, totals and other cells when they would reveal a suppressed count directly or by subtraction. Source-table and column names in the analysis code describe the data schema.

Keep model and eligibility rules consistent with the approved study materials. Document unresolved design or provenance questions before running analyses that depend on them. Preserve the SAP and outcome-history verification in the primary analysis scripts.
