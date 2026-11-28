# Third-party notices

The MIT license in this repository applies to original study code. The following resources incorporate material from Alessandro Gasparini and contributors' R package `comorbidity`, distributed under GPL-3.0-or-later.

- `config/quan_elixhauser_prefixes.csv` presents the ICD coding maps as version, prefix and comorbidity category. [Upstream mapping](https://github.com/ellessenne/comorbidity/blob/master/data-raw/make-mapping.R)
- The `hierarchy` and `weights` entries under `task_03.covariates.elixhauser` in `config/config.yaml` represent the upstream category hierarchy and the van Walraven weighting scheme. The study's exclusion rules are given separately. [Hierarchy](https://github.com/ellessenne/comorbidity/blob/master/R/assign0.R) · [Weights](https://github.com/ellessenne/comorbidity/blob/master/data-raw/make-weights.R)

The adapted resources retain GPL-3.0-or-later. The license text is included in [LICENSES/GPL-3.0.txt](LICENSES/GPL-3.0.txt). Package authorship and licensing are documented in the [upstream package description](https://github.com/ellessenne/comorbidity/blob/master/DESCRIPTION). The original method publications are cited in [the mapping source note](config/quan_elixhauser_source.md).

MIMIC datasets are obtained separately under their respective PhysioNet terms. Software dependencies are installed separately under their respective licenses.
