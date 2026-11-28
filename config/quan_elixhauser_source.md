# Elixhauser 编码表来源

`quan_elixhauser_prefixes.csv` 将 ICD-9-CM 与 ICD-10 的 Quan Elixhauser 编码展开为版本、前缀和类别三列。31 个类别各自按版本核验。程序按本项目 D11 排除相应类别并使用 van Walraven 权重。

- 编码方法见 [Quan 等，2005](https://pubmed.ncbi.nlm.nih.gov/16224307/)。
- 权重方法见 [van Walraven 等，2009](https://pubmed.ncbi.nlm.nih.gov/19433995/)。
- 编码字段来自 Alessandro Gasparini 等维护的 `comorbidity` 源码公开实现，许可为 GPL（≥3）。[编码](https://github.com/ellessenne/comorbidity/blob/master/data-raw/make-mapping.R) · [权重](https://github.com/ellessenne/comorbidity/blob/master/data-raw/make-weights.R) · [类别层级](https://github.com/ellessenne/comorbidity/blob/master/R/assign0.R)

CSV SHA256 为 `12efc832e0b7271cc53ee928e40f5128289b49edaed27818c9a09bdaf57187f0`。
