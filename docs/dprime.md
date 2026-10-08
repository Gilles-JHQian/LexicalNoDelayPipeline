# Trial-distribution d′ (JIA-174 / JIA-215 / JIA-216)

`lexical_pipeline.stats.effect_size.dprime(first, second, axis=0)` returns
`(mean(first)-mean(second))/sqrt((var(first)+var(second))/2)` and class
moments/counts. Variances are sample variances (`ddof=1`); NaNs are omitted
within each sample and infinities are rejected. A missing sample variance or
nonpositive pooled variance yields NaN. No variance floor, clipping, Hedges
correction, row L2 normalization, selection or inferential test is applied.

For lexicality, pass Nonword first for canonical Nw−Wd positive d′; negate
the result for WdNw. `dprime_from_moments` supports already computed moments.
Drivers own the trial policy, time windows, missing-row policy and saved
provenance. NMF callers must explicitly handle undefined entries before fit.
