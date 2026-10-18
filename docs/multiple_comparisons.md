# Benjamini–Hochberg correction (JIA-235)

`lexical_pipeline.stats.multiple_comparisons.benjamini_hochberg(pvalues, alpha=...)`
accepts one complete 1-D family. It wraps SciPy `false_discovery_control(method="bh")`
and returns `BHResult(p_adjusted, reject, family_size, alpha, raw_p_cutoff)`.
`reject` is `p_adjusted <= alpha`; cutoff is the largest rejected raw p or `None`.
Empty input is supported; nonnumeric, nonfinite and out-of-range input is rejected.
Arrays preserve input order and the input is never modified. This additive API
changes no existing permutation/H5 contract, driver default, or production output.

Caller responsibilities: deduplicate two directional views of one two-sided test,
apply fixed label-blind inclusion to all tests, assemble a prespecified family,
retain nonsignificant p-values, and assign direction only after correction. Family
policy, subject/channel identities, filesystem I/O and figures remain outside core.
Do not turn missing p-values into zeros or silently omit them. Preserve Monte Carlo
resolution: correction does not add precision or repair marginal-p calibration.

BH-adjusted p is not a posterior probability. FDR control requires valid p-values
and independence or appropriate positive dependence; it does not imply separate
control within directions, ROIs or overlap components. The adapter does not certify
those assumptions. See [SciPy documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.false_discovery_control.html).
