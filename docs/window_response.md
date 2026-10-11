# Window responses and subject-level inference

`stats.window_response` provides trial × channel temporal means with explicit
finite-sample counts, subject-level zero-mean t tests/95% CIs, and the omnibus
Hotelling T² test for task contrasts of subject lexicality effects. No data
loading, electrode selection, ROI aggregation or task-specific policy is hidden
in these helpers. Window endpoints are inclusive sample comparisons; partial
NaN windows return NaN, not zero or an average over a different time support.

The task test forms Δ(task_j)−Δ(task_0), computes n m' S^-1 m, and transforms
with F=(n−p)/(p(n−1))*T², df=(p,n−p). Subjects are independent; contrasts are
assumed multivariate normal. Degenerate covariance/variance returns an explicit
status, not a pseudoinverse or fabricated p value. Univariate CIs are marginal,
not multiplicity-adjusted. These tests condition on the observed item set;
crossed-token mixed models and equivalence are distinct analyses.

Formula reference: https://online.stat.psu.edu/stat505/Lesson07
