# HGA temporal permutation audit (JIA-149)

Pass `null_callback(stage, channel, record)` to `windowed_cluster_with_extent`
to retain the null used by the installed ieeg test. The callback may run in
worker threads. `stage` is `window` or `full_extent`; the latter is absent when
no cluster reaches a window edge. The default `None` uses the original path.

```python
from threading import Lock
records, lock = {}, Lock()
def collect(stage, channel, record):
    with lock:
        records.setdefault(stage, {})[channel] = record
# windowed_cluster_with_extent(..., null_callback=collect)
```

Each record contains every `cluster_null_max_size` draw in samples, the
observed statistic, pointwise p-values, statistic-null mean and sample SD, and
`statistic_null_mean_over_sem`. Full permutation t-statistic arrays and shuffle
indices are not saved. The cluster-size draws are sufficient to reconstruct
the upstream temporal cluster decision at the run's forming threshold.
Changing the forming threshold requires a new permutation run.

The adapter supports NumPy trials x channels x time, axis 0 and ignored channel
adjacency 1. It clones the installed function's globals to instrument its two
internal calls; it does not change its algorithm, RNG, baseline matching, or
mutate scipy/ieeg. Regression testing is required when upgrading ieeg. The
saved maximum lengths deliberately reproduce upstream's background-label
convention; this change is an audit, not a statistical-method migration.

`p_thresh` controls cluster formation, upstream cluster acceptance (the
upstream `p_cluster=None` default inherits it), and extent growth. The returned
`pvals` are pointwise permutation p-values, not cluster-corrected p-values;
the mask contains the cluster correction. Drivers can apply an additional
pointwise gate when selecting significant channels.

Correction is temporal and per channel. There is no correction over channels,
subjects, phases or tasks. Cluster-length nulls are nonnegative; inspect their
scale/quantiles, not centering at zero. The standardized statistic-null mean
is descriptive and is not another significance gate. With many channel/time
cells, isolated large standardized means are not evidence of systematic bias.
