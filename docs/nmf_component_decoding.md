# Fixed-network decoding preparation (JIA-80)

`decomposition.component_groups.load_component_groups(path, expected_sha256)`
validates the three named argmax groups. Names, not column indices, define
sensory/intermediate/motor. `select_channels_by_name` is an exact ordered join.

`decoding.preparation` provides pre-filter occurrence IDs, name-aligned phase
assembly, joint monotone channel/trial QC, and same-filesystem exclusive atomic
H5 publication. Input phase matrices are trial x channel x time. Joint QC uses
complete-time trial/channel cells: <=50% missing and >=3 clean trials for channels;
<=50% missing channels for trials in every network/phase; repeat until stable.

The current study fixes a pre-existing NMF basis (not independent holdout) and
uses trial-level rather than token-held-out CV. Group star differences do not
test group differences. Network sizes are not matched. These are interpretation
limits, not hidden preprocessing options.

`decode_windowed_permutation` adds `null_accuracy`; optional
`return_diagnostics=True` adds iteration-limit diagnostics. Defaults and numerical
computation are unchanged. Regression tests compare an exact tiny observed and
permutation calculation against pre-feature commit 4e7c7b0.

Run tests: `PYTHONPATH=src python -m unittest discover -s tests -v` in the project
conda environment, with writable MNE/Numba cache locations.
