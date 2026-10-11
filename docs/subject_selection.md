# Optional behavioral subject policy (JIA-94)

Set `LEXPIPE_SUBJECT_POLICY=/absolute/path/subjects.json` **before launching** a
new analysis. Unset it to preserve the original cohort and trial policy. No
subjects are excluded by default. Existing `excluded_subj` arguments still apply;
the new exclusions are additive. No environment/package installation is needed.

```json
{"version": 1, "datasets": {
  "UniquenessPoint": {"*": [], "Decision": ["D0100"], "Repeat": [], "Passive": []},
  "LexicalNoDelay": {"*": [], "Decision": ["D0054"], "Repeat": [], "Passive": []}
}}
```

These IDs are examples, **not approved exclusions**. `*` excludes a subject in all
conditions of that dataset. A Decision rule does not remove Repeat/Passive.
`Yes_No`/`:=:` and `sub-` prefixes are accepted aliases; dataset keys use the
canonical BIDS task (`LexicalDecRepNoDelay` also aliases `LexicalNoDelay`). Unknown
condition keys and malformed IDs fail. Other datasets can use their own keys.

```bash
python -m lexical_pipeline.subject_selection --policy /absolute/path/subjects.json \
  --dataset UniquenessPoint --condition Decision --subjects D0028 D0100 D0144
LEXPIPE_SUBJECT_POLICY=/absolute/path/subjects.json python your_driver.py ...
# Existing sbatch scripts inherit the variable when --export=ALL is used.
sbatch --export=ALL,LEXPIPE_SUBJECT_POLICY=/absolute/path/subjects.json your_job.sh
```

A policy is frozen on first use per absolute path in each process. Keep it
immutable during jobs; use a new path and a new process for revisions. Its
resolved JSON, source path, and SHA256 are exposed by `policy_provenance()` and
logged once. Drivers should save this object in manifests/H5 metadata. Frozen
plans/caches must pass `require_policy_match`; legacy plans match only an unset
policy. Use new output/result roots for alternate cohorts; this switch does not
rewrite or remove old files, invalidate an already trained basis, or retroactively
change published results.

## API

- `subject_excluded(subject, dataset, condition, excluded=())`: task-local gate.
- `select_subjects(subjects, dataset, condition, excluded=())`: preserves order.
- `filter_subject_frame(df, dataset, subject_col="subject", condition_col=...)`:
  row-wise selection for mixed tasks, or pass a constant `subject`/`condition`.
- `require_subject`: explicit direct-cell request fails before I/O when excluded;
  batch planners omit excluded cells instead of falsely claiming completion.
- `excluded_subjects`: a list of conditions requests their **common cohort**, so
  exclusions are unioned. Use this for paired cross-task electrode matrices.
- `condition=None` applies only `*`, appropriate for initial discovery. A known
  condition must be supplied at the final analysis boundary.
- `policy=False` explicitly bypasses the environment; ordinary callers should
  leave `policy=None`. An empty policy returns original data without copying.

`rerp.design.filter_trials` accepts keyword-only `subject` and `dataset` for
per-subject trial tables. `lexicon.token_sets.retained_trial_counts` applies the
policy per `task_type` before token counts and accepts `dataset=`; when enabled
and omitted, dataset identity is loaded from `bids_root/code/dataset.toml`.
Neither changes CORRECT/NOISY_BSL/response-error semantics. The pre-Cue baseline
quality rule remains separate.

Audit of existing trial policies: [behavioral_filter_audit.md](behavioral_filter_audit.md).
