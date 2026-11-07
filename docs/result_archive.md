# Verified result archives

Call `archive_tree(source, destination, receipt, allowed_root=collection)` only for
explicitly selected, inactive result directories. Dataset adapters must first use
`lexical_pipeline.storage.guard_output_roots` for source, destination and receipt;
raw inputs and code directories are outside the adapter's permitted scope.
The caller must check cluster jobs as well as this helper's local open-file check.

An independent copy is SHA-256 verified before renaming the original inode tree.
The source is rechecked and retained as an absolute compatibility symlink. No
frozen JSON, result table, null array or figure is edited. Existing destinations,
external relative symlinks and changed source files fail closed. A receipt may be
replayed after interruption; unexpected copy contents require investigation.
Temporary verified copies are removed only after the published tree and old alias
match. Receipts and data stay in the owning result workspace, never Git.

Validation: `python -m pytest tests/test_result_archive.py -q`.

NFS cleanup recovery: after the destination and alias are fully verified, a partially
removed temporary copy may be resumed only when every remaining file/link matches the
original inventory. Unexpected files are preserved and abort cleanup. ENOTEMPTY/ENOENT
cleanup failures retry up to five times; receipts retain the publication state.
