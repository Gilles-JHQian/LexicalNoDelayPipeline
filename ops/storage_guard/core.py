"""Fail-closed storage inventory and missing-only recovery primitives.

The module intentionally has no dependency on the scientific Python stack.  It
must remain runnable from a stock Python installation while the conda
environment or a driver checkout is unavailable.
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import hashlib
import json
import os
import shutil
import socket
import stat
import tempfile
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Callable, Literal, Mapping, Sequence


SCHEMA_VERSION = 1
COPY_BUFFER_BYTES = 8 * 1024 * 1024


class GuardError(RuntimeError):
    """Raised when an operation cannot preserve the storage-guard contract."""


def _kind(mode: int) -> str:
    if stat.S_ISREG(mode):
        return "file"
    if stat.S_ISDIR(mode):
        return "directory"
    if stat.S_ISLNK(mode):
        return "symlink"
    return "unsupported"


def _safe_relative_path(value: str) -> PurePosixPath:
    if not isinstance(value, str) or "\x00" in value:
        raise GuardError(f"unsafe relative path: {value!r}")
    rel = PurePosixPath(value)
    if rel.is_absolute() or not rel.parts or any(part in {"", ".", ".."} for part in rel.parts):
        raise GuardError(f"unsafe relative path: {value!r}")
    return rel


def _path_for(root: Path, relative_path: str) -> Path:
    rel = _safe_relative_path(relative_path)
    return root.joinpath(*rel.parts)


@dataclasses.dataclass(frozen=True, slots=True)
class Entry:
    """A source-truth filesystem entry captured without following symlinks."""

    relative_path: str
    entry_type: str
    size_bytes: int
    mode: int
    uid: int
    gid: int
    mtime_ns: int
    atime_ns: int
    ctime_ns: int
    inode: int
    nlink: int
    symlink_target: str | None = None
    content_sha256: str | None = None

    @classmethod
    def from_path(cls, root: Path, path: Path) -> "Entry":
        info = path.lstat()
        kind = _kind(info.st_mode)
        if kind == "unsupported":
            raise GuardError(f"unsupported filesystem entry: {path}")
        rel = path.relative_to(root).as_posix()
        return cls(
            relative_path=rel,
            entry_type=kind,
            size_bytes=info.st_size,
            mode=stat.S_IMODE(info.st_mode),
            uid=info.st_uid,
            gid=info.st_gid,
            mtime_ns=info.st_mtime_ns,
            atime_ns=info.st_atime_ns,
            ctime_ns=info.st_ctime_ns,
            inode=info.st_ino,
            nlink=info.st_nlink,
            symlink_target=os.readlink(path) if kind == "symlink" else None,
        )

    def with_hash(self, digest: str) -> "Entry":
        return dataclasses.replace(self, content_sha256=digest)

    def to_record(self, **extra: object) -> dict[str, object]:
        record = {"record_type": "entry", **dataclasses.asdict(self)}
        record.update(extra)
        return record

    @classmethod
    def from_record(cls, record: Mapping[str, object]) -> "Entry":
        fields = {field.name for field in dataclasses.fields(cls)}
        missing = sorted(fields.difference(record))
        if missing:
            raise GuardError(f"manifest entry is missing fields: {', '.join(missing)}")
        entry = cls(**{name: record[name] for name in fields})  # type: ignore[arg-type]
        _safe_relative_path(entry.relative_path)
        if entry.entry_type not in {"file", "directory", "symlink"}:
            raise GuardError(f"manifest has unsupported entry type: {entry.entry_type!r}")
        return entry


def scan_tree(root: Path) -> list[Entry]:
    """Return a deterministic, non-following inventory below *root*.

    The root itself is represented by manifest metadata rather than an Entry.
    Directory names are sorted in-place so two scans of an unchanged tree have
    the same entry order.
    """

    root = root.absolute()
    if not root.is_dir():
        raise GuardError(f"source root is not a directory: {root}")

    def raise_walk_error(error: OSError) -> None:
        raise GuardError(f"cannot scan source tree {root}: {error}") from error

    paths: list[Path] = []
    for current, dirnames, filenames in os.walk(
        root,
        topdown=True,
        onerror=raise_walk_error,
        followlinks=False,
    ):
        dirnames.sort()
        filenames.sort()
        current_path = Path(current)

        real_dirs: list[str] = []
        for name in dirnames:
            path = current_path / name
            entry = Entry.from_path(root, path)
            paths.append(path)
            if entry.entry_type == "directory":
                real_dirs.append(name)
        dirnames[:] = real_dirs

        for name in filenames:
            paths.append(current_path / name)

    # Directory enumeration can update a directory's atime on some mounts.  Take
    # the authoritative metadata snapshot only after traversal has finished so
    # the inventory operation itself cannot make two immediate scans differ.
    entries = [Entry.from_path(root, path) for path in paths]
    entries.sort(key=lambda entry: entry.relative_path)
    return entries


@contextlib.contextmanager
def _open_read_noatime(path: Path) -> BinaryIO:
    """Open a regular file without following symlinks or intentionally changing atime."""

    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    noatime = getattr(os, "O_NOATIME", 0)
    try:
        descriptor = os.open(path, flags | noatime)
    except OSError as exc:
        if not noatime or exc.errno not in {errno.EPERM, errno.EACCES, errno.EINVAL}:
            raise
        descriptor = os.open(path, flags)
    with os.fdopen(descriptor, "rb", buffering=0) as handle:
        yield handle


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with _open_read_noatime(path) as handle:
        while chunk := handle.read(COPY_BUFFER_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        directory_descriptor = os.open(path.parent, directory_flags)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def write_manifest(
    output: Path,
    *,
    root: Path,
    root_id: str,
    snapshot_id: str,
    entries: Sequence[Entry],
    entry_extra: Mapping[str, Mapping[str, object]] | None = None,
    metadata: Mapping[str, object] | None = None,
) -> str:
    """Atomically write JSONL plus a SHA-256 sidecar and return its digest."""

    header: dict[str, object] = {
        "record_type": "manifest",
        "schema_version": SCHEMA_VERSION,
        "tool": "ops.storage_guard",
        "tool_version": 1,
        "snapshot_id": snapshot_id,
        "snapshot_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": socket.gethostname(),
        "root_id": root_id,
        "root": str(root.absolute()),
        "entry_count": len(entries),
    }
    if metadata:
        header.update(metadata)

    extra_by_path = entry_extra or {}
    lines = [json.dumps(header, sort_keys=True, separators=(",", ":"))]
    for entry in entries:
        extra = extra_by_path.get(entry.relative_path, {})
        lines.append(json.dumps(entry.to_record(**extra), sort_keys=True, separators=(",", ":")))
    payload = "\n".join(lines) + "\n"
    _atomic_text(output, payload)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    _atomic_text(output.with_suffix(output.suffix + ".sha256"), f"{digest}  {output.name}\n")
    return digest


def read_manifest(
    path: Path,
    *,
    require_sidecar: bool = False,
) -> tuple[dict[str, object], list[Entry], dict[str, dict[str, object]]]:
    sidecar = path.with_suffix(path.suffix + ".sha256")
    if require_sidecar and not sidecar.is_file():
        raise GuardError(f"manifest SHA-256 sidecar is required: {sidecar}")
    if sidecar.is_file():
        fields = sidecar.read_text(encoding="utf-8").split()
        if len(fields) < 2 or fields[1] != path.name:
            raise GuardError(f"invalid manifest SHA-256 sidecar: {sidecar}")
        actual = sha256_file(path)
        if fields[0] != actual:
            raise GuardError(f"manifest SHA-256 mismatch: {path}")

    header: dict[str, object] | None = None
    entries: list[Entry] = []
    extras: dict[str, dict[str, object]] = {}
    try:
        handle = path.open("r", encoding="utf-8")
    except OSError as exc:
        raise GuardError(f"cannot read manifest {path}: {exc}") from exc
    with handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                record = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise GuardError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise GuardError(f"manifest record is not an object at {path}:{line_number}")
            if line_number == 1:
                if record.get("record_type") != "manifest":
                    raise GuardError(f"invalid manifest header: {path}")
                if record.get("schema_version") != SCHEMA_VERSION:
                    raise GuardError(f"unsupported manifest schema: {record.get('schema_version')}")
                header = record
                continue
            if record.get("record_type") != "entry":
                raise GuardError(f"invalid manifest entry at {path}:{line_number}")
            entry = Entry.from_record(record)
            if entry.relative_path in extras:
                raise GuardError(f"duplicate manifest path at {path}:{line_number}: {entry.relative_path}")
            entries.append(entry)
            known = {field.name for field in dataclasses.fields(Entry)} | {"record_type"}
            extras[entry.relative_path] = {key: value for key, value in record.items() if key not in known}
    if header is None:
        raise GuardError(f"empty manifest: {path}")
    if header.get("entry_count") != len(entries):
        raise GuardError(f"manifest entry count mismatch: {path}")
    paths = [entry.relative_path for entry in entries]
    if paths != sorted(paths):
        raise GuardError(f"manifest entries are not sorted: {path}")
    return header, entries, extras


@dataclasses.dataclass(frozen=True, slots=True)
class PlannedEntry:
    source: Entry
    action: str
    reason: str


@dataclasses.dataclass(frozen=True, slots=True)
class RecoveryPlan:
    source_root: Path
    target_root: Path
    entries: tuple[PlannedEntry, ...]
    existing_policy: Literal["preserve", "require-match"]
    verify_existing_hashes: bool
    require_complete_source: bool

    @property
    def missing(self) -> tuple[PlannedEntry, ...]:
        return tuple(item for item in self.entries if item.action == "copy")

    @property
    def conflicts(self) -> tuple[PlannedEntry, ...]:
        return tuple(item for item in self.entries if item.action == "conflict")

    @property
    def copy_bytes(self) -> int:
        return sum(item.source.size_bytes for item in self.missing if item.source.entry_type == "file")


def _lexists(path: Path) -> bool:
    return os.path.lexists(path)


def _target_state(path: Path) -> tuple[str, os.stat_result] | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    return _kind(info.st_mode), info


def plan_missing(
    source_root: Path,
    target_root: Path,
    entries: Sequence[Entry] | None = None,
    *,
    existing_policy: Literal["preserve", "require-match"] = "preserve",
    verify_existing_hashes: bool = False,
    allow_missing_target: bool = False,
    require_complete_source: bool = True,
) -> RecoveryPlan:
    """Plan a non-overwriting copy. Existing paths are never replacement candidates."""

    source_root = source_root.absolute()
    target_root = target_root.absolute()
    if existing_policy not in {"preserve", "require-match"}:
        raise GuardError(f"unknown existing-path policy: {existing_policy}")
    if source_root == target_root:
        raise GuardError("source and target roots are identical")
    if not source_root.is_dir():
        raise GuardError(f"source root is not a directory: {source_root}")
    resolved_source = source_root.resolve(strict=True)
    resolved_target = target_root.resolve(strict=False)
    if resolved_target.is_relative_to(resolved_source) or resolved_source.is_relative_to(resolved_target):
        raise GuardError("source and target roots must not contain one another")
    if not target_root.is_dir() and not (allow_missing_target and not _lexists(target_root)):
        raise GuardError(f"target root is not a directory: {target_root}")

    planned: list[PlannedEntry] = []
    for entry in entries if entries is not None else scan_tree(source_root):
        target = _path_for(target_root, entry.relative_path)
        state = _target_state(target)
        if state is None:
            action = "mkdir" if entry.entry_type == "directory" else "copy"
            planned.append(PlannedEntry(entry, action, "target path is absent"))
            continue
        target_kind, target_info = state
        if target_kind != entry.entry_type:
            planned.append(
                PlannedEntry(entry, "conflict", f"target type is {target_kind}, source type is {entry.entry_type}")
            )
            continue
        if entry.entry_type == "symlink" and os.readlink(target) != entry.symlink_target:
            planned.append(PlannedEntry(entry, "conflict", "symlink targets differ"))
            continue
        if entry.entry_type == "file" and target_info.st_size != entry.size_bytes:
            action = "conflict" if existing_policy == "require-match" else "present"
            planned.append(PlannedEntry(entry, action, "existing file differs in size; it will not be overwritten"))
            continue
        if entry.entry_type == "file" and verify_existing_hashes:
            source_path = _path_for(source_root, entry.relative_path)
            source_digest = entry.content_sha256 or sha256_file(source_path)
            target_digest = sha256_file(target)
            hashed_entry = entry.with_hash(source_digest)
            if source_digest != target_digest:
                action = "conflict" if existing_policy == "require-match" else "present"
                planned.append(
                    PlannedEntry(
                        hashed_entry,
                        action,
                        "existing file differs in SHA-256; it will not be overwritten",
                    )
                )
                continue
            planned.append(PlannedEntry(hashed_entry, "present", "target content matches SHA-256"))
            continue
        planned.append(PlannedEntry(entry, "present", "target path already exists"))

    return RecoveryPlan(
        source_root,
        target_root,
        tuple(planned),
        existing_policy,
        verify_existing_hashes,
        require_complete_source,
    )


class ExclusiveLock:
    def __init__(self, path: Path):
        self.path = path
        self._held = False

    def __enter__(self) -> "ExclusiveLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            sort_keys=True,
        )
        try:
            descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError as exc:
            raise GuardError(f"another storage-guard run may be active; lock exists: {self.path}") from exc
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(payload + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self._held = True
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if self._held:
            self.path.unlink(missing_ok=True)
            self._held = False


def _assert_no_symlink_ancestors(root: Path, relative_parent: PurePosixPath) -> None:
    current = root
    for component in relative_parent.parts:
        current = current / component
        try:
            info = current.lstat()
        except FileNotFoundError:
            return
        if stat.S_ISLNK(info.st_mode):
            raise GuardError(f"target ancestor is a symlink: {current}")
        if not stat.S_ISDIR(info.st_mode):
            raise GuardError(f"target ancestor is not a directory: {current}")


def _ensure_target_directory(root: Path, directory: Path, created: set[Path]) -> None:
    """Create directories at or below *root*, recording only paths we created."""

    if directory != root and not directory.is_relative_to(root):
        raise GuardError(f"target directory escapes root: {directory}")
    if not root.parent.is_dir():
        raise GuardError(f"target root parent is not a directory: {root.parent}")

    relative = directory.relative_to(root)
    current = root
    paths = [root]
    for component in relative.parts:
        current = current / component
        paths.append(current)
    for current in paths:
        try:
            os.mkdir(current)
        except FileExistsError:
            info = current.lstat()
            if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
                raise GuardError(f"target directory path is not a real directory: {current}")
        else:
            created.add(current)


def _same_source(before: Entry, after: Entry) -> bool:
    return (
        before.entry_type == after.entry_type
        and before.size_bytes == after.size_bytes
        and before.mtime_ns == after.mtime_ns
        and before.inode == after.inode
        and before.symlink_target == after.symlink_target
    )


def _copy_and_verify(source_root: Path, staging_root: Path, entry: Entry) -> Entry:
    source = _path_for(source_root, entry.relative_path)
    staged = _path_for(staging_root, entry.relative_path)
    staged.parent.mkdir(parents=True, exist_ok=True)

    before = Entry.from_path(source_root, source)
    if not _same_source(entry, before):
        raise GuardError(f"source changed after planning: {source}")

    if entry.entry_type == "symlink":
        os.symlink(entry.symlink_target, staged)
        after = Entry.from_path(source_root, source)
        if not _same_source(before, after):
            raise GuardError(f"source symlink changed while staging: {source}")
        return entry
    if entry.entry_type != "file":
        raise GuardError(f"cannot stage entry type {entry.entry_type}: {source}")

    digest = hashlib.sha256()
    with _open_read_noatime(source) as source_handle, staged.open("xb", buffering=0) as staged_handle:
        while chunk := source_handle.read(COPY_BUFFER_BYTES):
            digest.update(chunk)
            staged_handle.write(chunk)
        staged_handle.flush()
        os.fsync(staged_handle.fileno())
    os.chmod(staged, entry.mode, follow_symlinks=False)

    after = Entry.from_path(source_root, source)
    if not _same_source(before, after):
        staged.unlink(missing_ok=True)
        raise GuardError(f"source changed while staging: {source}")

    source_digest = digest.hexdigest()
    if entry.content_sha256 is not None and source_digest != entry.content_sha256:
        staged.unlink(missing_ok=True)
        raise GuardError(f"source checksum changed after planning: {source}")
    staged_digest = sha256_file(staged)
    if source_digest != staged_digest:
        staged.unlink(missing_ok=True)
        raise GuardError(f"checksum mismatch after staging: {source}")
    return entry.with_hash(source_digest)


def _restore_metadata(path: Path, entry: Entry, policy: str) -> None:
    if entry.entry_type != "file":
        return
    os.chmod(path, entry.mode, follow_symlinks=False)
    if policy == "source-mtime":
        os.utime(path, ns=(time.time_ns(), entry.mtime_ns), follow_symlinks=False)
    elif policy == "source-times":
        os.utime(path, ns=(entry.atime_ns, entry.mtime_ns), follow_symlinks=False)
    elif policy != "safe-scratch":
        raise GuardError(f"unknown metadata policy: {policy}")


def _assert_snapshot_unchanged(root: Path, expected: Sequence[Entry], *, label: str) -> None:
    current = scan_tree(root)
    if len(current) != len(expected):
        raise GuardError(f"{label} entry count changed during the run")
    for before, after in zip(expected, current):
        if before.relative_path != after.relative_path or not _same_source(before, after):
            raise GuardError(f"{label} changed during the run: {before.relative_path}")


def _assert_planned_source_unchanged(
    root: Path,
    expected: Sequence[Entry],
    *,
    require_complete: bool,
) -> None:
    if require_complete:
        _assert_snapshot_unchanged(root, expected, label="source tree")
        return
    for before in expected:
        path = _path_for(root, before.relative_path)
        try:
            after = Entry.from_path(root, path)
        except FileNotFoundError as exc:
            raise GuardError(f"planned source path disappeared: {path}") from exc
        if not _same_source(before, after):
            raise GuardError(f"planned source path changed during the run: {path}")


def _restore_directory_metadata(path: Path, entry: Entry, policy: str) -> None:
    os.chmod(path, entry.mode, follow_symlinks=False)
    if policy == "source-mtime":
        os.utime(path, ns=(time.time_ns(), entry.mtime_ns), follow_symlinks=False)
    elif policy == "source-times":
        os.utime(path, ns=(entry.atime_ns, entry.mtime_ns), follow_symlinks=False)


@dataclasses.dataclass(frozen=True, slots=True)
class ExecutionResult:
    run_id: str
    copied_files: int
    copied_bytes: int
    manifest_path: Path
    manifest_sha256: str


def execute_missing_plan(
    plan: RecoveryPlan,
    *,
    catalog_root: Path,
    root_id: str,
    workers: int = 2,
    metadata_policy: str = "safe-scratch",
    metadata_entries: Mapping[str, Entry] | None = None,
    progress: Callable[[int, int, int, str], None] | None = None,
) -> ExecutionResult:
    """Stage, checksum, and atomically promote every absent file in *plan*.

    Existing paths are never opened for writing. All large copies finish below
    a hidden staging directory on the target filesystem before the first target
    filename is made visible.
    """

    if metadata_policy not in {"safe-scratch", "source-mtime", "source-times"}:
        raise GuardError(f"unknown metadata policy: {metadata_policy}")
    if plan.conflicts:
        details = "; ".join(f"{item.source.relative_path}: {item.reason}" for item in plan.conflicts[:5])
        raise GuardError(f"plan has {len(plan.conflicts)} conflicts: {details}")
    if workers < 1:
        raise GuardError("workers must be positive")
    if not plan.target_root.parent.is_dir():
        raise GuardError(f"target root parent is not a directory: {plan.target_root.parent}")
    metadata_by_path = metadata_entries or {}
    unknown_metadata_paths = set(metadata_by_path).difference(
        item.source.relative_path for item in plan.entries
    )
    if unknown_metadata_paths:
        raise GuardError(f"metadata contains paths outside the plan: {sorted(unknown_metadata_paths)[0]}")

    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"-{uuid.uuid4().hex[:8]}"
    catalog_root = catalog_root.absolute()
    run_root = catalog_root / root_id / run_id
    run_root.mkdir(parents=True, exist_ok=False)
    staging_root = plan.target_root.parent / f".{plan.target_root.name}.storage-guard-staging" / run_id

    staged_entries: dict[str, Entry] = {}
    promoted: list[tuple[Path, Path, int, int]] = []
    created_directory_candidates: set[Path] = set()
    completed = 0
    completed_bytes = 0
    completed_manifest = run_root / "source-completed.jsonl"
    manifest_digest = ""
    copy_items: list[PlannedEntry] = []
    lock_path = plan.target_root.parent / f".{plan.target_root.name}.storage-guard.lock"
    try:
        with ExclusiveLock(lock_path):
            frozen_entries = [item.source for item in plan.entries]
            _assert_planned_source_unchanged(
                plan.source_root,
                frozen_entries,
                require_complete=plan.require_complete_source,
            )

            active_plan = plan_missing(
                plan.source_root,
                plan.target_root,
                frozen_entries,
                existing_policy=plan.existing_policy,
                verify_existing_hashes=plan.verify_existing_hashes,
                allow_missing_target=True,
                require_complete_source=plan.require_complete_source,
            )
            original_actions = [(item.source.relative_path, item.action) for item in plan.entries]
            active_actions = [(item.source.relative_path, item.action) for item in active_plan.entries]
            if active_actions != original_actions:
                raise GuardError("target changed after planning; create a fresh plan")
            if active_plan.conflicts:
                raise GuardError(f"revalidated plan has {len(active_plan.conflicts)} conflicts")

            copy_items = [
                item for item in active_plan.missing if item.source.entry_type in {"file", "symlink"}
            ]
            directory_items = [item for item in active_plan.entries if item.action == "mkdir"]
            target_before = scan_tree(plan.target_root) if plan.target_root.is_dir() else []
            write_manifest(
                run_root / "target-before.jsonl",
                root=plan.target_root,
                root_id=f"{root_id}-target-before",
                snapshot_id=run_id,
                entries=target_before,
                metadata={"source_root": str(plan.source_root), "status": "pre-commit"},
            )

            action_by_path = {
                item.source.relative_path: {"planned_action": item.action, "reason": item.reason}
                for item in active_plan.entries
            }
            write_manifest(
                run_root / "source-plan.jsonl",
                root=plan.source_root,
                root_id=root_id,
                snapshot_id=run_id,
                entries=[item.source for item in active_plan.entries],
                entry_extra=action_by_path,
                metadata={
                    "target_root": str(plan.target_root),
                    "execute": True,
                    "metadata_policy": metadata_policy,
                    "copy_file_count": len(copy_items),
                    "copy_bytes": active_plan.copy_bytes,
                },
            )

            staging_root.mkdir(parents=True, exist_ok=False)
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="storage-guard") as pool:
                futures: dict[Future[Entry], PlannedEntry] = {
                    pool.submit(_copy_and_verify, plan.source_root, staging_root, item.source): item
                    for item in copy_items
                }
                for future in as_completed(futures):
                    item = futures[future]
                    staged = future.result()
                    staged_entries[staged.relative_path] = staged
                    completed += 1
                    if staged.entry_type == "file":
                        completed_bytes += staged.size_bytes
                    if progress:
                        progress(completed, len(copy_items), completed_bytes, staged.relative_path)

            _assert_planned_source_unchanged(
                plan.source_root,
                frozen_entries,
                require_complete=plan.require_complete_source,
            )
            if target_before:
                _assert_snapshot_unchanged(plan.target_root, target_before, label="target tree")
            elif plan.target_root.is_dir() and scan_tree(plan.target_root):
                raise GuardError("target appeared after staging or otherwise changed during the run")

            # Recheck each absent path immediately before promotion. The link(2)
            # below is the final no-clobber guard against a post-check race.
            for item in copy_items:
                target = _path_for(plan.target_root, item.source.relative_path)
                _assert_no_symlink_ancestors(plan.target_root, _safe_relative_path(item.source.relative_path).parent)
                if _lexists(target):
                    raise GuardError(f"target appeared after staging; refusing to overwrite: {target}")

            for item in sorted(
                directory_items,
                key=lambda value: len(PurePosixPath(value.source.relative_path).parts),
            ):
                target = _path_for(plan.target_root, item.source.relative_path)
                _ensure_target_directory(plan.target_root, target, created_directory_candidates)

            for item in sorted(copy_items, key=lambda value: value.source.relative_path):
                entry = staged_entries[item.source.relative_path]
                staged = _path_for(staging_root, entry.relative_path)
                target = _path_for(plan.target_root, entry.relative_path)
                _ensure_target_directory(plan.target_root, target.parent, created_directory_candidates)
                try:
                    os.link(staged, target, follow_symlinks=False)
                except FileExistsError as exc:
                    raise GuardError(
                        f"target appeared during atomic promotion; refusing to overwrite: {target}"
                    ) from exc
                target_info = target.lstat()
                promoted.append((target, staged, target_info.st_dev, target_info.st_ino))
                staged.unlink()
                _restore_metadata(
                    target,
                    metadata_by_path.get(entry.relative_path, entry),
                    metadata_policy,
                )

            for item in sorted(
                directory_items,
                key=lambda value: len(PurePosixPath(value.source.relative_path).parts),
                reverse=True,
            ):
                _restore_directory_metadata(
                    _path_for(plan.target_root, item.source.relative_path),
                    metadata_by_path.get(item.source.relative_path, item.source),
                    metadata_policy,
                )

            completed_entries = [
                staged_entries.get(item.source.relative_path, item.source)
                for item in active_plan.entries
            ]
            completed_extra = {
                item.source.relative_path: {
                    "planned_action": item.action,
                    "reason": item.reason,
                    "result": "copied" if item.action == "copy" else item.action,
                }
                for item in active_plan.entries
            }
            shutil.rmtree(staging_root, ignore_errors=False)
            with contextlib.suppress(OSError):
                staging_root.parent.rmdir()
            manifest_digest = write_manifest(
                completed_manifest,
                root=plan.source_root,
                root_id=root_id,
                snapshot_id=run_id,
                entries=completed_entries,
                entry_extra=completed_extra,
                metadata={
                    "target_root": str(plan.target_root),
                    "execute": True,
                    "metadata_policy": metadata_policy,
                    "copied_file_count": len(copy_items),
                    "copied_bytes": active_plan.copy_bytes,
                    "status": "complete",
                },
            )
    except BaseException as error:
        rollback_errors: list[str] = []
        for target, staged, expected_device, expected_inode in reversed(promoted):
            try:
                staged.parent.mkdir(parents=True, exist_ok=True)
                target_info = target.lstat()
                if (
                    target_info.st_dev == expected_device
                    and target_info.st_ino == expected_inode
                    and not _lexists(staged)
                ):
                    os.replace(target, staged)
                else:
                    rollback_errors.append(f"{target}: target identity changed; left in place")
            except FileNotFoundError:
                pass
            except OSError as rollback_error:
                rollback_errors.append(f"{target}: {rollback_error}")
        for directory in sorted(created_directory_candidates, key=lambda value: len(value.parts), reverse=True):
            with contextlib.suppress(OSError):
                directory.rmdir()
        if rollback_errors:
            _atomic_text(run_root / "ROLLBACK_FAILED.txt", "\n".join(rollback_errors) + "\n")
        else:
            with contextlib.suppress(OSError):
                shutil.rmtree(staging_root)
            with contextlib.suppress(OSError):
                staging_root.parent.rmdir()
        _atomic_text(run_root / "FAILED.txt", f"{type(error).__name__}: {error}\n")
        raise
    else:
        return ExecutionResult(
            run_id=run_id,
            copied_files=len(copy_items),
            copied_bytes=sum(
                item.source.size_bytes for item in copy_items if item.source.entry_type == "file"
            ),
            manifest_path=completed_manifest,
            manifest_sha256=manifest_digest,
        )


@dataclasses.dataclass(frozen=True, slots=True)
class AuditProblem:
    relative_path: str
    problem: str


@dataclasses.dataclass(frozen=True, slots=True)
class AuditResult:
    checked: int
    missing: tuple[AuditProblem, ...]
    mismatched: tuple[AuditProblem, ...]
    extra: tuple[AuditProblem, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.missing and not self.mismatched


def audit_manifest(
    manifest_path: Path,
    root: Path,
    *,
    actions: set[str] | None = None,
    verify_hashes: bool = False,
) -> AuditResult:
    """Compare selected manifest entries with a current tree."""

    _, entries, extras = read_manifest(manifest_path, require_sidecar=True)
    missing: list[AuditProblem] = []
    mismatched: list[AuditProblem] = []
    selected_paths: set[str] = set()
    checked = 0
    for entry in entries:
        action = extras.get(entry.relative_path, {}).get("result") or extras.get(entry.relative_path, {}).get(
            "planned_action"
        )
        if actions is not None and action not in actions:
            continue
        checked += 1
        selected_paths.add(entry.relative_path)
        path = _path_for(root.absolute(), entry.relative_path)
        state = _target_state(path)
        if state is None:
            missing.append(AuditProblem(entry.relative_path, "path is absent"))
            continue
        kind, info = state
        if kind != entry.entry_type:
            mismatched.append(AuditProblem(entry.relative_path, f"type is {kind}, expected {entry.entry_type}"))
            continue
        if kind == "file" and info.st_size != entry.size_bytes:
            mismatched.append(
                AuditProblem(
                    entry.relative_path,
                    f"size is {info.st_size}, expected {entry.size_bytes}",
                )
            )
            continue
        if kind == "symlink" and os.readlink(path) != entry.symlink_target:
            mismatched.append(AuditProblem(entry.relative_path, "symlink target differs"))
            continue
        if verify_hashes and kind == "file" and entry.content_sha256:
            digest = sha256_file(path)
            if digest != entry.content_sha256:
                mismatched.append(AuditProblem(entry.relative_path, "SHA-256 differs"))
    extra: tuple[AuditProblem, ...] = ()
    if actions is None and root.is_dir():
        current_paths = {entry.relative_path for entry in scan_tree(root)}
        extra = tuple(
            AuditProblem(relative_path, "path is not present in the manifest")
            for relative_path in sorted(current_paths.difference(selected_paths))
        )
    return AuditResult(checked, tuple(missing), tuple(mismatched), extra)
