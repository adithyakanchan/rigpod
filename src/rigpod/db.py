"""SQLite state store: pods, unified GPU reservations, templates, volumes, secrets, registries, and serverless."""

from __future__ import annotations

import json
import logging
import shutil
import sqlite3
import threading
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from rigpod.errors import ConflictError, InsufficientResourcesError, NotFoundError
from rigpod.models import (
    AttemptStatus,
    EndpointStatus,
    JobStatus,
    PodStatus,
    ProcessStatus,
    WorkerStatus,
)

logger = logging.getLogger(__name__)

CURRENT_SCHEMA_VERSION = 4
# Stored as SQLite's `application_id` once data deleted by older versions has been erased ("RIGP")
_SCRUBBED_MARKER = 0x52494750


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


BASE_SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;
PRAGMA secure_delete = ON;
PRAGMA busy_timeout = 5000;

CREATE TABLE IF NOT EXISTS pods (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    image TEXT NOT NULL,
    status TEXT NOT NULL,
    gpu_count INTEGER NOT NULL,
    gpu_shared INTEGER NOT NULL DEFAULT 0,
    assigned_gpu_ids_json TEXT NOT NULL DEFAULT '[]',
    gpu_healthy INTEGER,
    gpu_health_detail TEXT,
    queued_at TEXT,
    container_id TEXT,
    container_name TEXT,
    container_started_at TEXT,
    workdir TEXT NOT NULL DEFAULT '/workspace',
    workspace_path TEXT NOT NULL,
    shm_size_mb INTEGER NOT NULL,
    memory_limit_mb INTEGER,
    cpu_count REAL,
    keep_alive INTEGER NOT NULL DEFAULT 0,
    command_json TEXT,
    env_json TEXT NOT NULL DEFAULT '{}',
    ports_spec_json TEXT NOT NULL DEFAULT '[]',
    ports_bound_json TEXT NOT NULL DEFAULT '[]',
    enable_ssh INTEGER NOT NULL DEFAULT 0,
    ssh_public_key TEXT,
    enable_jupyter INTEGER NOT NULL DEFAULT 0,
    jupyter_token TEXT,
    access_info_json TEXT,
    auto_stop_minutes INTEGER,
    auto_stop_at TEXT,
    auto_stopped INTEGER NOT NULL DEFAULT 0,
    volumes_json TEXT NOT NULL DEFAULT '[]',
    secret_names_json TEXT NOT NULL DEFAULT '[]',
    registry_id TEXT,
    template_id TEXT,
    pull_progress_json TEXT,
    warnings_json TEXT NOT NULL DEFAULT '[]',
    error TEXT,
    exit_code INTEGER,
    request_key TEXT UNIQUE,
    request_fingerprint TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    started_at TEXT,
    stopped_at TEXT
);

CREATE TABLE IF NOT EXISTS gpu_reservations (
    gpu_uuid TEXT NOT NULL,
    owner_type TEXT NOT NULL CHECK (owner_type IN ('pod', 'worker')),
    owner_id TEXT NOT NULL,
    shared INTEGER NOT NULL DEFAULT 0,
    reserved_at TEXT NOT NULL,
    PRIMARY KEY (gpu_uuid, owner_type, owner_id)
);

CREATE TABLE IF NOT EXISTS processes (
    id TEXT PRIMARY KEY,
    pod_id TEXT NOT NULL,
    name TEXT,
    command_json TEXT NOT NULL,
    workdir TEXT NOT NULL,
    status TEXT NOT NULL,
    pid INTEGER,
    proc_starttime TEXT,
    container_started_at TEXT,
    exit_code INTEGER,
    job_dir TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (pod_id) REFERENCES pods(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS templates (
    id TEXT PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    description TEXT,
    image TEXT NOT NULL,
    gpu_count INTEGER NOT NULL DEFAULT 1,
    gpu_shared INTEGER NOT NULL DEFAULT 0,
    command_json TEXT,
    keep_alive INTEGER NOT NULL DEFAULT 1,
    env_json TEXT NOT NULL DEFAULT '{}',
    ports_spec_json TEXT NOT NULL DEFAULT '[]',
    shm_size_mb INTEGER,
    memory_limit_mb INTEGER,
    cpu_count REAL,
    workdir TEXT NOT NULL DEFAULT '/workspace',
    auto_stop_minutes INTEGER,
    enable_ssh INTEGER NOT NULL DEFAULT 0,
    enable_jupyter INTEGER NOT NULL DEFAULT 0,
    secret_names_json TEXT NOT NULL DEFAULT '[]',
    registry_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS volumes (
    id TEXT PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    description TEXT,
    host_path TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS secrets (
    name TEXT PRIMARY KEY,
    encrypted_value TEXT NOT NULL,
    description TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS registries (
    id TEXT PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    server TEXT NOT NULL,
    username TEXT NOT NULL,
    encrypted_password TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS endpoints (
    id TEXT PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    description TEXT,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    config_version INTEGER NOT NULL DEFAULT 1,
    image TEXT NOT NULL,
    worker_mode TEXT NOT NULL DEFAULT 'sdk',
    gpu_count INTEGER NOT NULL DEFAULT 1,
    gpu_shared INTEGER NOT NULL DEFAULT 0,
    command_json TEXT,
    workdir TEXT,
    env_json TEXT NOT NULL DEFAULT '{}',
    secret_names_json TEXT NOT NULL DEFAULT '[]',
    volumes_json TEXT NOT NULL DEFAULT '[]',
    registry_id TEXT,
    shm_size_mb INTEGER NOT NULL,
    memory_limit_mb INTEGER,
    cpu_count REAL,
    no_new_privileges INTEGER NOT NULL DEFAULT 1,
    http_port INTEGER NOT NULL DEFAULT 8000,
    http_health_path TEXT NOT NULL DEFAULT '/health',
    http_invoke_path TEXT NOT NULL DEFAULT '/invoke',
    http_envelope TEXT NOT NULL DEFAULT 'raw',
    min_workers INTEGER NOT NULL DEFAULT 0,
    max_workers INTEGER NOT NULL DEFAULT 1,
    idle_timeout_seconds INTEGER NOT NULL DEFAULT 120,
    startup_timeout_seconds INTEGER NOT NULL DEFAULT 600,
    execution_timeout_seconds INTEGER NOT NULL DEFAULT 600,
    queue_ttl_seconds INTEGER NOT NULL DEFAULT 3600,
    result_ttl_seconds INTEGER NOT NULL DEFAULT 3600,
    max_retries INTEGER NOT NULL DEFAULT 0,
    ping_interval_ms INTEGER NOT NULL DEFAULT 10000,
    consecutive_failures INTEGER NOT NULL DEFAULT 0,
    backoff_until TEXT,
    last_error TEXT,
    warnings_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS serverless_workers (
    id TEXT PRIMARY KEY,
    endpoint_id TEXT NOT NULL,
    status TEXT NOT NULL,
    config_version INTEGER NOT NULL DEFAULT 1,
    container_id TEXT,
    container_ip TEXT,
    assigned_gpu_ids_json TEXT NOT NULL DEFAULT '[]',
    gpu_shared INTEGER NOT NULL DEFAULT 0,
    token_hash TEXT NOT NULL,
    jobs_completed INTEGER NOT NULL DEFAULT 0,
    jobs_failed INTEGER NOT NULL DEFAULT 0,
    idle_since TEXT,
    ready_at TEXT,
    started_at TEXT,
    stopped_at TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (endpoint_id) REFERENCES endpoints(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS serverless_jobs (
    id TEXT PRIMARY KEY,
    endpoint_id TEXT NOT NULL,
    status TEXT NOT NULL,
    worker_id TEXT,
    current_attempt_id TEXT,
    input_json TEXT NOT NULL DEFAULT '{}',
    output_json TEXT,
    progress_json TEXT,
    error TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    max_retries INTEGER NOT NULL DEFAULT 0,
    execution_timeout_seconds INTEGER NOT NULL DEFAULT 600,
    stream_bytes INTEGER NOT NULL DEFAULT 0,
    stream_truncated INTEGER NOT NULL DEFAULT 0,
    request_key TEXT,
    request_fingerprint TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    expires_at TEXT,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (endpoint_id) REFERENCES endpoints(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS job_attempts (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    endpoint_id TEXT NOT NULL,
    worker_id TEXT NOT NULL,
    status TEXT NOT NULL,
    claimed_at TEXT NOT NULL,
    ack_at TEXT,
    stop_requested_at TEXT,
    last_stop_sent_at TEXT,
    finished_at TEXT,
    FOREIGN KEY (job_id) REFERENCES serverless_jobs(id) ON DELETE CASCADE,
    FOREIGN KEY (worker_id) REFERENCES serverless_workers(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS job_stream_chunks (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    attempt_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    byte_size INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES serverless_jobs(id) ON DELETE CASCADE
);
"""

POST_MIGRATION_INDEXES_SQL = """
CREATE INDEX IF NOT EXISTS idx_processes_pod_id ON processes(pod_id);
CREATE INDEX IF NOT EXISTS idx_pods_status ON pods(status);
CREATE INDEX IF NOT EXISTS idx_pods_queued_at ON pods(queued_at);
CREATE INDEX IF NOT EXISTS idx_gpu_res_owner ON gpu_reservations(owner_type, owner_id);
CREATE INDEX IF NOT EXISTS idx_workers_endpoint_status ON serverless_workers(endpoint_id, status);
CREATE INDEX IF NOT EXISTS idx_jobs_endpoint_status_created ON serverless_jobs(endpoint_id, status, created_at);
CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_endpoint_reqkey ON serverless_jobs(endpoint_id, request_key) WHERE request_key IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_attempts_worker_status ON job_attempts(worker_id, status);
CREATE INDEX IF NOT EXISTS idx_attempts_job ON job_attempts(job_id);
CREATE INDEX IF NOT EXISTS idx_stream_job_seq ON job_stream_chunks(job_id, seq);
"""

_POD_MIGRATION_COLUMNS: list[tuple[str, str]] = [
    ("gpu_shared", "INTEGER NOT NULL DEFAULT 0"),
    ("queued_at", "TEXT"),
    ("enable_ssh", "INTEGER NOT NULL DEFAULT 0"),
    ("ssh_public_key", "TEXT"),
    ("enable_jupyter", "INTEGER NOT NULL DEFAULT 0"),
    ("jupyter_token", "TEXT"),
    ("access_info_json", "TEXT"),
    ("auto_stop_minutes", "INTEGER"),
    ("auto_stop_at", "TEXT"),
    ("auto_stopped", "INTEGER NOT NULL DEFAULT 0"),
    ("volumes_json", "TEXT NOT NULL DEFAULT '[]'"),
    ("secret_names_json", "TEXT NOT NULL DEFAULT '[]'"),
    ("registry_id", "TEXT"),
    ("template_id", "TEXT"),
]


class StateDB:
    """Thread-safe SQLite store with unified GPU scheduling for pods and serverless workers."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        db_path.touch(mode=0o600)
        db_path.chmod(0o600)  # SQLite gives new -wal and -shm files the same mode
        for suffix in ("-wal", "-shm"):  # left by an older version with a wider mode
            sidecar = db_path.with_name(db_path.name + suffix)
            if sidecar.exists():
                sidecar.chmod(0o600)
        self._conn = sqlite3.connect(
            str(db_path),
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            old_version = int(cur.execute("PRAGMA user_version").fetchone()[0])
            existing_tables = {
                r[0]
                for r in cur.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if existing_tables and old_version < CURRENT_SCHEMA_VERSION:
                self._backup_before_migration(old_version)

            self._conn.executescript(BASE_SCHEMA_SQL)
            self._migrate_if_needed()
            self._conn.executescript(POST_MIGRATION_INDEXES_SQL)
            cur.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION}")

    def _backup_before_migration(self, old_version: int) -> None:
        if not self.db_path.exists():
            return
        bak = self.db_path.with_name(f"{self.db_path.name}.bak-v{old_version}")
        if not bak.exists():
            try:
                shutil.copy2(self.db_path, bak)
            except OSError:
                pass

    def _migrate_if_needed(self) -> None:
        cur = self._conn.cursor()
        # 1. Ensure Step 2 columns exist on pods
        pod_cols = {r["name"] for r in cur.execute("PRAGMA table_info(pods)").fetchall()}
        for col_name, col_def in _POD_MIGRATION_COLUMNS:
            if col_name not in pod_cols:
                cur.execute(f"ALTER TABLE pods ADD COLUMN {col_name} {col_def}")

        # 2. Migrate Step 1 or Step 2 gpu_reservations -> Step 4 unified (gpu_uuid, owner_type, owner_id, shared, reserved_at)
        res_cols = {
            r["name"] for r in cur.execute("PRAGMA table_info(gpu_reservations)").fetchall()
        }
        if "owner_type" not in res_cols:
            has_shared = "shared" in res_cols
            cur.execute("BEGIN IMMEDIATE")
            try:
                cur.execute("DROP INDEX IF EXISTS idx_gpu_res_pod_id")
                cur.execute("ALTER TABLE gpu_reservations RENAME TO gpu_reservations_legacy")
                cur.execute(
                    """
                    CREATE TABLE gpu_reservations (
                        gpu_uuid TEXT NOT NULL,
                        owner_type TEXT NOT NULL CHECK (owner_type IN ('pod', 'worker')),
                        owner_id TEXT NOT NULL,
                        shared INTEGER NOT NULL DEFAULT 0,
                        reserved_at TEXT NOT NULL,
                        PRIMARY KEY (gpu_uuid, owner_type, owner_id)
                    )
                    """
                )
                if has_shared:
                    cur.execute(
                        """
                        INSERT INTO gpu_reservations (gpu_uuid, owner_type, owner_id, shared, reserved_at)
                        SELECT gpu_uuid, 'pod', pod_id, shared, reserved_at FROM gpu_reservations_legacy
                        """
                    )
                else:
                    cur.execute(
                        """
                        INSERT INTO gpu_reservations (gpu_uuid, owner_type, owner_id, shared, reserved_at)
                        SELECT gpu_uuid, 'pod', pod_id, 0, reserved_at FROM gpu_reservations_legacy
                        """
                    )
                cur.execute("DROP TABLE gpu_reservations_legacy")
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def rewrite_column(self, table: str, column: str, convert: Callable[[str], str]) -> int:
        """Apply `convert` to every non-empty value of a text column; returns rows changed."""
        with self.transaction() as cur:
            rows = cur.execute(
                f"SELECT id, {column} AS value FROM {table} WHERE {column} IS NOT NULL"
            ).fetchall()
            changed = [(new, r["id"]) for r in rows if (new := convert(r["value"])) != r["value"]]
            cur.executemany(f"UPDATE {table} SET {column} = ? WHERE id = ?", changed)
        return len(changed)

    def scrub_deleted_data(self, *, force: bool) -> None:
        """Remove values that older versions deleted or overwrote but left in unused file space.

        Unless forced, the file is rebuilt only once: `secure_delete` now erases values right away.
        """
        with self._lock:
            marker = self._conn.execute("PRAGMA application_id").fetchone()[0]
            if marker == _SCRUBBED_MARKER and not force:
                return
            try:
                self._conn.execute("VACUUM")
                self._conn.execute(f"PRAGMA application_id = {_SCRUBBED_MARKER}")
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.OperationalError as exc:  # e.g. disk full; tried again on next start
                logger.warning("Could not erase old data from %s: %s", self.db_path, exc)

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Cursor]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                yield cur
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise

    # ------------------------------------------------------------------
    # Unified GPU reservation helpers (pods + workers)
    # ------------------------------------------------------------------

    def get_gpu_allocations(self) -> dict[str, list[tuple[str, str, bool]]]:
        """Return mapping {gpu_uuid: [(owner_type, owner_id, is_shared), ...]}."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT gpu_uuid, owner_type, owner_id, shared FROM gpu_reservations ORDER BY reserved_at ASC"
            ).fetchall()
            out: dict[str, list[tuple[str, str, bool]]] = {}
            for row in rows:
                out.setdefault(row["gpu_uuid"], []).append(
                    (row["owner_type"], row["owner_id"], bool(row["shared"]))
                )
            return out

    def get_reserved_gpus(self) -> dict[str, str]:
        """Backwards-compatible mapping {gpu_uuid: first_owner_id}."""
        allocs = self.get_gpu_allocations()
        return {uid: entries[0][1] for uid, entries in allocs.items() if entries}

    def sweep_orphan_reservations(self) -> int:
        """Delete any gpu_reservations whose pod or worker row no longer exists."""
        with self.transaction() as cur:
            cur.execute(
                """
                DELETE FROM gpu_reservations
                WHERE (owner_type = 'pod' AND owner_id NOT IN (SELECT id FROM pods))
                   OR (owner_type = 'worker' AND owner_id NOT IN (SELECT id FROM serverless_workers))
                """
            )
            return cur.rowcount

    @staticmethod
    def _select_gpus(
        *,
        cur: sqlite3.Cursor,
        gpu_count: int,
        gpu_shared: bool,
        requested_gpu_ids: list[str] | None,
        available_gpu_uuids: list[str],
        exclude_owner: tuple[str, str] | None = None,
        preferred_gpu_ids: list[str] | None = None,
    ) -> tuple[list[str] | None, str | None]:
        """Select `gpu_count` GPUs obeying exclusive/shared rules across pods AND workers."""
        if gpu_count == 0:
            return [], None

        if exclude_owner:
            rows = cur.execute(
                """
                SELECT gpu_uuid, owner_type, owner_id, shared
                FROM gpu_reservations
                WHERE NOT (owner_type = ? AND owner_id = ?)
                """,
                exclude_owner,
            ).fetchall()
        else:
            rows = cur.execute(
                "SELECT gpu_uuid, owner_type, owner_id, shared FROM gpu_reservations"
            ).fetchall()

        by_gpu: dict[str, list[tuple[str, str, bool]]] = {}
        for r in rows:
            by_gpu.setdefault(r["gpu_uuid"], []).append(
                (r["owner_type"], r["owner_id"], bool(r["shared"]))
            )

        def _is_eligible(uid: str) -> tuple[bool, str | None]:
            if uid not in available_gpu_uuids:
                return False, f"GPU UUID {uid!r} not found on host"
            existing = by_gpu.get(uid, [])
            if not existing:
                return True, None
            if not gpu_shared:
                holders = [f"{ot}:{oid}" for ot, oid, _ in existing]
                return False, f"GPU {uid!r} is already allocated to {holders}"
            excl = [f"{ot}:{oid}" for ot, oid, sh in existing if not sh]
            if excl:
                return False, f"GPU {uid!r} is exclusively allocated to {excl[0]}"
            return True, None

        if requested_gpu_ids:
            if len(requested_gpu_ids) != gpu_count:
                raise ConflictError(
                    f"gpuIds count ({len(requested_gpu_ids)}) does not match gpuCount ({gpu_count})"
                )
            for uid in requested_gpu_ids:
                ok, reason = _is_eligible(uid)
                if not ok:
                    return None, reason
            return list(requested_gpu_ids), None

        if preferred_gpu_ids and len(preferred_gpu_ids) == gpu_count:
            if all(_is_eligible(u)[0] for u in preferred_gpu_ids):
                return list(preferred_gpu_ids), None

        eligible: list[tuple[int, str]] = []
        for uid in available_gpu_uuids:
            ok, _ = _is_eligible(uid)
            if ok:
                eligible.append((len(by_gpu.get(uid, [])), uid))
        eligible.sort(key=lambda item: item[0])

        if len(eligible) < gpu_count:
            mode = "shared-eligible" if gpu_shared else "free"
            return (
                None,
                f"Requested {gpu_count} GPU(s), but only {len(eligible)} {mode} "
                f"(total {len(available_gpu_uuids)}).",
            )
        return [uid for _, uid in eligible[:gpu_count]], None

    def release_gpus_for_owner(self, owner_type: str, owner_id: str) -> list[str]:
        with self.transaction() as cur:
            rows = cur.execute(
                "SELECT gpu_uuid FROM gpu_reservations WHERE owner_type = ? AND owner_id = ?",
                (owner_type, owner_id),
            ).fetchall()
            released = [r["gpu_uuid"] for r in rows]
            if released:
                cur.execute(
                    "DELETE FROM gpu_reservations WHERE owner_type = ? AND owner_id = ?",
                    (owner_type, owner_id),
                )
            return released

    def release_gpus_for_pod(self, pod_id: str) -> list[str]:
        return self.release_gpus_for_owner("pod", pod_id)

    def release_gpus_for_worker(self, worker_id: str) -> list[str]:
        return self.release_gpus_for_owner("worker", worker_id)

    def get_reclaimable_gpu_uuids(self) -> set[str]:
        """Return GPU UUIDs held ONLY by idle, preemptible serverless workers above min_workers."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT gpu_uuid, owner_type, owner_id FROM gpu_reservations"
            ).fetchall()
            by_gpu: dict[str, list[tuple[str, str]]] = {}
            for r in rows:
                by_gpu.setdefault(r["gpu_uuid"], []).append((r["owner_type"], r["owner_id"]))

            preemptible_workers = self._preemptible_worker_ids_unlocked(self._conn.cursor())
            reclaimable: set[str] = set()
            for uid, owners in by_gpu.items():
                if owners and all(ot == "worker" and oid in preemptible_workers for ot, oid in owners):
                    reclaimable.add(uid)
            return reclaimable

    @staticmethod
    def _preemptible_worker_ids_unlocked(cur: sqlite3.Cursor) -> set[str]:
        """Workers that are IDLE, have 0 active leases (LEASED or STOPPING), and exceed endpoint min_workers."""
        endpoints = cur.execute("SELECT id, min_workers FROM endpoints").fetchall()
        ep_min = {e["id"]: int(e["min_workers"]) for e in endpoints}
        live_rows = cur.execute(
            """
            SELECT w.id, w.endpoint_id, w.status, w.idle_since,
                   (SELECT COUNT(*) FROM job_attempts a
                    WHERE a.worker_id = w.id AND a.status IN ('LEASED', 'STOPPING')) AS active_leases
            FROM serverless_workers w
            WHERE w.status IN ('PROVISIONING', 'INITIALIZING', 'IDLE', 'RUNNING')
            ORDER BY w.idle_since ASC, w.created_at ASC
            """
        ).fetchall()
        live_counts: dict[str, int] = {}
        for r in live_rows:
            live_counts[r["endpoint_id"]] = live_counts.get(r["endpoint_id"], 0) + 1

        preemptible: set[str] = set()
        remaining_live = dict(live_counts)
        for r in live_rows:
            eid = r["endpoint_id"]
            if (
                r["status"] == WorkerStatus.IDLE.value
                and int(r["active_leases"]) == 0
                and remaining_live.get(eid, 0) > ep_min.get(eid, 0)
            ):
                preemptible.add(r["id"])
                remaining_live[eid] -= 1
        return preemptible

    def mark_idle_workers_for_preemption(
        self,
        *,
        needed_gpu_count: int,
        gpu_shared: bool,
        available_gpu_uuids: list[str],
        requested_gpu_ids: list[str] | None = None,
        exclude_endpoint_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Atomically select and mark the minimal set of idle preemptible workers as DRAINING.

        Only runs if evicting those idle workers can actually make `needed_gpu_count` GPUs eligible.
        """
        if needed_gpu_count <= 0:
            return []
        now = utc_now_iso()
        with self.transaction() as cur:
            # Check which GPUs are already eligible without preemption
            existing_rows = cur.execute(
                "SELECT gpu_uuid, owner_type, owner_id, shared FROM gpu_reservations"
            ).fetchall()
            by_gpu: dict[str, list[tuple[str, str, bool]]] = {}
            for r in existing_rows:
                by_gpu.setdefault(r["gpu_uuid"], []).append(
                    (r["owner_type"], r["owner_id"], bool(r["shared"]))
                )

            preemptible_ids = self._preemptible_worker_ids_unlocked(cur)
            if exclude_endpoint_id:
                ex_rows = cur.execute(
                    "SELECT id FROM serverless_workers WHERE endpoint_id = ?",
                    (exclude_endpoint_id,),
                ).fetchall()
                preemptible_ids -= {r["id"] for r in ex_rows}

            if not preemptible_ids:
                return []

            target_gpus = list(requested_gpu_ids) if requested_gpu_ids else list(available_gpu_uuids)
            candidate_gpu_evictions: list[tuple[int, str, list[str]]] = []
            already_free = 0
            for uid in target_gpus:
                if uid not in available_gpu_uuids:
                    continue
                holders = by_gpu.get(uid, [])
                if not holders:
                    already_free += 1
                    continue
                if gpu_shared and all(sh for _, _, sh in holders):
                    already_free += 1
                    continue
                # Can this GPU become eligible by evicting ONLY preemptible workers?
                blocking = (
                    holders if not gpu_shared else [h for h in holders if not h[2]]
                )
                if all(ot == "worker" and oid in preemptible_ids for ot, oid, _ in blocking):
                    worker_ids = [oid for _, oid, _ in blocking]
                    candidate_gpu_evictions.append((len(worker_ids), uid, worker_ids))

            if already_free >= needed_gpu_count:
                return []
            shortfall = needed_gpu_count - already_free
            if len(candidate_gpu_evictions) < shortfall:
                return []

            # Pick GPUs requiring fewest worker evictions (oldest idle workers first)
            candidate_gpu_evictions.sort(key=lambda x: x[0])
            chosen_worker_ids: list[str] = []
            for _, _, wids in candidate_gpu_evictions[:shortfall]:
                for wid in wids:
                    if wid not in chosen_worker_ids:
                        chosen_worker_ids.append(wid)

            evicted: list[dict[str, Any]] = []
            for wid in chosen_worker_ids:
                cur.execute(
                    "UPDATE serverless_workers SET status = ?, updated_at = ? WHERE id = ? AND status = ?",
                    (WorkerStatus.DRAINING.value, now, wid, WorkerStatus.IDLE.value),
                )
                if cur.rowcount == 1:
                    wrow = cur.execute(
                        "SELECT * FROM serverless_workers WHERE id = ?", (wid,)
                    ).fetchone()
                    if wrow is not None:
                        evicted.append(dict(wrow))
            return evicted

    # ------------------------------------------------------------------
    # Pods & Queue
    # ------------------------------------------------------------------

    def create_pod_with_reservation(
        self,
        *,
        pod_id: str,
        name: str,
        image: str,
        gpu_count: int,
        gpu_shared: bool = False,
        queue_if_busy: bool = False,
        requested_gpu_ids: list[str] | None,
        available_gpu_uuids: list[str],
        workdir: str,
        workspace_path: str,
        shm_size_mb: int,
        memory_limit_mb: int | None,
        cpu_count: float | None,
        keep_alive: bool,
        command: list[str] | None,
        env_json: str,
        ports_spec: list[str],
        enable_ssh: bool = False,
        ssh_public_key: str | None = None,
        enable_jupyter: bool = False,
        auto_stop_minutes: int | None = None,
        volumes_json: str = "[]",
        secret_names: list[str] | None = None,
        registry_id: str | None = None,
        template_id: str | None = None,
        warnings: list[str] | None = None,
        request_key: str | None = None,
        request_fingerprint: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        now = utc_now_iso()
        with self.transaction() as cur:
            if request_key is not None:
                existing = cur.execute(
                    "SELECT * FROM pods WHERE request_key = ?", (request_key,)
                ).fetchone()
                if existing is not None:
                    if existing["request_fingerprint"] != request_fingerprint:
                        raise ConflictError(
                            f"requestKey {request_key!r} already used with different parameters",
                            details={"existingPodId": existing["id"]},
                        )
                    return dict(existing), False

            assigned, reason = self._select_gpus(
                cur=cur,
                gpu_count=gpu_count,
                gpu_shared=gpu_shared,
                requested_gpu_ids=requested_gpu_ids,
                available_gpu_uuids=available_gpu_uuids,
            )

            queued = False
            if assigned is None:
                if requested_gpu_ids and any(u not in available_gpu_uuids for u in requested_gpu_ids):
                    raise InsufficientResourcesError(
                        reason or "Requested GPU UUID not found on host",
                        details={"availableGpuIds": available_gpu_uuids},
                    )
                if gpu_count > len(available_gpu_uuids):
                    raise InsufficientResourcesError(
                        f"Requested {gpu_count} GPU(s), but host only has {len(available_gpu_uuids)} GPU(s).",
                        details={"requested": gpu_count, "total": len(available_gpu_uuids)},
                    )
                if not queue_if_busy:
                    raise InsufficientResourcesError(
                        reason or "Insufficient free GPUs",
                        details={"requested": gpu_count, "total": len(available_gpu_uuids)},
                    )
                queued = True
                assigned = list(requested_gpu_ids) if requested_gpu_ids else []

            status = PodStatus.QUEUED.value if queued else PodStatus.PROVISIONING.value
            pull_prog = (
                json.dumps({"status": "queued", "message": "Waiting for GPU capacity"})
                if queued
                else json.dumps({"status": "pending", "message": "Queued for provisioning"})
            )

            cur.execute(
                """
                INSERT INTO pods (
                    id, name, image, status, gpu_count, gpu_shared, assigned_gpu_ids_json,
                    queued_at, workdir, workspace_path, shm_size_mb, memory_limit_mb, cpu_count,
                    keep_alive, command_json, env_json, ports_spec_json, ports_bound_json,
                    enable_ssh, ssh_public_key, enable_jupyter,
                    auto_stop_minutes, volumes_json, secret_names_json, registry_id, template_id,
                    pull_progress_json, warnings_json, request_key, request_fingerprint,
                    created_at, updated_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '[]',
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    pod_id,
                    name,
                    image,
                    status,
                    gpu_count,
                    1 if gpu_shared else 0,
                    json.dumps(assigned),
                    now if queued else None,
                    workdir,
                    workspace_path,
                    shm_size_mb,
                    memory_limit_mb,
                    cpu_count,
                    1 if keep_alive else 0,
                    json.dumps(command) if command is not None else None,
                    env_json,
                    json.dumps(ports_spec),
                    1 if enable_ssh else 0,
                    ssh_public_key,
                    1 if enable_jupyter else 0,
                    auto_stop_minutes,
                    volumes_json,
                    json.dumps(secret_names or []),
                    registry_id,
                    template_id,
                    pull_prog,
                    json.dumps(warnings or []),
                    request_key,
                    request_fingerprint,
                    now,
                    now,
                ),
            )

            if not queued:
                for uid in assigned:
                    cur.execute(
                        """
                        INSERT INTO gpu_reservations (gpu_uuid, owner_type, owner_id, shared, reserved_at)
                        VALUES (?, 'pod', ?, ?, ?)
                        """,
                        (uid, pod_id, 1 if gpu_shared else 0, now),
                    )

            row = cur.execute("SELECT * FROM pods WHERE id = ?", (pod_id,)).fetchone()
            return dict(row), True

    def reserve_gpus_for_existing_pod(
        self,
        *,
        pod_id: str,
        gpu_count: int,
        gpu_shared: bool = False,
        preferred_gpu_ids: list[str] | None,
        available_gpu_uuids: list[str],
        queue_if_busy: bool = False,
        strict_existing_gpus: bool = False,
    ) -> tuple[list[str], bool]:
        now = utc_now_iso()
        with self.transaction() as cur:
            row = cur.execute("SELECT * FROM pods WHERE id = ?", (pod_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"Pod {pod_id!r} not found")

            prev_ids: list[str] = json.loads(row["assigned_gpu_ids_json"] or "[]")
            req_ids = preferred_gpu_ids
            if strict_existing_gpus and not req_ids and prev_ids and gpu_count > 0:
                req_ids = prev_ids

            assigned, reason = self._select_gpus(
                cur=cur,
                gpu_count=gpu_count,
                gpu_shared=gpu_shared,
                requested_gpu_ids=req_ids,
                available_gpu_uuids=available_gpu_uuids,
                exclude_owner=("pod", pod_id),
                preferred_gpu_ids=prev_ids if not req_ids else None,
            )

            if assigned is None:
                if not queue_if_busy or gpu_count > len(available_gpu_uuids):
                    raise InsufficientResourcesError(
                        reason or f"Cannot start pod {pod_id!r}: insufficient GPU capacity"
                    )
                cur.execute(
                    "DELETE FROM gpu_reservations WHERE owner_type = 'pod' AND owner_id = ?",
                    (pod_id,),
                )
                cur.execute(
                    """
                    UPDATE pods
                    SET status = ?, queued_at = ?, gpu_shared = ?, error = NULL, updated_at = ?
                    WHERE id = ?
                    """,
                    (PodStatus.QUEUED.value, now, 1 if gpu_shared else 0, now, pod_id),
                )
                return [], True

            cur.execute(
                "DELETE FROM gpu_reservations WHERE owner_type = 'pod' AND owner_id = ?",
                (pod_id,),
            )
            for uid in assigned:
                cur.execute(
                    """
                    INSERT INTO gpu_reservations (gpu_uuid, owner_type, owner_id, shared, reserved_at)
                    VALUES (?, 'pod', ?, ?, ?)
                    """,
                    (uid, pod_id, 1 if gpu_shared else 0, now),
                )
            cur.execute(
                """
                UPDATE pods
                SET assigned_gpu_ids_json = ?, gpu_shared = ?, status = ?, queued_at = NULL,
                    error = NULL, updated_at = ?
                WHERE id = ?
                """,
                (json.dumps(assigned), 1 if gpu_shared else 0, PodStatus.STARTING.value, now, pod_id),
            )
            return assigned, False

    def claim_ready_queued_pods(
        self, available_gpu_uuids: list[str]
    ) -> list[dict[str, Any]]:
        """FIFO scan of QUEUED pods; existing containers MUST keep their bound GPU UUIDs."""
        claimed: list[dict[str, Any]] = []
        now = utc_now_iso()
        with self.transaction() as cur:
            queued_rows = cur.execute(
                "SELECT * FROM pods WHERE status = ? ORDER BY queued_at ASC, created_at ASC",
                (PodStatus.QUEUED.value,),
            ).fetchall()
            for row in queued_rows:
                pid = row["id"]
                gpu_count = int(row["gpu_count"])
                gpu_shared = bool(row["gpu_shared"])
                stored_ids: list[str] = json.loads(row["assigned_gpu_ids_json"] or "[]")
                # CRITICAL FIX (Phase 4.1): If container already exists, it is physically bound to
                # `stored_ids` in Docker, so it MUST only be promoted when those EXACT GPUs are eligible!
                strict_ids = stored_ids if (stored_ids and gpu_count > 0) else None
                assigned, _reason = self._select_gpus(
                    cur=cur,
                    gpu_count=gpu_count,
                    gpu_shared=gpu_shared,
                    requested_gpu_ids=strict_ids,
                    available_gpu_uuids=available_gpu_uuids,
                    exclude_owner=("pod", pid),
                )
                if assigned is None:
                    if not gpu_shared:
                        break
                    continue

                for uid in assigned:
                    cur.execute(
                        """
                        INSERT INTO gpu_reservations (gpu_uuid, owner_type, owner_id, shared, reserved_at)
                        VALUES (?, 'pod', ?, ?, ?)
                        """,
                        (uid, pid, 1 if gpu_shared else 0, now),
                    )
                next_status = (
                    PodStatus.STARTING.value if row["container_id"] else PodStatus.PROVISIONING.value
                )
                cur.execute(
                    """
                    UPDATE pods
                    SET status = ?, assigned_gpu_ids_json = ?, queued_at = NULL, updated_at = ?
                    WHERE id = ?
                    """,
                    (next_status, json.dumps(assigned), now, pid),
                )
                updated = cur.execute("SELECT * FROM pods WHERE id = ?", (pid,)).fetchone()
                claimed.append(dict(updated))
        return claimed

    def get_queue_positions(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id FROM pods WHERE status = ? ORDER BY queued_at ASC, created_at ASC",
                (PodStatus.QUEUED.value,),
            ).fetchall()
            return {r["id"]: idx + 1 for idx, r in enumerate(rows)}

    def get_oldest_waiter(self) -> tuple[str, str, str] | None:
        """Return oldest waiting workload across queued pods and endpoints with IN_QUEUE jobs.

        Returns (waiter_type: 'pod'|'endpoint', waiter_id, created_at_iso) or None.
        """
        with self._lock:
            pod_row = self._conn.execute(
                """
                SELECT id, COALESCE(queued_at, created_at) AS ts
                FROM pods WHERE status = ?
                ORDER BY ts ASC LIMIT 1
                """,
                (PodStatus.QUEUED.value,),
            ).fetchone()
            ep_row = self._conn.execute(
                """
                SELECT j.endpoint_id AS id, MIN(j.created_at) AS ts
                FROM serverless_jobs j
                JOIN endpoints e ON e.id = j.endpoint_id
                WHERE j.status = ? AND e.status = ?
                GROUP BY j.endpoint_id
                ORDER BY ts ASC LIMIT 1
                """,
                (JobStatus.IN_QUEUE.value, EndpointStatus.ACTIVE.value),
            ).fetchone()
            cands: list[tuple[str, str, str]] = []
            if pod_row:
                cands.append(("pod", pod_row["id"], pod_row["ts"]))
            if ep_row:
                cands.append(("endpoint", ep_row["id"], ep_row["ts"]))
            if not cands:
                return None
            cands.sort(key=lambda x: x[2])
            return cands[0]

    def get_pod(self, pod_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM pods WHERE id = ?", (pod_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"Pod {pod_id!r} not found")
            return dict(row)

    def get_pod_or_none(self, pod_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM pods WHERE id = ?", (pod_id,)).fetchone()
            return dict(row) if row is not None else None

    def get_pod_by_name_or_id(self, identifier: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM pods WHERE id = ?", (identifier,)).fetchone()
            if row is not None:
                return dict(row)
            rows = self._conn.execute(
                "SELECT * FROM pods WHERE name = ?", (identifier,)
            ).fetchall()
            if len(rows) == 1:
                return dict(rows[0])
            if len(rows) > 1:
                raise ConflictError(
                    f"Multiple pods named {identifier!r}; specify the podId instead",
                    details={"matchingPodIds": [r["id"] for r in rows]},
                )
            raise NotFoundError(f"Pod {identifier!r} not found")

    def list_pods(self, status: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if status:
                rows = self._conn.execute(
                    "SELECT * FROM pods WHERE status = ? ORDER BY created_at DESC", (status,)
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM pods ORDER BY created_at DESC"
                ).fetchall()
            return [dict(r) for r in rows]

    def update_pod(self, pod_id: str, **fields: Any) -> dict[str, Any]:
        if not fields:
            return self.get_pod(pod_id)
        fields["updated_at"] = utc_now_iso()
        cols = ", ".join(f"{k} = ?" for k in fields)
        vals = list(fields.values()) + [pod_id]
        with self.transaction() as cur:
            cur.execute(f"UPDATE pods SET {cols} WHERE id = ?", vals)
            row = cur.execute("SELECT * FROM pods WHERE id = ?", (pod_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"Pod {pod_id!r} not found")
            return dict(row)

    def delete_pod_record(self, pod_id: str) -> None:
        with self.transaction() as cur:
            cur.execute(
                "DELETE FROM gpu_reservations WHERE owner_type = 'pod' AND owner_id = ?",
                (pod_id,),
            )
            cur.execute("DELETE FROM processes WHERE pod_id = ?", (pod_id,))
            cur.execute("DELETE FROM pods WHERE id = ?", (pod_id,))

    # ------------------------------------------------------------------
    # Processes
    # ------------------------------------------------------------------

    def insert_process(
        self,
        *,
        process_id: str,
        pod_id: str,
        name: str | None,
        command: list[str],
        workdir: str,
        pid: int | None,
        proc_starttime: str | None,
        container_started_at: str | None,
        job_dir: str,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.transaction() as cur:
            cur.execute(
                """
                INSERT INTO processes (
                    id, pod_id, name, command_json, workdir, status,
                    pid, proc_starttime, container_started_at, exit_code,
                    job_dir, started_at, finished_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, NULL, ?)
                """,
                (
                    process_id,
                    pod_id,
                    name,
                    json.dumps(command),
                    workdir,
                    ProcessStatus.RUNNING.value,
                    pid,
                    proc_starttime,
                    container_started_at,
                    job_dir,
                    now,
                    now,
                ),
            )
            row = cur.execute("SELECT * FROM processes WHERE id = ?", (process_id,)).fetchone()
            return dict(row)

    def get_process(self, pod_id: str, process_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM processes WHERE id = ? AND pod_id = ?", (process_id, pod_id)
            ).fetchone()
            if row is None:
                raise NotFoundError(f"Process {process_id!r} not found in pod {pod_id!r}")
            return dict(row)

    def list_processes(self, pod_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM processes WHERE pod_id = ? ORDER BY started_at DESC", (pod_id,)
            ).fetchall()
            return [dict(r) for r in rows]

    def update_process(self, process_id: str, **fields: Any) -> dict[str, Any]:
        fields["updated_at"] = utc_now_iso()
        cols = ", ".join(f"{k} = ?" for k in fields)
        vals = list(fields.values()) + [process_id]
        with self.transaction() as cur:
            cur.execute(f"UPDATE processes SET {cols} WHERE id = ?", vals)
            row = cur.execute("SELECT * FROM processes WHERE id = ?", (process_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"Process {process_id!r} not found")
            return dict(row)

    def interrupt_running_processes(self, pod_id: str) -> list[str]:
        now = utc_now_iso()
        with self.transaction() as cur:
            rows = cur.execute(
                "SELECT id FROM processes WHERE pod_id = ? AND status = ?",
                (pod_id, ProcessStatus.RUNNING.value),
            ).fetchall()
            ids = [r["id"] for r in rows]
            if ids:
                cur.execute(
                    """
                    UPDATE processes
                    SET status = ?, finished_at = ?, updated_at = ?
                    WHERE pod_id = ? AND status = ?
                    """,
                    (
                        ProcessStatus.INTERRUPTED.value,
                        now,
                        now,
                        pod_id,
                        ProcessStatus.RUNNING.value,
                    ),
                )
            return ids

    # ------------------------------------------------------------------
    # Templates, Volumes, Secrets, Registries
    # ------------------------------------------------------------------

    def create_template(
        self,
        *,
        template_id: str,
        name: str,
        description: str | None,
        image: str,
        gpu_count: int,
        gpu_shared: bool,
        command: list[str] | None,
        keep_alive: bool,
        env_json: str,
        ports_spec: list[str],
        shm_size_mb: int | None,
        memory_limit_mb: int | None,
        cpu_count: float | None,
        workdir: str,
        auto_stop_minutes: int | None,
        enable_ssh: bool,
        enable_jupyter: bool,
        secret_names: list[str],
        registry_id: str | None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.transaction() as cur:
            if cur.execute("SELECT id FROM templates WHERE name = ?", (name,)).fetchone():
                raise ConflictError(f"Template named {name!r} already exists")
            cur.execute(
                """
                INSERT INTO templates (
                    id, name, description, image, gpu_count, gpu_shared,
                    command_json, keep_alive, env_json, ports_spec_json,
                    shm_size_mb, memory_limit_mb, cpu_count, workdir,
                    auto_stop_minutes, enable_ssh, enable_jupyter,
                    secret_names_json, registry_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    template_id,
                    name,
                    description,
                    image,
                    gpu_count,
                    1 if gpu_shared else 0,
                    json.dumps(command) if command is not None else None,
                    1 if keep_alive else 0,
                    env_json,
                    json.dumps(ports_spec),
                    shm_size_mb,
                    memory_limit_mb,
                    cpu_count,
                    workdir,
                    auto_stop_minutes,
                    1 if enable_ssh else 0,
                    1 if enable_jupyter else 0,
                    json.dumps(secret_names),
                    registry_id,
                    now,
                    now,
                ),
            )
            return dict(cur.execute("SELECT * FROM templates WHERE id = ?", (template_id,)).fetchone())

    def get_template(self, identifier: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM templates WHERE id = ? OR name = ?", (identifier, identifier)
            ).fetchone()
            if row is None:
                raise NotFoundError(f"Template {identifier!r} not found")
            return dict(row)

    def list_templates(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                dict(r)
                for r in self._conn.execute("SELECT * FROM templates ORDER BY name ASC").fetchall()
            ]

    def delete_template(self, identifier: str) -> dict[str, Any]:
        row = self.get_template(identifier)
        with self.transaction() as cur:
            cur.execute("DELETE FROM templates WHERE id = ?", (row["id"],))
        return row

    def create_volume(
        self, *, volume_id: str, name: str, description: str | None, host_path: str
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.transaction() as cur:
            if cur.execute("SELECT id FROM volumes WHERE name = ?", (name,)).fetchone():
                raise ConflictError(f"Volume named {name!r} already exists")
            cur.execute(
                "INSERT INTO volumes (id, name, description, host_path, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                (volume_id, name, description, host_path, now, now),
            )
            return dict(cur.execute("SELECT * FROM volumes WHERE id = ?", (volume_id,)).fetchone())

    def get_volume(self, identifier: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM volumes WHERE id = ? OR name = ?", (identifier, identifier)
            ).fetchone()
            if row is None:
                raise NotFoundError(f"Volume {identifier!r} not found")
            return dict(row)

    def list_volumes(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                dict(r)
                for r in self._conn.execute("SELECT * FROM volumes ORDER BY name ASC").fetchall()
            ]

    def pods_referencing_volume(self, volume_id: str) -> list[str]:
        with self._lock:
            rows = self._conn.execute("SELECT id, volumes_json FROM pods").fetchall()
            return [
                r["id"]
                for r in rows
                if any(v.get("volumeId") == volume_id for v in json.loads(r["volumes_json"] or "[]"))
            ]

    def endpoints_referencing_volume(self, volume_id: str) -> list[str]:
        with self._lock:
            rows = self._conn.execute("SELECT id, volumes_json FROM endpoints").fetchall()
            return [
                r["id"]
                for r in rows
                if any(v.get("volumeId") == volume_id for v in json.loads(r["volumes_json"] or "[]"))
            ]

    def endpoints_referencing_secret(self, secret_name: str) -> list[str]:
        with self._lock:
            rows = self._conn.execute("SELECT id, secret_names_json FROM endpoints").fetchall()
            return [
                r["id"]
                for r in rows
                if secret_name in json.loads(r["secret_names_json"] or "[]")
            ]

    def endpoints_referencing_registry(self, registry_id: str) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id FROM endpoints WHERE registry_id = ?", (registry_id,)
            ).fetchall()
            return [r["id"] for r in rows]

    def delete_volume_record(self, volume_id: str) -> None:
        with self.transaction() as cur:
            cur.execute("DELETE FROM volumes WHERE id = ?", (volume_id,))

    def upsert_secret(
        self, *, name: str, encrypted_value: str, description: str | None
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.transaction() as cur:
            if cur.execute("SELECT 1 FROM secrets WHERE name = ?", (name,)).fetchone():
                cur.execute(
                    "UPDATE secrets SET encrypted_value = ?, description = COALESCE(?, description), updated_at = ? WHERE name = ?",
                    (encrypted_value, description, now, name),
                )
            else:
                cur.execute(
                    "INSERT INTO secrets (name, encrypted_value, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                    (name, encrypted_value, description, now, now),
                )
            return dict(cur.execute("SELECT * FROM secrets WHERE name = ?", (name,)).fetchone())

    def get_secret(self, name: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM secrets WHERE name = ?", (name,)).fetchone()
            if row is None:
                raise NotFoundError(f"Secret {name!r} not found")
            return dict(row)

    def list_secrets(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                dict(r)
                for r in self._conn.execute(
                    "SELECT name, description, created_at, updated_at FROM secrets ORDER BY name ASC"
                ).fetchall()
            ]

    def delete_secret(self, name: str) -> None:
        with self.transaction() as cur:
            cur.execute("DELETE FROM secrets WHERE name = ?", (name,))

    def create_registry(
        self,
        *,
        registry_id: str,
        name: str,
        server: str,
        username: str,
        encrypted_password: str,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.transaction() as cur:
            if cur.execute("SELECT id FROM registries WHERE name = ?", (name,)).fetchone():
                raise ConflictError(f"Registry named {name!r} already exists")
            cur.execute(
                "INSERT INTO registries (id, name, server, username, encrypted_password, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (registry_id, name, server, username, encrypted_password, now, now),
            )
            return dict(cur.execute("SELECT * FROM registries WHERE id = ?", (registry_id,)).fetchone())

    def get_registry(self, identifier: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM registries WHERE id = ? OR name = ?", (identifier, identifier)
            ).fetchone()
            if row is None:
                raise NotFoundError(f"Registry {identifier!r} not found")
            return dict(row)

    def find_registry_for_image(self, image: str) -> dict[str, Any] | None:
        server = image_registry_host(image)
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM registries WHERE server = ? ORDER BY created_at ASC", (server,)
            ).fetchall()
            return dict(rows[0]) if len(rows) == 1 else None

    def list_registries(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                dict(r)
                for r in self._conn.execute(
                    "SELECT id, name, server, username, created_at, updated_at FROM registries ORDER BY name ASC"
                ).fetchall()
            ]

    def delete_registry(self, identifier: str) -> dict[str, Any]:
        row = self.get_registry(identifier)
        with self.transaction() as cur:
            cur.execute("DELETE FROM registries WHERE id = ?", (row["id"],))
        return row

    # ------------------------------------------------------------------
    # Step 4: Serverless Endpoints, Workers, Jobs, Attempts, Streams
    # ------------------------------------------------------------------

    def create_endpoint(self, **kwargs: Any) -> dict[str, Any]:
        now = utc_now_iso()
        with self.transaction() as cur:
            if cur.execute("SELECT id FROM endpoints WHERE name = ?", (kwargs["name"],)).fetchone():
                raise ConflictError(f"Endpoint named {kwargs['name']!r} already exists")
            kwargs["created_at"] = now
            kwargs["updated_at"] = now
            cols = ", ".join(kwargs.keys())
            qs = ", ".join("?" for _ in kwargs)
            cur.execute(f"INSERT INTO endpoints ({cols}) VALUES ({qs})", list(kwargs.values()))
            return dict(cur.execute("SELECT * FROM endpoints WHERE id = ?", (kwargs["id"],)).fetchone())

    def get_endpoint(self, identifier: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM endpoints WHERE id = ? OR name = ?", (identifier, identifier)
            ).fetchone()
            if row is None:
                raise NotFoundError(f"Endpoint {identifier!r} not found")
            return dict(row)

    def get_endpoint_or_none(self, identifier: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM endpoints WHERE id = ? OR name = ?", (identifier, identifier)
            ).fetchone()
            return dict(row) if row is not None else None

    def list_endpoints(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                dict(r)
                for r in self._conn.execute("SELECT * FROM endpoints ORDER BY name ASC").fetchall()
            ]

    def update_endpoint(self, endpoint_id: str, **fields: Any) -> dict[str, Any]:
        if not fields:
            return self.get_endpoint(endpoint_id)
        fields["updated_at"] = utc_now_iso()
        cols = ", ".join(f"{k} = ?" for k in fields)
        vals = list(fields.values()) + [endpoint_id]
        with self.transaction() as cur:
            cur.execute(f"UPDATE endpoints SET {cols} WHERE id = ?", vals)
            row = cur.execute("SELECT * FROM endpoints WHERE id = ?", (endpoint_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"Endpoint {endpoint_id!r} not found")
            return dict(row)

    def delete_endpoint_record(self, endpoint_id: str) -> None:
        with self.transaction() as cur:
            wrows = cur.execute(
                "SELECT id FROM serverless_workers WHERE endpoint_id = ?", (endpoint_id,)
            ).fetchall()
            for wr in wrows:
                cur.execute(
                    "DELETE FROM gpu_reservations WHERE owner_type = 'worker' AND owner_id = ?",
                    (wr["id"],),
                )
            cur.execute("DELETE FROM endpoints WHERE id = ?", (endpoint_id,))

    # ---- Workers ----

    def create_worker_with_reservation(
        self,
        *,
        worker_id: str,
        endpoint_id: str,
        config_version: int,
        gpu_count: int,
        gpu_shared: bool,
        available_gpu_uuids: list[str],
        token_hash: str,
    ) -> dict[str, Any] | None:
        """Atomically reserve GPUs and insert a PROVISIONING worker row, or return None if GPUs unavailable."""
        now = utc_now_iso()
        with self.transaction() as cur:
            ep = cur.execute("SELECT status FROM endpoints WHERE id = ?", (endpoint_id,)).fetchone()
            if ep is None or ep["status"] != EndpointStatus.ACTIVE.value:
                return None

            assigned, _reason = self._select_gpus(
                cur=cur,
                gpu_count=gpu_count,
                gpu_shared=gpu_shared,
                requested_gpu_ids=None,
                available_gpu_uuids=available_gpu_uuids,
            )
            if assigned is None:
                return None

            cur.execute(
                """
                INSERT INTO serverless_workers (
                    id, endpoint_id, status, config_version, assigned_gpu_ids_json,
                    gpu_shared, token_hash, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    worker_id,
                    endpoint_id,
                    WorkerStatus.PROVISIONING.value,
                    config_version,
                    json.dumps(assigned),
                    1 if gpu_shared else 0,
                    token_hash,
                    now,
                    now,
                ),
            )
            for uid in assigned:
                cur.execute(
                    """
                    INSERT INTO gpu_reservations (gpu_uuid, owner_type, owner_id, shared, reserved_at)
                    VALUES (?, 'worker', ?, ?, ?)
                    """,
                    (uid, worker_id, 1 if gpu_shared else 0, now),
                )
            return dict(
                cur.execute("SELECT * FROM serverless_workers WHERE id = ?", (worker_id,)).fetchone()
            )

    def get_worker(self, worker_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM serverless_workers WHERE id = ?", (worker_id,)
            ).fetchone()
            return dict(row) if row is not None else None

    def list_workers(
        self, endpoint_id: str | None = None, *, live_only: bool = False
    ) -> list[dict[str, Any]]:
        live_states = (
            WorkerStatus.PROVISIONING.value,
            WorkerStatus.INITIALIZING.value,
            WorkerStatus.IDLE.value,
            WorkerStatus.RUNNING.value,
            WorkerStatus.DRAINING.value,
            WorkerStatus.UNCERTAIN.value,
        )
        with self._lock:
            if endpoint_id and live_only:
                qs = ",".join("?" for _ in live_states)
                rows = self._conn.execute(
                    f"SELECT * FROM serverless_workers WHERE endpoint_id = ? AND status IN ({qs}) ORDER BY created_at ASC",
                    (endpoint_id, *live_states),
                ).fetchall()
            elif endpoint_id:
                rows = self._conn.execute(
                    "SELECT * FROM serverless_workers WHERE endpoint_id = ? ORDER BY created_at DESC",
                    (endpoint_id,),
                ).fetchall()
            elif live_only:
                qs = ",".join("?" for _ in live_states)
                rows = self._conn.execute(
                    f"SELECT * FROM serverless_workers WHERE status IN ({qs}) ORDER BY created_at ASC",
                    live_states,
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM serverless_workers ORDER BY created_at DESC"
                ).fetchall()
            return [dict(r) for r in rows]

    def update_worker(self, worker_id: str, **fields: Any) -> dict[str, Any] | None:
        if not fields:
            return self.get_worker(worker_id)
        fields["updated_at"] = utc_now_iso()
        cols = ", ".join(f"{k} = ?" for k in fields)
        vals = list(fields.values()) + [worker_id]
        with self.transaction() as cur:
            cur.execute(f"UPDATE serverless_workers SET {cols} WHERE id = ?", vals)
            row = cur.execute(
                "SELECT * FROM serverless_workers WHERE id = ?", (worker_id,)
            ).fetchone()
            return dict(row) if row is not None else None

    def count_active_leases_for_worker(self, worker_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS c FROM job_attempts WHERE worker_id = ? AND status IN ('LEASED', 'STOPPING')",
                (worker_id,),
            ).fetchone()
            return int(row["c"]) if row else 0

    def list_active_attempts_for_worker(self, worker_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM job_attempts WHERE worker_id = ? AND status IN ('LEASED', 'STOPPING') ORDER BY claimed_at ASC",
                (worker_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    # ---- Jobs & Attempt-Scoped Leases ----

    def create_job(
        self,
        *,
        job_id: str,
        endpoint_id: str,
        input_json: str,
        max_retries: int,
        execution_timeout_seconds: int,
        queue_ttl_seconds: int,
        max_queued_jobs: int,
        request_key: str | None = None,
        request_fingerprint: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        now = utc_now_iso()
        expires_at = (
            datetime.now(UTC) + timedelta(seconds=queue_ttl_seconds)
        ).isoformat()
        with self.transaction() as cur:
            if request_key is not None:
                existing = cur.execute(
                    "SELECT * FROM serverless_jobs WHERE endpoint_id = ? AND request_key = ?",
                    (endpoint_id, request_key),
                ).fetchone()
                if existing is not None:
                    if existing["request_fingerprint"] != request_fingerprint:
                        raise ConflictError(
                            f"requestKey {request_key!r} already used with different input on endpoint {endpoint_id!r}",
                            details={"existingJobId": existing["id"]},
                        )
                    return dict(existing), False

            q_count = int(
                cur.execute(
                    "SELECT COUNT(*) AS c FROM serverless_jobs WHERE endpoint_id = ? AND status = ?",
                    (endpoint_id, JobStatus.IN_QUEUE.value),
                ).fetchone()["c"]
            )
            if q_count >= max_queued_jobs:
                raise InsufficientResourcesError(
                    f"Endpoint {endpoint_id!r} queue is full ({q_count}/{max_queued_jobs} queued jobs)."
                )

            cur.execute(
                """
                INSERT INTO serverless_jobs (
                    id, endpoint_id, status, input_json, attempts, max_retries,
                    execution_timeout_seconds, request_key, request_fingerprint,
                    created_at, expires_at, updated_at
                ) VALUES (?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    endpoint_id,
                    JobStatus.IN_QUEUE.value,
                    input_json,
                    max_retries,
                    execution_timeout_seconds,
                    request_key,
                    request_fingerprint,
                    now,
                    expires_at,
                    now,
                ),
            )
            row = cur.execute("SELECT * FROM serverless_jobs WHERE id = ?", (job_id,)).fetchone()
            return dict(row), True

    def get_job(self, endpoint_id: str, job_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM serverless_jobs WHERE id = ? AND endpoint_id = ?",
                (job_id, endpoint_id),
            ).fetchone()
            if row is None:
                raise NotFoundError(f"Job {job_id!r} not found on endpoint {endpoint_id!r}")
            return dict(row)

    def get_job_by_id(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM serverless_jobs WHERE id = ?", (job_id,)
            ).fetchone()
            return dict(row) if row is not None else None

    def list_jobs(
        self, endpoint_id: str, *, status: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        with self._lock:
            if status:
                rows = self._conn.execute(
                    "SELECT * FROM serverless_jobs WHERE endpoint_id = ? AND status = ? ORDER BY created_at DESC LIMIT ?",
                    (endpoint_id, status, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM serverless_jobs WHERE endpoint_id = ? ORDER BY created_at DESC LIMIT ?",
                    (endpoint_id, limit),
                ).fetchall()
            return [dict(r) for r in rows]

    def get_endpoint_job_counts(self, endpoint_id: str) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) AS c FROM serverless_jobs WHERE endpoint_id = ? GROUP BY status",
                (endpoint_id,),
            ).fetchall()
            return {r["status"]: int(r["c"]) for r in rows}

    def claim_next_job_for_worker(
        self,
        *,
        endpoint_id: str,
        worker_id: str,
        max_concurrency: int = 1,
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        """Atomically re-verify worker eligibility, claim 1 IN_QUEUE job, and create an attempt lease.

        Returns (job_row, attempt_row) or None.
        """
        now = utc_now_iso()
        with self.transaction() as cur:
            ep = cur.execute("SELECT * FROM endpoints WHERE id = ?", (endpoint_id,)).fetchone()
            if ep is None or ep["status"] != EndpointStatus.ACTIVE.value:
                return None

            wrk = cur.execute(
                "SELECT * FROM serverless_workers WHERE id = ? AND endpoint_id = ?",
                (worker_id, endpoint_id),
            ).fetchone()
            if wrk is None:
                return None
            if wrk["status"] not in (
                WorkerStatus.INITIALIZING.value,
                WorkerStatus.IDLE.value,
                WorkerStatus.RUNNING.value,
            ):
                return None
            if int(wrk["config_version"]) != int(ep["config_version"]):
                # Stale config version -> mark draining so it doesn't take new work
                cur.execute(
                    "UPDATE serverless_workers SET status = ?, updated_at = ? WHERE id = ?",
                    (WorkerStatus.DRAINING.value, now, worker_id),
                )
                return None

            active_leases = int(
                cur.execute(
                    "SELECT COUNT(*) AS c FROM job_attempts WHERE worker_id = ? AND status IN ('LEASED', 'STOPPING')",
                    (worker_id,),
                ).fetchone()["c"]
            )
            if active_leases >= max_concurrency:
                return None

            job = cur.execute(
                """
                SELECT * FROM serverless_jobs
                WHERE endpoint_id = ? AND status = ?
                ORDER BY created_at ASC
                LIMIT 1
                """,
                (endpoint_id, JobStatus.IN_QUEUE.value),
            ).fetchone()
            if job is None:
                # Worker is ready and idle
                if wrk["status"] == WorkerStatus.INITIALIZING.value:
                    cur.execute(
                        "UPDATE serverless_workers SET status = ?, ready_at = COALESCE(ready_at, ?), idle_since = COALESCE(idle_since, ?), updated_at = ? WHERE id = ?",
                        (WorkerStatus.IDLE.value, now, now, now, worker_id),
                    )
                return None

            attempt_id = f"att-{uuid.uuid4().hex[:12]}"
            cur.execute(
                """
                INSERT INTO job_attempts (id, job_id, endpoint_id, worker_id, status, claimed_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (attempt_id, job["id"], endpoint_id, worker_id, AttemptStatus.LEASED.value, now),
            )
            cur.execute(
                """
                UPDATE serverless_jobs
                SET status = ?, worker_id = ?, current_attempt_id = ?,
                    attempts = attempts + 1, started_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (JobStatus.IN_PROGRESS.value, worker_id, attempt_id, now, now, job["id"]),
            )
            cur.execute(
                """
                UPDATE serverless_workers
                SET status = ?, ready_at = COALESCE(ready_at, ?), idle_since = NULL, updated_at = ?
                WHERE id = ?
                """,
                (WorkerStatus.RUNNING.value, now, now, worker_id),
            )
            j_row = dict(
                cur.execute("SELECT * FROM serverless_jobs WHERE id = ?", (job["id"],)).fetchone()
            )
            a_row = dict(
                cur.execute("SELECT * FROM job_attempts WHERE id = ?", (attempt_id,)).fetchone()
            )
            return j_row, a_row

    def get_attempt(self, attempt_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM job_attempts WHERE id = ?", (attempt_id,)
            ).fetchone()
            return dict(row) if row is not None else None

    def ack_attempts(self, worker_id: str, attempt_ids: list[str]) -> None:
        if not attempt_ids:
            return
        now = utc_now_iso()
        with self.transaction() as cur:
            for aid in attempt_ids:
                cur.execute(
                    """
                    UPDATE job_attempts
                    SET ack_at = COALESCE(ack_at, ?)
                    WHERE id = ? AND worker_id = ? AND status IN ('LEASED', 'STOPPING')
                    """,
                    (now, aid, worker_id),
                )

    def clear_stopping_attempts_not_in(
        self, worker_id: str, reported_attempt_ids: set[str]
    ) -> int:
        """Clear STOPPING leases that the worker's ping/job-take confirms are no longer running."""
        now = utc_now_iso()
        cleared = 0
        with self.transaction() as cur:
            rows = cur.execute(
                "SELECT id FROM job_attempts WHERE worker_id = ? AND status = ?",
                (worker_id, AttemptStatus.STOPPING.value),
            ).fetchall()
            for r in rows:
                if r["id"] not in reported_attempt_ids:
                    cur.execute(
                        "UPDATE job_attempts SET status = ?, finished_at = ? WHERE id = ?",
                        (AttemptStatus.DONE.value, now, r["id"]),
                    )
                    cleared += 1
            if cleared:
                self._refresh_worker_idle_unlocked(cur, worker_id, now)
        return cleared

    @staticmethod
    def _refresh_worker_idle_unlocked(
        cur: sqlite3.Cursor, worker_id: str, now: str
    ) -> None:
        wrk = cur.execute(
            "SELECT status FROM serverless_workers WHERE id = ?", (worker_id,)
        ).fetchone()
        if wrk is None or wrk["status"] != WorkerStatus.RUNNING.value:
            return
        remaining = int(
            cur.execute(
                "SELECT COUNT(*) AS c FROM job_attempts WHERE worker_id = ? AND status IN ('LEASED', 'STOPPING')",
                (worker_id,),
            ).fetchone()["c"]
        )
        if remaining == 0:
            cur.execute(
                "UPDATE serverless_workers SET status = ?, idle_since = ?, updated_at = ? WHERE id = ?",
                (WorkerStatus.IDLE.value, now, now, worker_id),
            )

    def update_job_progress(
        self, *, attempt_id: str, worker_id: str, progress_json: str
    ) -> tuple[bool, str]:
        """Update progress only if attempt is active and job is still IN_PROGRESS."""
        now = utc_now_iso()
        with self.transaction() as cur:
            att = cur.execute(
                "SELECT * FROM job_attempts WHERE id = ? AND worker_id = ?",
                (attempt_id, worker_id),
            ).fetchone()
            if att is None:
                return False, "attempt_not_found"
            job = cur.execute(
                "SELECT status, current_attempt_id FROM serverless_jobs WHERE id = ?",
                (att["job_id"],),
            ).fetchone()
            if job is None or job["current_attempt_id"] != attempt_id:
                return False, "stale_attempt"
            if job["status"] != JobStatus.IN_PROGRESS.value:
                return False, "already_terminal"
            cur.execute(
                "UPDATE job_attempts SET ack_at = COALESCE(ack_at, ?) WHERE id = ?",
                (now, attempt_id),
            )
            cur.execute(
                "UPDATE serverless_jobs SET progress_json = ?, updated_at = ? WHERE id = ?",
                (progress_json, now, att["job_id"]),
            )
            return True, "ok"

    def append_stream_chunk(
        self,
        *,
        attempt_id: str,
        worker_id: str,
        payload_json: str,
        max_stream_bytes: int,
    ) -> tuple[bool, str]:
        now = utc_now_iso()
        byte_size = len(payload_json.encode("utf-8"))
        with self.transaction() as cur:
            att = cur.execute(
                "SELECT * FROM job_attempts WHERE id = ? AND worker_id = ?",
                (attempt_id, worker_id),
            ).fetchone()
            if att is None:
                return False, "attempt_not_found"
            job = cur.execute(
                "SELECT id, status, current_attempt_id, stream_bytes FROM serverless_jobs WHERE id = ?",
                (att["job_id"],),
            ).fetchone()
            if job is None or job["current_attempt_id"] != attempt_id:
                return False, "stale_attempt"
            if job["status"] != JobStatus.IN_PROGRESS.value:
                return False, "already_terminal"

            cur.execute(
                "UPDATE job_attempts SET ack_at = COALESCE(ack_at, ?) WHERE id = ?",
                (now, attempt_id),
            )
            new_total = int(job["stream_bytes"]) + byte_size
            if new_total > max_stream_bytes:
                cur.execute(
                    "UPDATE serverless_jobs SET stream_truncated = 1, updated_at = ? WHERE id = ?",
                    (now, job["id"]),
                )
                return True, "truncated"

            cur.execute(
                """
                INSERT INTO job_stream_chunks (job_id, attempt_id, payload_json, byte_size, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (job["id"], attempt_id, payload_json, byte_size, now),
            )
            cur.execute(
                "UPDATE serverless_jobs SET stream_bytes = ?, updated_at = ? WHERE id = ?",
                (new_total, now, job["id"]),
            )
            return True, "ok"

    def list_stream_chunks(
        self, job_id: str, *, since_seq: int = 0, limit: int = 500
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT seq, payload_json, created_at
                FROM job_stream_chunks
                WHERE job_id = ? AND seq > ?
                ORDER BY seq ASC
                LIMIT ?
                """,
                (job_id, since_seq, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def complete_job_attempt(
        self,
        *,
        attempt_id: str,
        worker_id: str,
        output_json: str | None,
        error: str | None,
        is_stream: bool = False,
        result_ttl_seconds: int = 3600,
    ) -> tuple[str, dict[str, Any] | None]:
        """Atomically complete or fail a job attempt.

        Returns (code, job_row_or_none) where code is one of:
        - 'ok'
        - 'already_terminal' (400 in SDK contract; lease still cleared!)
        - 'attempt_not_found' (403/404)
        - 'stale_attempt' (400)
        """
        now = utc_now_iso()
        expires_at = (
            datetime.now(UTC) + timedelta(seconds=result_ttl_seconds)
        ).isoformat()
        with self.transaction() as cur:
            att = cur.execute(
                "SELECT * FROM job_attempts WHERE id = ? AND worker_id = ?",
                (attempt_id, worker_id),
            ).fetchone()
            if att is None:
                return "attempt_not_found", None

            # Always clear this attempt lease when job-done arrives
            cur.execute(
                "UPDATE job_attempts SET status = ?, ack_at = COALESCE(ack_at, ?), finished_at = ? WHERE id = ?",
                (AttemptStatus.DONE.value, now, now, attempt_id),
            )
            self._refresh_worker_idle_unlocked(cur, worker_id, now)

            job = cur.execute(
                "SELECT * FROM serverless_jobs WHERE id = ?", (att["job_id"],)
            ).fetchone()
            if job is None:
                return "attempt_not_found", None
            if job["current_attempt_id"] != attempt_id:
                return "stale_attempt", dict(job)
            if job["status"] != JobStatus.IN_PROGRESS.value:
                return "already_terminal", dict(job)

            if error:
                cur.execute(
                    """
                    UPDATE serverless_jobs
                    SET status = ?, error = ?, finished_at = ?, expires_at = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (JobStatus.FAILED.value, error, now, expires_at, now, job["id"]),
                )
                cur.execute(
                    "UPDATE serverless_workers SET jobs_failed = jobs_failed + 1, updated_at = ? WHERE id = ?",
                    (now, worker_id),
                )
            else:
                final_output = output_json
                # Generator completion (`isStream=true`) often sends {"output": []}; synthesize from chunks if empty
                if is_stream and (final_output is None or final_output in ("[]", "null", '""')):
                    chunks = cur.execute(
                        "SELECT payload_json FROM job_stream_chunks WHERE job_id = ? AND attempt_id = ? ORDER BY seq ASC",
                        (job["id"], attempt_id),
                    ).fetchall()
                    if chunks:
                        final_output = json.dumps(
                            [json.loads(c["payload_json"]) for c in chunks]
                        )
                cur.execute(
                    """
                    UPDATE serverless_jobs
                    SET status = ?, output_json = ?, error = NULL, finished_at = ?, expires_at = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (JobStatus.COMPLETED.value, final_output, now, expires_at, now, job["id"]),
                )
                cur.execute(
                    "UPDATE serverless_workers SET jobs_completed = jobs_completed + 1, updated_at = ? WHERE id = ?",
                    (now, worker_id),
                )
            updated = dict(
                cur.execute("SELECT * FROM serverless_jobs WHERE id = ?", (job["id"],)).fetchone()
            )
            return "ok", updated

    def cancel_job(
        self, endpoint_id: str, job_id: str, *, reason: str | None = None, timed_out: bool = False
    ) -> tuple[dict[str, Any], str | None]:
        """Cancel or time out a job. Returns (updated_job_row, worker_id_to_signal_or_none)."""
        now = utc_now_iso()
        target_status = JobStatus.TIMED_OUT.value if timed_out else JobStatus.CANCELLED.value
        with self.transaction() as cur:
            job = cur.execute(
                "SELECT * FROM serverless_jobs WHERE id = ? AND endpoint_id = ?",
                (job_id, endpoint_id),
            ).fetchone()
            if job is None:
                raise NotFoundError(f"Job {job_id!r} not found on endpoint {endpoint_id!r}")

            st = job["status"]
            if st in (
                JobStatus.COMPLETED.value,
                JobStatus.FAILED.value,
                JobStatus.CANCELLED.value,
                JobStatus.TIMED_OUT.value,
            ):
                return dict(job), None

            worker_to_signal: str | None = None
            if st == JobStatus.IN_QUEUE.value:
                cur.execute(
                    """
                    UPDATE serverless_jobs
                    SET status = ?, error = ?, finished_at = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (target_status, reason, now, now, job_id),
                )
            elif st == JobStatus.IN_PROGRESS.value:
                cur.execute(
                    """
                    UPDATE serverless_jobs
                    SET status = ?, error = ?, finished_at = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (target_status, reason, now, now, job_id),
                )
                if job["current_attempt_id"]:
                    cur.execute(
                        """
                        UPDATE job_attempts
                        SET status = ?, stop_requested_at = COALESCE(stop_requested_at, ?)
                        WHERE id = ? AND status = ?
                        """,
                        (
                            AttemptStatus.STOPPING.value,
                            now,
                            job["current_attempt_id"],
                            AttemptStatus.LEASED.value,
                        ),
                    )
                worker_to_signal = job["worker_id"]

            updated = dict(
                cur.execute("SELECT * FROM serverless_jobs WHERE id = ?", (job_id,)).fetchone()
            )
            return updated, worker_to_signal

    def get_stopping_attempts_due(
        self, worker_id: str, *, redeliver_after_seconds: float = 5.0
    ) -> list[str]:
        """Return STOPPING attempt IDs that haven't been sent yet or are due for redelivery."""
        now_dt = datetime.now(UTC)
        now = now_dt.isoformat()
        due: list[str] = []
        with self.transaction() as cur:
            rows = cur.execute(
                """
                SELECT id, last_stop_sent_at
                FROM job_attempts
                WHERE worker_id = ? AND status = ?
                """,
                (worker_id, AttemptStatus.STOPPING.value),
            ).fetchall()
            for r in rows:
                last_sent = r["last_stop_sent_at"]
                if last_sent is None:
                    is_due = True
                else:
                    try:
                        dt = datetime.fromisoformat(last_sent.replace("Z", "+00:00"))
                        is_due = (now_dt - dt).total_seconds() >= redeliver_after_seconds
                    except ValueError:
                        is_due = True
                if is_due:
                    due.append(r["id"])
                    cur.execute(
                        "UPDATE job_attempts SET last_stop_sent_at = ? WHERE id = ?",
                        (now, r["id"]),
                    )
        return due

    def abandon_worker_attempts_and_requeue_or_fail(
        self,
        worker_id: str,
        *,
        error_reason: str,
        requeue_unacked_free: bool = False,
    ) -> list[str]:
        """Abandon all active attempts for a dead/recycled worker; retry within max_retries or fail."""
        now = utc_now_iso()
        affected_jobs: list[str] = []
        with self.transaction() as cur:
            atts = cur.execute(
                "SELECT * FROM job_attempts WHERE worker_id = ? AND status IN ('LEASED', 'STOPPING')",
                (worker_id,),
            ).fetchall()
            for att in atts:
                cur.execute(
                    "UPDATE job_attempts SET status = ?, finished_at = ? WHERE id = ?",
                    (AttemptStatus.ABANDONED.value, now, att["id"]),
                )
                job = cur.execute(
                    "SELECT * FROM serverless_jobs WHERE id = ?", (att["job_id"],)
                ).fetchone()
                if job is None or job["current_attempt_id"] != att["id"]:
                    continue
                if job["status"] != JobStatus.IN_PROGRESS.value:
                    continue

                affected_jobs.append(job["id"])
                unacked = requeue_unacked_free and att["ack_at"] is None
                can_retry = unacked or (int(job["attempts"]) <= int(job["max_retries"]))
                if can_retry:
                    new_attempts = max(0, int(job["attempts"]) - 1) if unacked else int(job["attempts"])
                    cur.execute(
                        """
                        UPDATE serverless_jobs
                        SET status = ?, worker_id = NULL, current_attempt_id = NULL,
                            attempts = ?, error = ?, started_at = NULL, updated_at = ?
                        WHERE id = ?
                        """,
                        (JobStatus.IN_QUEUE.value, new_attempts, error_reason, now, job["id"]),
                    )
                else:
                    cur.execute(
                        """
                        UPDATE serverless_jobs
                        SET status = ?, error = ?, finished_at = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (JobStatus.FAILED.value, error_reason, now, now, job["id"]),
                    )
        return affected_jobs

    def purge_endpoint_queue(self, endpoint_id: str) -> list[str]:
        now = utc_now_iso()
        with self.transaction() as cur:
            rows = cur.execute(
                "SELECT id FROM serverless_jobs WHERE endpoint_id = ? AND status = ?",
                (endpoint_id, JobStatus.IN_QUEUE.value),
            ).fetchall()
            ids = [r["id"] for r in rows]
            if ids:
                cur.execute(
                    """
                    UPDATE serverless_jobs
                    SET status = ?, error = 'Purged from queue', finished_at = ?, updated_at = ?
                    WHERE endpoint_id = ? AND status = ?
                    """,
                    (JobStatus.CANCELLED.value, now, now, endpoint_id, JobStatus.IN_QUEUE.value),
                )
            return ids

    def fail_queued_jobs_for_endpoint(self, endpoint_id: str, reason: str) -> int:
        now = utc_now_iso()
        with self.transaction() as cur:
            cur.execute(
                """
                UPDATE serverless_jobs
                SET status = ?, error = ?, finished_at = ?, updated_at = ?
                WHERE endpoint_id = ? AND status = ?
                """,
                (JobStatus.FAILED.value, reason, now, now, endpoint_id, JobStatus.IN_QUEUE.value),
            )
            return cur.rowcount

    def expire_and_prune_jobs_and_workers(self) -> None:
        """Expire old IN_QUEUE jobs and purge old terminal jobs & stopped worker rows."""
        now = utc_now_iso()
        cutoff_workers = (datetime.now(UTC) - timedelta(hours=24)).isoformat()
        with self.transaction() as cur:
            # Expire IN_QUEUE jobs past expires_at
            cur.execute(
                """
                UPDATE serverless_jobs
                SET status = ?, error = 'Queue TTL expired', finished_at = ?, updated_at = ?
                WHERE status = ? AND expires_at IS NOT NULL AND expires_at <= ?
                """,
                (JobStatus.TIMED_OUT.value, now, now, JobStatus.IN_QUEUE.value, now),
            )
            # Prune terminal jobs past expires_at
            cur.execute(
                """
                DELETE FROM serverless_jobs
                WHERE status IN ('COMPLETED', 'FAILED', 'CANCELLED', 'TIMED_OUT')
                  AND expires_at IS NOT NULL AND expires_at <= ?
                """,
                (now,),
            )
            # Prune old stopped/error workers with no active reservations or active attempts
            cur.execute(
                """
                DELETE FROM serverless_workers
                WHERE status IN ('STOPPED', 'ERROR')
                  AND updated_at <= ?
                  AND id NOT IN (SELECT owner_id FROM gpu_reservations WHERE owner_type = 'worker')
                  AND id NOT IN (SELECT worker_id FROM job_attempts WHERE status IN ('LEASED', 'STOPPING'))
                """,
                (cutoff_workers,),
            )


def image_registry_host(image: str) -> str:
    """Extract normalized registry host from a Docker image reference."""
    first = image.split("/", 1)[0] if "/" in image else ""
    if not first or ("." not in first and ":" not in first and first != "localhost"):
        return "docker.io"
    return first
