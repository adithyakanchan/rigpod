"""SQLite state store with transactional GPU sharing, queuing, templates, volumes, secrets, and registries."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rigpod.errors import ConflictError, InsufficientResourcesError, NotFoundError
from rigpod.models import PodStatus, ProcessStatus


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;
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
    pod_id TEXT NOT NULL,
    shared INTEGER NOT NULL DEFAULT 0,
    reserved_at TEXT NOT NULL,
    PRIMARY KEY (gpu_uuid, pod_id),
    FOREIGN KEY (pod_id) REFERENCES pods(id) ON DELETE CASCADE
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

CREATE INDEX IF NOT EXISTS idx_processes_pod_id ON processes(pod_id);
CREATE INDEX IF NOT EXISTS idx_pods_status ON pods(status);
CREATE INDEX IF NOT EXISTS idx_gpu_res_pod_id ON gpu_reservations(pod_id);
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
    """Thread-safe SQLite store for pods, GPU reservations, processes, templates, volumes, secrets, and registries."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(db_path),
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)
            self._migrate_if_needed()

    def _migrate_if_needed(self) -> None:
        cur = self._conn.cursor()
        # 1. Add missing Step 2 columns to existing pods table
        pod_cols = {r["name"] for r in cur.execute("PRAGMA table_info(pods)").fetchall()}
        for col_name, col_def in _POD_MIGRATION_COLUMNS:
            if col_name not in pod_cols:
                cur.execute(f"ALTER TABLE pods ADD COLUMN {col_name} {col_def}")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_pods_queued_at ON pods(queued_at)")

        # 2. Migrate Step 1 gpu_reservations (PK gpu_uuid) -> composite PK (gpu_uuid, pod_id) with shared
        res_cols = {
            r["name"] for r in cur.execute("PRAGMA table_info(gpu_reservations)").fetchall()
        }
        if "shared" not in res_cols:
            cur.execute("BEGIN IMMEDIATE")
            try:
                cur.execute("ALTER TABLE gpu_reservations RENAME TO gpu_reservations_v1")
                cur.execute(
                    """
                    CREATE TABLE gpu_reservations (
                        gpu_uuid TEXT NOT NULL,
                        pod_id TEXT NOT NULL,
                        shared INTEGER NOT NULL DEFAULT 0,
                        reserved_at TEXT NOT NULL,
                        PRIMARY KEY (gpu_uuid, pod_id),
                        FOREIGN KEY (pod_id) REFERENCES pods(id) ON DELETE CASCADE
                    )
                    """
                )
                cur.execute(
                    """
                    INSERT INTO gpu_reservations (gpu_uuid, pod_id, shared, reserved_at)
                    SELECT gpu_uuid, pod_id, 0, reserved_at FROM gpu_reservations_v1
                    """
                )
                cur.execute("DROP TABLE gpu_reservations_v1")
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS idx_gpu_res_pod_id ON gpu_reservations(pod_id)"
                )
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def close(self) -> None:
        with self._lock:
            self._conn.close()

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
    # GPU reservation helpers
    # ------------------------------------------------------------------

    def get_gpu_allocations(self) -> dict[str, list[tuple[str, bool]]]:
        """Return mapping {gpu_uuid: [(pod_id, is_shared), ...]}."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT gpu_uuid, pod_id, shared FROM gpu_reservations ORDER BY reserved_at ASC"
            ).fetchall()
            out: dict[str, list[tuple[str, bool]]] = {}
            for row in rows:
                out.setdefault(row["gpu_uuid"], []).append(
                    (row["pod_id"], bool(row["shared"]))
                )
            return out

    def get_reserved_gpus(self) -> dict[str, str]:
        """Backwards-compatible mapping {gpu_uuid: first_pod_id}."""
        allocs = self.get_gpu_allocations()
        return {uid: entries[0][0] for uid, entries in allocs.items() if entries}

    @staticmethod
    def _select_gpus(
        *,
        cur: sqlite3.Cursor,
        gpu_count: int,
        gpu_shared: bool,
        requested_gpu_ids: list[str] | None,
        available_gpu_uuids: list[str],
        exclude_pod_id: str | None = None,
        preferred_gpu_ids: list[str] | None = None,
    ) -> tuple[list[str] | None, str | None]:
        """Try to select `gpu_count` GPUs obeying exclusive/shared rules.

        Returns (assigned_uuids, conflict_reason). If cannot satisfy, returns (None, reason).
        """
        if gpu_count == 0:
            return [], None

        if exclude_pod_id:
            rows = cur.execute(
                "SELECT gpu_uuid, pod_id, shared FROM gpu_reservations WHERE pod_id != ?",
                (exclude_pod_id,),
            ).fetchall()
        else:
            rows = cur.execute(
                "SELECT gpu_uuid, pod_id, shared FROM gpu_reservations"
            ).fetchall()

        by_gpu: dict[str, list[tuple[str, bool]]] = {}
        for r in rows:
            by_gpu.setdefault(r["gpu_uuid"], []).append((r["pod_id"], bool(r["shared"])))

        def _is_eligible(uid: str) -> tuple[bool, str | None]:
            if uid not in available_gpu_uuids:
                return False, f"GPU UUID {uid!r} not found on host"
            existing = by_gpu.get(uid, [])
            if not existing:
                return True, None
            if not gpu_shared:
                return (
                    False,
                    f"GPU {uid!r} is already allocated to pod(s) {[p for p, _ in existing]}",
                )
            # Shared request: allowed only if NO existing holder is exclusive
            excl = [p for p, sh in existing if not sh]
            if excl:
                return (
                    False,
                    f"GPU {uid!r} is exclusively allocated to pod {excl[0]}",
                )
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

        # Check preferred GPUs first (e.g. restarting an existing stopped container)
        if preferred_gpu_ids and len(preferred_gpu_ids) == gpu_count:
            if all(_is_eligible(u)[0] for u in preferred_gpu_ids):
                return list(preferred_gpu_ids), None

        # Score eligible GPUs: prefer completely free GPUs first, then fewest shared pods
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
        env: dict[str, str],
        ports_spec: list[str],
        enable_ssh: bool = False,
        ssh_public_key: str | None = None,
        enable_jupyter: bool = False,
        jupyter_token: str | None = None,
        auto_stop_minutes: int | None = None,
        volumes_json: str = "[]",
        secret_names: list[str] | None = None,
        registry_id: str | None = None,
        template_id: str | None = None,
        warnings: list[str] | None = None,
        request_key: str | None = None,
        request_fingerprint: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Atomically check idempotency key, reserve GPUs (or enqueue if busy), and insert pod row.

        Returns (pod_row_dict, is_new).
        """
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
                # If requested GPU UUID doesn't even exist on host, fail immediately even with queueIfBusy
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
                    enable_ssh, ssh_public_key, enable_jupyter, jupyter_token,
                    auto_stop_minutes, volumes_json, secret_names_json, registry_id, template_id,
                    pull_progress_json, warnings_json, request_key, request_fingerprint,
                    created_at, updated_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '[]',
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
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
                    json.dumps(env),
                    json.dumps(ports_spec),
                    1 if enable_ssh else 0,
                    ssh_public_key,
                    1 if enable_jupyter else 0,
                    jupyter_token,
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
                        "INSERT INTO gpu_reservations (gpu_uuid, pod_id, shared, reserved_at) VALUES (?, ?, ?, ?)",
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
    ) -> tuple[list[str], bool]:
        """Atomically reserve GPUs for an existing stopped pod being started (or enqueue if busy).

        Returns (assigned_uuids, was_queued).
        """
        now = utc_now_iso()
        with self.transaction() as cur:
            row = cur.execute("SELECT * FROM pods WHERE id = ?", (pod_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"Pod {pod_id!r} not found")

            prev_ids: list[str] = json.loads(row["assigned_gpu_ids_json"] or "[]")
            assigned, reason = self._select_gpus(
                cur=cur,
                gpu_count=gpu_count,
                gpu_shared=gpu_shared,
                requested_gpu_ids=preferred_gpu_ids,
                available_gpu_uuids=available_gpu_uuids,
                exclude_pod_id=pod_id,
                preferred_gpu_ids=prev_ids if not preferred_gpu_ids else None,
            )

            if assigned is None:
                if not queue_if_busy or gpu_count > len(available_gpu_uuids):
                    raise InsufficientResourcesError(
                        reason or f"Cannot start pod {pod_id!r}: insufficient GPU capacity"
                    )
                cur.execute("DELETE FROM gpu_reservations WHERE pod_id = ?", (pod_id,))
                cur.execute(
                    """
                    UPDATE pods
                    SET status = ?, queued_at = ?, gpu_shared = ?, error = NULL, updated_at = ?
                    WHERE id = ?
                    """,
                    (PodStatus.QUEUED.value, now, 1 if gpu_shared else 0, now, pod_id),
                )
                return [], True

            cur.execute("DELETE FROM gpu_reservations WHERE pod_id = ?", (pod_id,))
            for uid in assigned:
                cur.execute(
                    "INSERT INTO gpu_reservations (gpu_uuid, pod_id, shared, reserved_at) VALUES (?, ?, ?, ?)",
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
        """FIFO scan of QUEUED pods; atomically reserves GPUs for any pod that now fits."""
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
                req_ids: list[str] = json.loads(row["assigned_gpu_ids_json"] or "[]")
                assigned, _reason = self._select_gpus(
                    cur=cur,
                    gpu_count=gpu_count,
                    gpu_shared=gpu_shared,
                    requested_gpu_ids=req_ids if (req_ids and not row["container_id"]) else None,
                    available_gpu_uuids=available_gpu_uuids,
                    exclude_pod_id=pid,
                    preferred_gpu_ids=req_ids if row["container_id"] else None,
                )
                if assigned is None:
                    # Strict FIFO: if an exclusive pod is head-of-line, don't starve it unless shared fits
                    if not gpu_shared:
                        break
                    continue

                for uid in assigned:
                    cur.execute(
                        "INSERT INTO gpu_reservations (gpu_uuid, pod_id, shared, reserved_at) VALUES (?, ?, ?, ?)",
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
        """Return 1-based FIFO queue position for all QUEUED pods."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id FROM pods WHERE status = ? ORDER BY queued_at ASC, created_at ASC",
                (PodStatus.QUEUED.value,),
            ).fetchall()
            return {r["id"]: idx + 1 for idx, r in enumerate(rows)}

    def release_gpus_for_pod(self, pod_id: str) -> list[str]:
        """Release all GPU reservations held by pod_id. Returns released UUIDs."""
        with self.transaction() as cur:
            rows = cur.execute(
                "SELECT gpu_uuid FROM gpu_reservations WHERE pod_id = ?", (pod_id,)
            ).fetchall()
            released = [r["gpu_uuid"] for r in rows]
            if released:
                cur.execute("DELETE FROM gpu_reservations WHERE pod_id = ?", (pod_id,))
            return released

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
            cur.execute("DELETE FROM gpu_reservations WHERE pod_id = ?", (pod_id,))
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
    # Templates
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
        env: dict[str, str],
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
            existing = cur.execute(
                "SELECT id FROM templates WHERE name = ?", (name,)
            ).fetchone()
            if existing is not None:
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
                    json.dumps(env),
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
            row = cur.execute("SELECT * FROM templates WHERE id = ?", (template_id,)).fetchone()
            return dict(row)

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
            rows = self._conn.execute("SELECT * FROM templates ORDER BY name ASC").fetchall()
            return [dict(r) for r in rows]

    def delete_template(self, identifier: str) -> dict[str, Any]:
        row = self.get_template(identifier)
        with self.transaction() as cur:
            cur.execute("DELETE FROM templates WHERE id = ?", (row["id"],))
        return row

    # ------------------------------------------------------------------
    # Shared Volumes
    # ------------------------------------------------------------------

    def create_volume(
        self,
        *,
        volume_id: str,
        name: str,
        description: str | None,
        host_path: str,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.transaction() as cur:
            existing = cur.execute("SELECT id FROM volumes WHERE name = ?", (name,)).fetchone()
            if existing is not None:
                raise ConflictError(f"Volume named {name!r} already exists")
            cur.execute(
                """
                INSERT INTO volumes (id, name, description, host_path, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (volume_id, name, description, host_path, now, now),
            )
            row = cur.execute("SELECT * FROM volumes WHERE id = ?", (volume_id,)).fetchone()
            return dict(row)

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
            rows = self._conn.execute("SELECT * FROM volumes ORDER BY name ASC").fetchall()
            return [dict(r) for r in rows]

    def pods_referencing_volume(self, volume_id: str) -> list[str]:
        with self._lock:
            rows = self._conn.execute("SELECT id, volumes_json FROM pods").fetchall()
            pod_ids: list[str] = []
            for r in rows:
                vols = json.loads(r["volumes_json"] or "[]")
                if any(v.get("volumeId") == volume_id for v in vols):
                    pod_ids.append(r["id"])
            return pod_ids

    def delete_volume_record(self, volume_id: str) -> None:
        with self.transaction() as cur:
            cur.execute("DELETE FROM volumes WHERE id = ?", (volume_id,))

    # ------------------------------------------------------------------
    # Secrets (encrypted at rest)
    # ------------------------------------------------------------------

    def upsert_secret(
        self, *, name: str, encrypted_value: str, description: str | None
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.transaction() as cur:
            existing = cur.execute("SELECT * FROM secrets WHERE name = ?", (name,)).fetchone()
            if existing is not None:
                cur.execute(
                    """
                    UPDATE secrets
                    SET encrypted_value = ?, description = COALESCE(?, description), updated_at = ?
                    WHERE name = ?
                    """,
                    (encrypted_value, description, now, name),
                )
            else:
                cur.execute(
                    """
                    INSERT INTO secrets (name, encrypted_value, description, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (name, encrypted_value, description, now, now),
                )
            row = cur.execute("SELECT * FROM secrets WHERE name = ?", (name,)).fetchone()
            return dict(row)

    def get_secret(self, name: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM secrets WHERE name = ?", (name,)).fetchone()
            if row is None:
                raise NotFoundError(f"Secret {name!r} not found")
            return dict(row)

    def list_secrets(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT name, description, created_at, updated_at FROM secrets ORDER BY name ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_secret(self, name: str) -> None:
        with self.transaction() as cur:
            cur.execute("DELETE FROM secrets WHERE name = ?", (name,))

    # ------------------------------------------------------------------
    # Private Container Registries (credentials encrypted at rest)
    # ------------------------------------------------------------------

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
            existing = cur.execute("SELECT id FROM registries WHERE name = ?", (name,)).fetchone()
            if existing is not None:
                raise ConflictError(f"Registry named {name!r} already exists")
            cur.execute(
                """
                INSERT INTO registries (id, name, server, username, encrypted_password, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (registry_id, name, server, username, encrypted_password, now, now),
            )
            row = cur.execute("SELECT * FROM registries WHERE id = ?", (registry_id,)).fetchone()
            return dict(row)

    def get_registry(self, identifier: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM registries WHERE id = ? OR name = ?", (identifier, identifier)
            ).fetchone()
            if row is None:
                raise NotFoundError(f"Registry {identifier!r} not found")
            return dict(row)

    def find_registry_for_image(self, image: str) -> dict[str, Any] | None:
        """Auto-match a stored registry if the image has an explicit registry hostname."""
        first_part = image.split("/", 1)[0] if "/" in image else ""
        if not first_part or ("." not in first_part and ":" not in first_part and first_part != "localhost"):
            server = "docker.io"
        else:
            server = first_part
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM registries WHERE server = ? ORDER BY created_at ASC", (server,)
            ).fetchall()
            return dict(rows[0]) if len(rows) == 1 else None

    def list_registries(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, name, server, username, created_at, updated_at FROM registries ORDER BY name ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_registry(self, identifier: str) -> dict[str, Any]:
        row = self.get_registry(identifier)
        with self.transaction() as cur:
            cur.execute("DELETE FROM registries WHERE id = ?", (row["id"],))
        return row
