"""SQLite state store with transactional GPU reservations and idempotency."""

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
    assigned_gpu_ids_json TEXT NOT NULL DEFAULT '[]',
    gpu_healthy INTEGER,
    gpu_health_detail TEXT,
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
    gpu_uuid TEXT PRIMARY KEY,
    pod_id TEXT NOT NULL,
    reserved_at TEXT NOT NULL,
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

CREATE INDEX IF NOT EXISTS idx_processes_pod_id ON processes(pod_id);
CREATE INDEX IF NOT EXISTS idx_pods_status ON pods(status);
"""


class StateDB:
    """Thread-safe SQLite store for pods, GPU reservations, and processes."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(db_path),
            check_same_thread=False,
            isolation_level=None,  # Explicit transactions
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)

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
    # Pods & GPU reservations
    # ------------------------------------------------------------------

    def get_reserved_gpus(self) -> dict[str, str]:
        """Return mapping {gpu_uuid: pod_id}."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT gpu_uuid, pod_id FROM gpu_reservations"
            ).fetchall()
            return {row["gpu_uuid"]: row["pod_id"] for row in rows}

    def create_pod_with_reservation(
        self,
        *,
        pod_id: str,
        name: str,
        image: str,
        gpu_count: int,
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
        warnings: list[str],
        request_key: str | None,
        request_fingerprint: str | None,
    ) -> tuple[dict[str, Any], bool]:
        """Atomically check idempotency key, reserve GPUs, and insert pod row.

        Returns (pod_row_dict, is_new).
        """
        now = utc_now_iso()
        with self.transaction() as cur:
            # 1. Check idempotency key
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

            # 2. Check existing reservations and allocate GPUs
            reserved_rows = cur.execute(
                "SELECT gpu_uuid, pod_id FROM gpu_reservations"
            ).fetchall()
            reserved = {r["gpu_uuid"]: r["pod_id"] for r in reserved_rows}

            assigned: list[str] = []
            if gpu_count > 0:
                if requested_gpu_ids:
                    if len(requested_gpu_ids) != gpu_count:
                        raise ConflictError(
                            f"gpuIds count ({len(requested_gpu_ids)}) does not match gpuCount ({gpu_count})"
                        )
                    for uid in requested_gpu_ids:
                        if uid not in available_gpu_uuids:
                            raise InsufficientResourcesError(
                                f"Requested GPU UUID {uid!r} not found on host",
                                details={"availableGpuIds": available_gpu_uuids},
                            )
                        if uid in reserved:
                            raise InsufficientResourcesError(
                                f"Requested GPU {uid!r} is already allocated to pod {reserved[uid]}",
                                details={"gpuUuid": uid, "allocatedPodId": reserved[uid]},
                            )
                    assigned = list(requested_gpu_ids)
                else:
                    free_uuids = [u for u in available_gpu_uuids if u not in reserved]
                    if len(free_uuids) < gpu_count:
                        raise InsufficientResourcesError(
                            f"Requested {gpu_count} GPU(s), but only {len(free_uuids)} free "
                            f"(total {len(available_gpu_uuids)}).",
                            details={
                                "requested": gpu_count,
                                "free": len(free_uuids),
                                "total": len(available_gpu_uuids),
                                "reservations": reserved,
                            },
                        )
                    assigned = free_uuids[:gpu_count]

            # 3. Insert pod row
            cur.execute(
                """
                INSERT INTO pods (
                    id, name, image, status, gpu_count, assigned_gpu_ids_json,
                    workdir, workspace_path, shm_size_mb, memory_limit_mb, cpu_count,
                    keep_alive, command_json, env_json, ports_spec_json, ports_bound_json,
                    pull_progress_json, warnings_json, request_key, request_fingerprint,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '[]', ?, ?, ?, ?, ?, ?)
                """,
                (
                    pod_id,
                    name,
                    image,
                    PodStatus.PROVISIONING.value,
                    gpu_count,
                    json.dumps(assigned),
                    workdir,
                    workspace_path,
                    shm_size_mb,
                    memory_limit_mb,
                    cpu_count,
                    1 if keep_alive else 0,
                    json.dumps(command) if command is not None else None,
                    json.dumps(env),
                    json.dumps(ports_spec),
                    json.dumps({"status": "pending", "message": "Queued for provisioning"}),
                    json.dumps(warnings),
                    request_key,
                    request_fingerprint,
                    now,
                    now,
                ),
            )

            # 4. Insert GPU reservations
            for uid in assigned:
                cur.execute(
                    "INSERT INTO gpu_reservations (gpu_uuid, pod_id, reserved_at) VALUES (?, ?, ?)",
                    (uid, pod_id, now),
                )

            row = cur.execute("SELECT * FROM pods WHERE id = ?", (pod_id,)).fetchone()
            return dict(row), True

    def reserve_gpus_for_existing_pod(
        self,
        *,
        pod_id: str,
        gpu_count: int,
        preferred_gpu_ids: list[str] | None,
        available_gpu_uuids: list[str],
    ) -> list[str]:
        """Atomically reserve GPUs for an existing stopped pod being started."""
        now = utc_now_iso()
        with self.transaction() as cur:
            row = cur.execute("SELECT * FROM pods WHERE id = ?", (pod_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"Pod {pod_id!r} not found")

            if gpu_count == 0:
                cur.execute("DELETE FROM gpu_reservations WHERE pod_id = ?", (pod_id,))
                cur.execute(
                    "UPDATE pods SET assigned_gpu_ids_json = '[]', updated_at = ? WHERE id = ?",
                    (now, pod_id),
                )
                return []

            reserved_rows = cur.execute(
                "SELECT gpu_uuid, pod_id FROM gpu_reservations WHERE pod_id != ?", (pod_id,)
            ).fetchall()
            reserved_by_others = {r["gpu_uuid"]: r["pod_id"] for r in reserved_rows}

            assigned: list[str] = []
            if preferred_gpu_ids:
                if len(preferred_gpu_ids) != gpu_count:
                    raise ConflictError(
                        f"gpuIds count ({len(preferred_gpu_ids)}) does not match pod gpuCount ({gpu_count})"
                    )
                for uid in preferred_gpu_ids:
                    if uid not in available_gpu_uuids:
                        raise InsufficientResourcesError(
                            f"Requested GPU UUID {uid!r} not found on host"
                        )
                    if uid in reserved_by_others:
                        raise InsufficientResourcesError(
                            f"GPU {uid!r} is currently allocated to pod {reserved_by_others[uid]}"
                        )
                assigned = list(preferred_gpu_ids)
            else:
                # Prefer previously assigned GPUs if free (needed to restart existing container without recreate!)
                prev_ids: list[str] = json.loads(row["assigned_gpu_ids_json"] or "[]")
                if (
                    len(prev_ids) == gpu_count
                    and all(u in available_gpu_uuids and u not in reserved_by_others for u in prev_ids)
                ):
                    assigned = prev_ids
                else:
                    free_uuids = [u for u in available_gpu_uuids if u not in reserved_by_others]
                    if len(free_uuids) < gpu_count:
                        raise InsufficientResourcesError(
                            f"Cannot start pod {pod_id!r}: needs {gpu_count} GPU(s), only {len(free_uuids)} free.",
                            details={"reservations": reserved_by_others},
                        )
                    assigned = free_uuids[:gpu_count]

            cur.execute("DELETE FROM gpu_reservations WHERE pod_id = ?", (pod_id,))
            for uid in assigned:
                cur.execute(
                    "INSERT INTO gpu_reservations (gpu_uuid, pod_id, reserved_at) VALUES (?, ?, ?)",
                    (uid, pod_id, now),
                )
            cur.execute(
                "UPDATE pods SET assigned_gpu_ids_json = ?, status = ?, error = NULL, updated_at = ? WHERE id = ?",
                (json.dumps(assigned), PodStatus.STARTING.value, now, pod_id),
            )
            return assigned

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
        """Mark all RUNNING processes on pod_id as INTERRUPTED. Returns affected IDs."""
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
