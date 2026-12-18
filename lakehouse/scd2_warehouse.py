"""SQLite Slowly Changing Dimension Type 2 (SCD2) warehouse ETL and integrity auditor.

Uses half-open validity intervals ``[valid_from, valid_to)`` with open-ended
sentinel ``9999-12-31``. Supports insert, close+open update, hash-based no-op,
idempotent replay of the latest unchanged batch, optional full-snapshot delete
closure, point-in-time ``as_of_date`` lookup, and SQL integrity verification.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Sequence

OPEN_END_DATE = "9999-12-31"
TRACKED_FIELDS = ("truck_id", "status", "hub_city", "cargo_weight_kg", "route_id")


@dataclass(frozen=True)
class ShipmentSnapshot:
    """Daily business snapshot row for a logistics shipment dimension."""

    shipment_id: str
    truck_id: str
    status: str
    hub_city: str
    cargo_weight_kg: float
    route_id: str


@dataclass(frozen=True)
class BatchResult:
    """Counts of SCD2 transitions applied for a single batch date."""

    batch_date: str
    inserted: int
    closed: int
    opened: int
    unchanged: int
    deleted_closed: int


@dataclass(frozen=True)
class AuditReport:
    """Automated SQL integrity audit outcome for ``dim_shipment_scd2``."""

    is_valid: bool
    total_rows: int
    current_rows: int
    distinct_keys: int
    multiple_current_keys: int
    invalid_intervals: int
    open_flag_mismatches: int
    overlapping_intervals: int
    history_gaps: int


def _validate_iso_date(value: str) -> str:
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Expected ISO date YYYY-MM-DD, got {value!r}") from exc
    return parsed.isoformat()


def compute_row_hash(record: ShipmentSnapshot) -> str:
    """Compute canonical SHA-256 hash over tracked SCD2 attributes."""
    payload = {
        "truck_id": record.truck_id,
        "status": record.status,
        "hub_city": record.hub_city,
        "cargo_weight_kg": round(float(record.cargo_weight_kg), 3),
        "route_id": record.route_id,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


class SCD2Warehouse:
    """SQLite-backed SCD2 dimension engine for shipment status history."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self.conn:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dim_shipment_scd2 (
                    sk INTEGER PRIMARY KEY AUTOINCREMENT,
                    shipment_id TEXT NOT NULL,
                    truck_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    hub_city TEXT NOT NULL,
                    cargo_weight_kg REAL NOT NULL,
                    route_id TEXT NOT NULL,
                    row_hash TEXT NOT NULL,
                    valid_from TEXT NOT NULL,
                    valid_to TEXT NOT NULL,
                    is_current INTEGER NOT NULL CHECK (is_current IN (0, 1)),
                    created_at_batch TEXT NOT NULL,
                    updated_at_batch TEXT NOT NULL,
                    CHECK (valid_from < valid_to)
                )
                """
            )
            self.conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_dim_shipment_lookup
                ON dim_shipment_scd2 (shipment_id, valid_from, valid_to)
                """
            )
            self.conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_dim_shipment_single_current
                ON dim_shipment_scd2 (shipment_id)
                WHERE is_current = 1
                """
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scd2_batch_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_date TEXT NOT NULL,
                    inserted INTEGER NOT NULL,
                    closed INTEGER NOT NULL,
                    opened INTEGER NOT NULL,
                    unchanged INTEGER NOT NULL,
                    deleted_closed INTEGER NOT NULL
                )
                """
            )

    def apply_snapshot_batch(
        self,
        batch_date: str,
        records: Sequence[ShipmentSnapshot],
        track_deletes: bool = False,
    ) -> BatchResult:
        """Apply one daily shipment snapshot atomically using SCD2 semantics."""
        bdate = _validate_iso_date(batch_date)
        if bdate >= OPEN_END_DATE:
            raise ValueError(f"batch_date must be earlier than OPEN_END_DATE ({OPEN_END_DATE})")

        incoming: dict[str, ShipmentSnapshot] = {}
        for rec in records:
            if rec.shipment_id in incoming:
                raise ValueError(f"Duplicate shipment_id {rec.shipment_id!r} in batch {bdate}")
            incoming[rec.shipment_id] = rec

        max_row = self.conn.execute("SELECT MAX(valid_from) AS max_vf FROM dim_shipment_scd2").fetchone()
        max_valid_from = max_row["max_vf"] if max_row else None
        if max_valid_from is not None and bdate < max_valid_from:
            raise ValueError(
                f"Out-of-order batch_date {bdate} < existing max valid_from {max_valid_from}"
            )

        inserted = 0
        closed = 0
        opened = 0
        unchanged = 0
        deleted_closed = 0

        with self.conn:
            current_rows = self.conn.execute(
                "SELECT * FROM dim_shipment_scd2 WHERE is_current = 1"
            ).fetchall()
            current_by_key = {row["shipment_id"]: row for row in current_rows}

            for shipment_id in sorted(incoming):
                rec = incoming[shipment_id]
                new_hash = compute_row_hash(rec)
                cur = current_by_key.get(shipment_id)

                if cur is None:
                    self._insert_version(rec, new_hash, bdate)
                    inserted += 1
                elif cur["row_hash"] == new_hash:
                    unchanged += 1
                else:
                    if cur["valid_from"] == bdate:
                        raise ValueError(
                            f"Conflicting same-day update for {shipment_id!r} on {bdate}; "
                            "use a later batch_date to preserve non-empty [valid_from, valid_to) intervals"
                        )
                    self.conn.execute(
                        """
                        UPDATE dim_shipment_scd2
                        SET valid_to = ?, is_current = 0, updated_at_batch = ?
                        WHERE sk = ?
                        """,
                        (bdate, bdate, cur["sk"]),
                    )
                    closed += 1
                    self._insert_version(rec, new_hash, bdate)
                    opened += 1

            if track_deletes:
                for shipment_id, cur in sorted(current_by_key.items()):
                    if shipment_id not in incoming:
                        if cur["valid_from"] == bdate:
                            raise ValueError(
                                f"Cannot close {shipment_id!r} on its creation date {bdate}"
                            )
                        self.conn.execute(
                            """
                            UPDATE dim_shipment_scd2
                            SET valid_to = ?, is_current = 0, updated_at_batch = ?
                            WHERE sk = ?
                            """,
                            (bdate, bdate, cur["sk"]),
                        )
                        deleted_closed += 1

            self.conn.execute(
                """
                INSERT INTO scd2_batch_log (
                    batch_date, inserted, closed, opened, unchanged, deleted_closed
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (bdate, inserted, closed, opened, unchanged, deleted_closed),
            )

        return BatchResult(
            batch_date=bdate,
            inserted=inserted,
            closed=closed,
            opened=opened,
            unchanged=unchanged,
            deleted_closed=deleted_closed,
        )

    def _insert_version(self, rec: ShipmentSnapshot, row_hash: str, batch_date: str) -> None:
        self.conn.execute(
            """
            INSERT INTO dim_shipment_scd2 (
                shipment_id, truck_id, status, hub_city, cargo_weight_kg, route_id,
                row_hash, valid_from, valid_to, is_current, created_at_batch, updated_at_batch
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
            """,
            (
                rec.shipment_id,
                rec.truck_id,
                rec.status,
                rec.hub_city,
                round(float(rec.cargo_weight_kg), 3),
                rec.route_id,
                row_hash,
                batch_date,
                OPEN_END_DATE,
                batch_date,
                batch_date,
            ),
        )

    def lookup_as_of(self, as_of_date: str, shipment_id: str | None = None) -> list[dict]:
        """Point-in-time historical lookup using half-open ``valid_from <= as_of_date < valid_to``."""
        target = _validate_iso_date(as_of_date)
        if shipment_id is None:
            rows = self.conn.execute(
                """
                SELECT * FROM dim_shipment_scd2
                WHERE valid_from <= ? AND ? < valid_to
                ORDER BY shipment_id
                """,
                (target, target),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT * FROM dim_shipment_scd2
                WHERE shipment_id = ? AND valid_from <= ? AND ? < valid_to
                ORDER BY valid_from, sk
                """,
                (shipment_id, target, target),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_history(self, shipment_id: str) -> list[dict]:
        """Return full chronological version timeline for one business key."""
        rows = self.conn.execute(
            """
            SELECT * FROM dim_shipment_scd2
            WHERE shipment_id = ?
            ORDER BY valid_from, sk
            """,
            (shipment_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def audit_integrity(self) -> AuditReport:
        """Audit SCD2 invariants across all rows in ``dim_shipment_scd2``."""
        stats = self.conn.execute(
            """
            SELECT
                COUNT(*) AS total_rows,
                COALESCE(SUM(is_current), 0) AS current_rows,
                COUNT(DISTINCT shipment_id) AS distinct_keys
            FROM dim_shipment_scd2
            """
        ).fetchone()

        multiple_current = self.conn.execute(
            """
            SELECT COUNT(*) AS cnt FROM (
                SELECT shipment_id FROM dim_shipment_scd2
                WHERE is_current = 1
                GROUP BY shipment_id
                HAVING COUNT(*) > 1
            )
            """
        ).fetchone()["cnt"]

        invalid_intervals = self.conn.execute(
            "SELECT COUNT(*) AS cnt FROM dim_shipment_scd2 WHERE valid_from >= valid_to"
        ).fetchone()["cnt"]

        open_flag_mismatches = self.conn.execute(
            """
            SELECT COUNT(*) AS cnt FROM dim_shipment_scd2
            WHERE (is_current = 1 AND valid_to != ?)
               OR (is_current = 0 AND valid_to = ?)
            """,
            (OPEN_END_DATE, OPEN_END_DATE),
        ).fetchone()["cnt"]

        overlapping_intervals = self.conn.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM dim_shipment_scd2 a
            JOIN dim_shipment_scd2 b
              ON a.shipment_id = b.shipment_id
             AND a.sk < b.sk
             AND a.valid_from < b.valid_to
             AND b.valid_from < a.valid_to
            """
        ).fetchone()["cnt"]

        # Detect gaps between adjacent versions of the same key (informational when deletes exist)
        all_versions = self.conn.execute(
            "SELECT shipment_id, valid_from, valid_to FROM dim_shipment_scd2 ORDER BY shipment_id, valid_from, sk"
        ).fetchall()
        gaps = 0
        prev_key: str | None = None
        prev_to: str | None = None
        for row in all_versions:
            if row["shipment_id"] == prev_key and prev_to is not None and prev_to < row["valid_from"]:
                gaps += 1
            prev_key = row["shipment_id"]
            prev_to = row["valid_to"]

        is_valid = (
            multiple_current == 0
            and invalid_intervals == 0
            and open_flag_mismatches == 0
            and overlapping_intervals == 0
        )
        return AuditReport(
            is_valid=is_valid,
            total_rows=int(stats["total_rows"]),
            current_rows=int(stats["current_rows"]),
            distinct_keys=int(stats["distinct_keys"]),
            multiple_current_keys=int(multiple_current),
            invalid_intervals=int(invalid_intervals),
            open_flag_mismatches=int(open_flag_mismatches),
            overlapping_intervals=int(overlapping_intervals),
            history_gaps=int(gaps),
        )

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "SCD2Warehouse":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def build_sample_batches() -> list[tuple[str, list[ShipmentSnapshot], bool]]:
    """Return 5 deterministic daily batches covering insert, no-op, update, and delete-close."""
    day1 = [
        ShipmentSnapshot("SHP-1001", "TRUCK-001", "CREATED", "武汉", 1200.0, "R-WH-SH"),
        ShipmentSnapshot("SHP-1002", "TRUCK-002", "CREATED", "上海", 850.5, "R-SH-NJ"),
        ShipmentSnapshot("SHP-1003", "TRUCK-003", "IN_TRANSIT", "北京", 2100.0, "R-BJ-TJ"),
        ShipmentSnapshot("SHP-1004", "TRUCK-004", "IN_TRANSIT", "深圳", 640.0, "R-SZ-GZ"),
    ]
    day2 = [
        ShipmentSnapshot("SHP-1001", "TRUCK-001", "IN_TRANSIT", "合肥", 1200.0, "R-WH-SH"),  # updated
        ShipmentSnapshot("SHP-1002", "TRUCK-002", "CREATED", "上海", 850.5, "R-SH-NJ"),  # unchanged
        ShipmentSnapshot("SHP-1003", "TRUCK-003", "DELAYED", "廊坊", 2100.0, "R-BJ-TJ"),  # updated
        ShipmentSnapshot("SHP-1004", "TRUCK-004", "IN_TRANSIT", "深圳", 640.0, "R-SZ-GZ"),  # unchanged
        ShipmentSnapshot("SHP-1005", "TRUCK-005", "CREATED", "杭州", 980.0, "R-HZ-NB"),  # inserted
    ]
    day3 = [
        ShipmentSnapshot("SHP-1001", "TRUCK-001", "DELIVERED", "上海", 1200.0, "R-WH-SH"),  # updated
        ShipmentSnapshot("SHP-1002", "TRUCK-002", "IN_TRANSIT", "无锡", 865.0, "R-SH-NJ"),  # updated
        ShipmentSnapshot("SHP-1003", "TRUCK-003", "IN_TRANSIT", "天津", 2100.0, "R-BJ-TJ"),  # updated
        ShipmentSnapshot("SHP-1004", "TRUCK-004", "DELIVERED", "广州", 640.0, "R-SZ-GZ"),  # updated
        ShipmentSnapshot("SHP-1005", "TRUCK-005", "IN_TRANSIT", "绍兴", 980.0, "R-HZ-NB"),  # updated
        ShipmentSnapshot("SHP-1006", "TRUCK-006", "CREATED", "成都", 1500.0, "R-CD-CQ"),  # inserted
    ]
    day4 = [
        ShipmentSnapshot("SHP-1001", "TRUCK-001", "DELIVERED", "上海", 1200.0, "R-WH-SH"),  # no-op
        ShipmentSnapshot("SHP-1002", "TRUCK-002", "DELIVERED", "南京", 865.0, "R-SH-NJ"),  # updated
        ShipmentSnapshot("SHP-1003", "TRUCK-003", "DELIVERED", "天津", 2100.0, "R-BJ-TJ"),  # updated
        ShipmentSnapshot("SHP-1004", "TRUCK-004", "DELIVERED", "广州", 640.0, "R-SZ-GZ"),  # no-op
        ShipmentSnapshot("SHP-1005", "TRUCK-005", "IN_TRANSIT", "宁波", 980.0, "R-HZ-NB"),  # updated
        # SHP-1006 intentionally omitted with track_deletes=True to demonstrate cancellation/close
    ]
    day5 = [
        ShipmentSnapshot("SHP-1001", "TRUCK-001", "DELIVERED", "上海", 1200.0, "R-WH-SH"),
        ShipmentSnapshot("SHP-1002", "TRUCK-002", "DELIVERED", "南京", 865.0, "R-SH-NJ"),
        ShipmentSnapshot("SHP-1003", "TRUCK-003", "DELIVERED", "天津", 2100.0, "R-BJ-TJ"),
        ShipmentSnapshot("SHP-1004", "TRUCK-004", "DELIVERED", "广州", 640.0, "R-SZ-GZ"),
        ShipmentSnapshot("SHP-1005", "TRUCK-005", "DELIVERED", "宁波", 980.0, "R-HZ-NB"),
    ]
    return [
        ("2026-12-01", day1, False),
        ("2026-12-02", day2, False),
        ("2026-12-03", day3, False),
        ("2026-12-04", day4, True),
        ("2026-12-05", day5, False),
    ]


def run_scd2_demo(db_path: str | Path = ":memory:", as_of_date: str = "2026-12-02") -> dict:
    """Load sample batches, run integrity audit, and return transition + lookup summary."""
    with SCD2Warehouse(db_path) as wh:
        batch_results = [
            asdict(wh.apply_snapshot_batch(bdate, records, track_deletes=track_del))
            for bdate, records, track_del in build_sample_batches()
        ]
        audit = wh.audit_integrity()
        as_of_rows = wh.lookup_as_of(as_of_date)
        shp1001_history = wh.get_history("SHP-1001")
        shp1006_day3 = wh.lookup_as_of("2026-12-03", shipment_id="SHP-1006")
        shp1006_day4 = wh.lookup_as_of("2026-12-04", shipment_id="SHP-1006")

    return {
        "batches": batch_results,
        "audit": asdict(audit),
        "as_of_date": as_of_date,
        "as_of_count": len(as_of_rows),
        "as_of_sample": [
            {
                "shipment_id": r["shipment_id"],
                "status": r["status"],
                "hub_city": r["hub_city"],
                "valid_from": r["valid_from"],
                "valid_to": r["valid_to"],
            }
            for r in as_of_rows
        ],
        "shp1001_versions": len(shp1001_history),
        "shp1006_visible_on_day3": len(shp1006_day3) == 1,
        "shp1006_visible_on_day4": len(shp1006_day4) == 1,
    }
