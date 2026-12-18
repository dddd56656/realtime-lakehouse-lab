"""Deterministic logistics truck telemetry simulator and sliding-window alert engine.

Runs entirely on Python stdlib + sqlite3 to model the local logic of a streaming
alert pipeline (windowing, multi-sample confirmation, cooldown deduplication,
late-event handling, and idempotent sinks). Latency numbers measure single-process
in-memory detection overhead, not distributed Kafka/Spark end-to-end SLA.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import sqlite3
import time
from typing import Iterable, Sequence


@dataclass(frozen=True)
class TruckEvent:
    """Single GPS + vehicle telemetry ping from a logistics truck."""

    event_id: str
    truck_id: str
    event_time: float  # epoch seconds
    speed_kmh: float
    fuel_pct: float
    corridor_deviation_m: float
    lat: float
    lon: float
    route_id: str


@dataclass(frozen=True)
class AlertRecord:
    """Emitted anomaly alert persisted to SQLite or JSONL."""

    alert_id: str
    truck_id: str
    rule_name: str
    severity: str
    event_time: float
    detected_at_ns: int
    processing_latency_ms: float
    metric_value: float
    threshold: float
    window_size: int
    message: str
    details_json: str


@dataclass(frozen=True)
class DetectorConfig:
    """Thresholds and window parameters for sliding-window anomaly detection."""

    window_seconds: float = 600.0
    max_window_events: int = 30
    low_fuel_threshold_pct: float = 20.0
    low_fuel_critical_pct: float = 10.0
    low_fuel_min_samples: int = 2
    stop_speed_threshold_kmh: float = 3.0
    prolonged_stop_seconds: float = 300.0
    prolonged_stop_min_samples: int = 3
    off_route_threshold_m: float = 500.0
    off_route_critical_m: float = 1000.0
    off_route_min_samples: int = 2
    cooldown_seconds: float = 300.0

    def __post_init__(self) -> None:
        if self.window_seconds < self.prolonged_stop_seconds:
            raise ValueError(
                "window_seconds must be >= prolonged_stop_seconds so a stop fits inside the window"
            )
        if self.max_window_events < max(
            self.low_fuel_min_samples,
            self.prolonged_stop_min_samples,
            self.off_route_min_samples,
        ):
            raise ValueError("max_window_events must be >= all min_samples thresholds")


def generate_truck_telemetry(
    seed: int = 42,
    num_trucks: int = 6,
    steps: int = 60,
    interval_seconds: float = 60.0,
    start_epoch: float = 1764547200.0,  # 2025-12-01T00:00:00Z
) -> list[TruckEvent]:
    """Generate deterministic logistics truck telemetry with realistic anomaly scenarios.

    When num_trucks >= 6, the first six trucks cover distinct test behaviors:
    - TRUCK-001: healthy highway cruise baseline
    - TRUCK-002: sustained fuel drain -> warning -> critical -> refuel
    - TRUCK-003: prolonged unscheduled stop (> 8 minutes)
    - TRUCK-004: sustained off-route corridor deviation (> 500m, escalating > 1000m)
    - TRUCK-005: isolated single-sample sensor glitches (should be suppressed by windowing)
    - TRUCK-006: late-trip low fuel + off-route combined incident
    Additional trucks (if requested) act as normal cruises with small deterministic variance.
    """
    if num_trucks < 1 or steps < 1:
        raise ValueError("num_trucks and steps must be positive integers")

    rng = random.Random(seed)
    routes = [
        ("R-WH-SH", 30.5928, 114.3055),
        ("R-SH-NJ", 31.2304, 121.4737),
        ("R-BJ-TJ", 39.9042, 116.4074),
        ("R-SZ-GZ", 22.5431, 114.0579),
        ("R-HZ-NB", 30.2741, 120.1551),
        ("R-CD-CQ", 30.5728, 104.0668),
    ]

    events: list[TruckEvent] = []
    for step in range(steps):
        ts = start_epoch + step * interval_seconds
        for idx in range(num_trucks):
            truck_id = f"TRUCK-{idx + 1:03d}"
            route_id, base_lat, base_lon = routes[idx % len(routes)]

            speed = 72.0 + rng.uniform(-6.0, 8.0)
            fuel = max(35.0, 88.0 - step * 0.45 + rng.uniform(-0.8, 0.8))
            deviation = abs(rng.gauss(35.0, 20.0))

            if idx == 1:  # TRUCK-002: sustained low fuel with later refuel
                if step < 12:
                    fuel = 42.0 - step * 1.9
                elif step < 26:
                    fuel = max(5.5, 19.0 - (step - 12) * 1.1)
                else:
                    fuel = max(40.0, 92.0 - (step - 26) * 0.4)
            elif idx == 2:  # TRUCK-003: prolonged stop
                if 15 <= step <= 26:
                    speed = rng.uniform(0.0, 1.8)
            elif idx == 3:  # TRUCK-004: sustained off-route detour
                if 20 <= step <= 28:
                    deviation = 680.0 + (step - 20) * 65.0
                elif 42 <= step <= 48:
                    deviation = 1120.0 + rng.uniform(0.0, 90.0)
            elif idx == 4:  # TRUCK-005: isolated single-sample glitches (no sustained anomaly)
                if step == 10:
                    fuel = 11.5
                elif step == 25:
                    deviation = 920.0
                elif step == 40:
                    speed = 0.0
            elif idx == 5:  # TRUCK-006: combined low fuel + off-route later in trip
                if 30 <= step <= 45:
                    fuel = max(8.0, 18.5 - (step - 30) * 0.8)
                if 35 <= step <= 43:
                    deviation = 780.0 + rng.uniform(-20.0, 80.0)

            lat = round(base_lat + step * 0.006 + (deviation / 111_000.0), 6)
            lon = round(base_lon + step * 0.007, 6)
            event_id = f"{truck_id}-{step:05d}"

            events.append(
                TruckEvent(
                    event_id=event_id,
                    truck_id=truck_id,
                    event_time=round(ts, 3),
                    speed_kmh=round(max(0.0, speed), 2),
                    fuel_pct=round(min(100.0, max(0.0, fuel)), 2),
                    corridor_deviation_m=round(max(0.0, deviation), 2),
                    lat=lat,
                    lon=lon,
                    route_id=route_id,
                )
            )
    return events


def _make_alert_id(truck_id: str, rule_name: str, event_time: float) -> str:
    digest = hashlib.sha256(f"{truck_id}|{rule_name}|{event_time:.3f}".encode("utf-8")).hexdigest()
    return f"alr_{digest[:16]}"


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


class SlidingWindowAlertDetector:
    """Stateful per-truck event-time sliding-window anomaly detector with cooldown dedup."""

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.config = config or DetectorConfig()
        self._windows: dict[str, deque[TruckEvent]] = defaultdict(deque)
        self._latest_ts: dict[str, float] = {}
        self._last_alert_ts: dict[tuple[str, str], float] = {}
        self.events_processed: int = 0
        self.late_events_dropped: int = 0
        self.suppressed_duplicates: int = 0
        self.alerts_emitted: int = 0
        self.latencies_ms: list[float] = []

    def process_event(self, event: TruckEvent) -> list[AlertRecord]:
        """Ingest one telemetry event and return zero or more newly triggered alerts."""
        start_ns = time.perf_counter_ns()
        truck_id = event.truck_id
        latest = self._latest_ts.get(truck_id)
        if latest is not None and event.event_time < latest - self.config.window_seconds:
            self.late_events_dropped += 1
            return []

        window = self._windows[truck_id]
        if latest is None or event.event_time >= latest:
            window.append(event)
            self._latest_ts[truck_id] = event.event_time
        else:
            # Slightly out-of-order event within active window: insert sorted by event_time
            items = sorted([*window, event], key=lambda item: item.event_time)
            window.clear()
            window.extend(items)

        cutoff = self._latest_ts[truck_id] - self.config.window_seconds
        while window and window[0].event_time < cutoff:
            window.popleft()
        while len(window) > self.config.max_window_events:
            window.popleft()

        self.events_processed += 1
        candidates = self._evaluate_rules(truck_id, event, list(window))

        emitted: list[AlertRecord] = []
        end_ns = time.perf_counter_ns()
        latency_ms = (end_ns - start_ns) / 1_000_000.0
        self.latencies_ms.append(latency_ms)

        for rule_name, severity, metric_value, threshold, message, details in candidates:
            key = (truck_id, rule_name)
            last_ts = self._last_alert_ts.get(key)
            if last_ts is not None and (event.event_time - last_ts) < self.config.cooldown_seconds:
                self.suppressed_duplicates += 1
                continue
            self._last_alert_ts[key] = event.event_time
            self.alerts_emitted += 1
            emitted.append(
                AlertRecord(
                    alert_id=_make_alert_id(truck_id, rule_name, event.event_time),
                    truck_id=truck_id,
                    rule_name=rule_name,
                    severity=severity,
                    event_time=event.event_time,
                    detected_at_ns=end_ns,
                    processing_latency_ms=round(latency_ms, 4),
                    metric_value=round(metric_value, 3),
                    threshold=round(threshold, 3),
                    window_size=len(window),
                    message=message,
                    details_json=json.dumps(details, ensure_ascii=False, sort_keys=True),
                )
            )
        return emitted

    def _evaluate_rules(
        self, truck_id: str, latest: TruckEvent, window: Sequence[TruckEvent]
    ) -> list[tuple[str, str, float, float, str, dict]]:
        cfg = self.config
        triggers: list[tuple[str, str, float, float, str, dict]] = []

        # Rule 1: low_fuel (recent consecutive samples <= threshold avoids 1-sample glitches)
        fuel_tail = window[-cfg.low_fuel_min_samples :]
        if len(fuel_tail) >= cfg.low_fuel_min_samples and all(
            e.fuel_pct <= cfg.low_fuel_threshold_pct for e in fuel_tail
        ):
            avg_fuel = sum(e.fuel_pct for e in fuel_tail) / len(fuel_tail)
            severity = "critical" if latest.fuel_pct <= cfg.low_fuel_critical_pct else "warning"
            triggers.append(
                (
                    "low_fuel",
                    severity,
                    latest.fuel_pct,
                    cfg.low_fuel_threshold_pct,
                    f"{truck_id} sustained low fuel: {latest.fuel_pct:.1f}% (avg={avg_fuel:.1f}%)",
                    {"avg_fuel_pct": round(avg_fuel, 2), "samples": len(fuel_tail), "route_id": latest.route_id},
                )
            )

        # Rule 2: prolonged_stop (contiguous suffix of low-speed events spanning >= prolonged_stop_seconds)
        stop_suffix: list[TruckEvent] = []
        for ev in reversed(window):
            if ev.speed_kmh <= cfg.stop_speed_threshold_kmh:
                stop_suffix.append(ev)
            else:
                break
        if len(stop_suffix) >= cfg.prolonged_stop_min_samples:
            duration_s = stop_suffix[0].event_time - stop_suffix[-1].event_time
            if duration_s >= cfg.prolonged_stop_seconds:
                severity = "critical" if duration_s >= cfg.prolonged_stop_seconds * 2 else "warning"
                triggers.append(
                    (
                        "prolonged_stop",
                        severity,
                        duration_s,
                        cfg.prolonged_stop_seconds,
                        f"{truck_id} prolonged stop for {duration_s:.0f}s (speed={latest.speed_kmh:.1f} km/h)",
                        {
                            "stop_duration_s": round(duration_s, 1),
                            "samples": len(stop_suffix),
                            "route_id": latest.route_id,
                        },
                    )
                )

        # Rule 3: off_route (recent consecutive samples >= corridor deviation threshold)
        route_tail = window[-cfg.off_route_min_samples :]
        if len(route_tail) >= cfg.off_route_min_samples and all(
            e.corridor_deviation_m >= cfg.off_route_threshold_m for e in route_tail
        ):
            max_dev = max(e.corridor_deviation_m for e in route_tail)
            severity = "critical" if latest.corridor_deviation_m >= cfg.off_route_critical_m else "warning"
            triggers.append(
                (
                    "off_route",
                    severity,
                    latest.corridor_deviation_m,
                    cfg.off_route_threshold_m,
                    f"{truck_id} off-route deviation: {latest.corridor_deviation_m:.1f}m (max={max_dev:.1f}m)",
                    {
                        "max_deviation_m": round(max_dev, 2),
                        "samples": len(route_tail),
                        "route_id": latest.route_id,
                    },
                )
            )

        return triggers

    def latency_stats_ms(self) -> dict[str, float]:
        """Return single-process in-memory detection latency percentiles in milliseconds."""
        if not self.latencies_ms:
            return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
        return {
            "mean": round(sum(self.latencies_ms) / len(self.latencies_ms), 4),
            "p50": round(_percentile(self.latencies_ms, 50), 4),
            "p95": round(_percentile(self.latencies_ms, 95), 4),
            "p99": round(_percentile(self.latencies_ms, 99), 4),
            "max": round(max(self.latencies_ms), 4),
        }


class SQLiteAlertSink:
    """Idempotent SQLite sink storing emitted real-time alerts."""

    def __init__(self, db_path: str | Path) -> None:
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
                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    truck_id TEXT NOT NULL,
                    rule_name TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    event_time REAL NOT NULL,
                    detected_at_ns INTEGER NOT NULL,
                    processing_latency_ms REAL NOT NULL,
                    metric_value REAL NOT NULL,
                    threshold REAL NOT NULL,
                    window_size INTEGER NOT NULL,
                    message TEXT NOT NULL,
                    details_json TEXT NOT NULL
                )
                """
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_alerts_truck_rule ON alerts (truck_id, rule_name)"
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_alerts_event_time ON alerts (event_time)"
            )

    def write(self, alerts: Iterable[AlertRecord]) -> int:
        rows = [
            (
                a.alert_id,
                a.truck_id,
                a.rule_name,
                a.severity,
                a.event_time,
                a.detected_at_ns,
                a.processing_latency_ms,
                a.metric_value,
                a.threshold,
                a.window_size,
                a.message,
                a.details_json,
            )
            for a in alerts
        ]
        if not rows:
            return 0
        with self.conn:
            cur = self.conn.executemany(
                """
                INSERT OR IGNORE INTO alerts (
                    alert_id, truck_id, rule_name, severity, event_time,
                    detected_at_ns, processing_latency_ms, metric_value,
                    threshold, window_size, message, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return cur.rowcount

    def fetch_all(self) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM alerts ORDER BY event_time, alert_id").fetchall()
        return [dict(row) for row in rows]

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "SQLiteAlertSink":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class JsonlAlertSink:
    """Append-only UTF-8 JSONL sink for alert records."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, alerts: Iterable[AlertRecord]) -> int:
        count = 0
        with self.path.open("a", encoding="utf-8") as fh:
            for alert in alerts:
                fh.write(json.dumps(asdict(alert), ensure_ascii=False) + "\n")
                count += 1
        return count


def run_stream_pipeline(
    db_path: str | Path = ":memory:",
    jsonl_path: str | Path | None = None,
    seed: int = 42,
    num_trucks: int = 6,
    steps: int = 60,
    config: DetectorConfig | None = None,
) -> dict:
    """Run deterministic telemetry simulation -> sliding-window detection -> sinks."""
    events = generate_truck_telemetry(seed=seed, num_trucks=num_trucks, steps=steps)
    detector = SlidingWindowAlertDetector(config=config)
    all_alerts: list[AlertRecord] = []

    for event in events:
        all_alerts.extend(detector.process_event(event))

    with SQLiteAlertSink(db_path) as sqlite_sink:
        sqlite_written = sqlite_sink.write(all_alerts)

    jsonl_written = 0
    if jsonl_path is not None:
        out_path = Path(jsonl_path)
        if out_path.exists():
            out_path.unlink()
        jsonl_written = JsonlAlertSink(out_path).write(all_alerts)

    by_rule = Counter(a.rule_name for a in all_alerts)
    by_severity = Counter(a.severity for a in all_alerts)
    by_truck = Counter(a.truck_id for a in all_alerts)

    return {
        "events_processed": detector.events_processed,
        "late_events_dropped": detector.late_events_dropped,
        "alerts_emitted": detector.alerts_emitted,
        "suppressed_duplicates": detector.suppressed_duplicates,
        "sqlite_written": sqlite_written,
        "jsonl_written": jsonl_written,
        "alerts_by_rule": dict(sorted(by_rule.items())),
        "alerts_by_severity": dict(sorted(by_severity.items())),
        "alerts_by_truck": dict(sorted(by_truck.items())),
        "latency_ms": detector.latency_stats_ms(),
        "sample_alerts": [asdict(a) for a in all_alerts[:5]],
    }
