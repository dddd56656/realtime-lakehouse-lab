"""Unit and integration tests for realtime-lakehouse-lab (unittest & pytest compatible)."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from lakehouse.recommender import (
    LogisticRegressionL2,
    TfidfVectorizerLite,
    compute_roc_auc,
    cosine_similarity_matrix,
    generate_synthetic_dataset,
    multi_way_recall,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    run_recommender_experiment,
)
from lakehouse.scd2_warehouse import (
    OPEN_END_DATE,
    SCD2Warehouse,
    ShipmentSnapshot,
    compute_row_hash,
    run_scd2_demo,
)
from lakehouse.stream_alerts import (
    DetectorConfig,
    SQLiteAlertSink,
    SlidingWindowAlertDetector,
    TruckEvent,
    generate_truck_telemetry,
    run_stream_pipeline,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestStreamAlerts(unittest.TestCase):
    def test_deterministic_telemetry_and_baseline_filtering(self) -> None:
        ev1 = generate_truck_telemetry(seed=42, num_trucks=6, steps=60)
        ev2 = generate_truck_telemetry(seed=42, num_trucks=6, steps=60)
        self.assertEqual(ev1, ev2)
        self.assertEqual(len(ev1), 360)

        with tempfile.TemporaryDirectory() as tmp:
            summary = run_stream_pipeline(
                db_path=Path(tmp) / "alerts.db",
                jsonl_path=Path(tmp) / "alerts.jsonl",
                seed=42,
                num_trucks=6,
                steps=60,
            )
            self.assertEqual(summary["events_processed"], 360)
            self.assertGreater(summary["alerts_emitted"], 0)
            self.assertGreater(summary["suppressed_duplicates"], 0)
            self.assertEqual(summary["sqlite_written"], summary["alerts_emitted"])
            self.assertEqual(summary["jsonl_written"], summary["alerts_emitted"])

            # All three rules fire on injected trucks
            self.assertEqual(
                set(summary["alerts_by_rule"].keys()),
                {"low_fuel", "off_route", "prolonged_stop"},
            )
            # TRUCK-001 (normal cruise) and TRUCK-005 (isolated glitches) must emit zero alerts
            self.assertNotIn("TRUCK-001", summary["alerts_by_truck"])
            self.assertNotIn("TRUCK-005", summary["alerts_by_truck"])

            # Latency percentiles ordered and non-negative
            lat = summary["latency_ms"]
            self.assertLessEqual(0.0, lat["p50"])
            self.assertLessEqual(lat["p50"], lat["p95"])
            self.assertLessEqual(lat["p95"], lat["p99"])
            self.assertLessEqual(lat["p99"], lat["max"])

            # JSONL lines match alert count
            lines = (Path(tmp) / "alerts.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), summary["alerts_emitted"])

    def test_cooldown_dedup_and_realert_after_window(self) -> None:
        cfg = DetectorConfig(
            window_seconds=600.0,
            low_fuel_threshold_pct=20.0,
            low_fuel_min_samples=2,
            cooldown_seconds=300.0,
        )
        detector = SlidingWindowAlertDetector(cfg)
        base = 1_700_000_000.0
        alerts = []
        # 8 consecutive low-fuel pings spaced 60s apart (0s .. 420s)
        for i in range(8):
            ev = TruckEvent(
                event_id=f"T-{i}",
                truck_id="TRUCK-X",
                event_time=base + i * 60.0,
                speed_kmh=60.0,
                fuel_pct=15.0 - i * 0.8,
                corridor_deviation_m=10.0,
                lat=30.0,
                lon=114.0,
                route_id="R-1",
            )
            alerts.extend(detector.process_event(ev))

        # Trigger at t=60 (2nd low sample), suppress t=120,180,240,300 (4 dupes), re-alert at t=360, suppress t=420 (1 dupe)
        self.assertEqual(len(alerts), 2)
        self.assertEqual(alerts[0].event_time, base + 60.0)
        self.assertEqual(alerts[1].event_time, base + 360.0)
        self.assertEqual(detector.suppressed_duplicates, 5)

    def test_late_event_dropped_and_sqlite_idempotency(self) -> None:
        cfg = DetectorConfig(window_seconds=300.0, prolonged_stop_seconds=180.0, cooldown_seconds=60.0)
        detector = SlidingWindowAlertDetector(cfg)
        base = 1_700_000_000.0

        emitted = []
        for t in (0.0, 60.0, 120.0, 180.0, 500.0):
            ev = TruckEvent(f"E-{int(t)}", "TRUCK-L", base + t, 0.0, 70.0, 0.0, 30.0, 114.0, "R-L")
            emitted.extend(detector.process_event(ev))

        # Event at t=100 is older than 500 - 300 = 200 -> dropped
        late_ev = TruckEvent("E-LATE", "TRUCK-L", base + 100.0, 0.0, 10.0, 999.0, 30.0, 114.0, "R-L")
        self.assertEqual(detector.process_event(late_ev), [])
        self.assertEqual(detector.late_events_dropped, 1)

        with SQLiteAlertSink(":memory:") as sink:
            self.assertEqual(sink.write(emitted), len(emitted))
            # Writing exact same alerts again inserts 0 duplicate rows
            self.assertEqual(sink.write(emitted), 0)
            self.assertEqual(len(sink.fetch_all()), len(emitted))

    def test_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            DetectorConfig(window_seconds=100.0, prolonged_stop_seconds=300.0)


class TestSCD2Warehouse(unittest.TestCase):
    def test_insert_noop_update_delete_and_as_of_queries(self) -> None:
        with SCD2Warehouse(":memory:") as wh:
            r1 = wh.apply_snapshot_batch(
                "2026-12-01",
                [
                    ShipmentSnapshot("S1", "T1", "CREATED", "武汉", 100.0, "R1"),
                    ShipmentSnapshot("S2", "T2", "CREATED", "上海", 200.0, "R2"),
                ],
            )
            self.assertEqual((r1.inserted, r1.closed, r1.opened, r1.unchanged), (2, 0, 0, 0))

            # Identical replay of latest batch is idempotent
            r1_replay = wh.apply_snapshot_batch(
                "2026-12-01",
                [
                    ShipmentSnapshot("S1", "T1", "CREATED", "武汉", 100.0, "R1"),
                    ShipmentSnapshot("S2", "T2", "CREATED", "上海", 200.0, "R2"),
                ],
            )
            self.assertEqual((r1_replay.inserted, r1_replay.closed, r1_replay.opened, r1_replay.unchanged), (0, 0, 0, 2))

            # Day 2: S1 updated, S2 unchanged, S3 inserted
            r2 = wh.apply_snapshot_batch(
                "2026-12-02",
                [
                    ShipmentSnapshot("S1", "T1", "IN_TRANSIT", "合肥", 100.0, "R1"),
                    ShipmentSnapshot("S2", "T2", "CREATED", "上海", 200.0, "R2"),
                    ShipmentSnapshot("S3", "T3", "CREATED", "北京", 300.0, "R3"),
                ],
            )
            self.assertEqual((r2.inserted, r2.closed, r2.opened, r2.unchanged), (1, 1, 1, 1))

            # Day 3: S3 omitted with track_deletes=True -> closed
            r3 = wh.apply_snapshot_batch(
                "2026-12-03",
                [
                    ShipmentSnapshot("S1", "T1", "IN_TRANSIT", "合肥", 100.0, "R1"),
                    ShipmentSnapshot("S2", "T2", "DELIVERED", "南京", 205.0, "R2"),
                ],
                track_deletes=True,
            )
            self.assertEqual(r3.deleted_closed, 1)
            self.assertEqual(r3.closed, 1)
            self.assertEqual(r3.opened, 1)

            # Half-open [valid_from, valid_to) boundary checks
            self.assertEqual(wh.lookup_as_of("2026-11-30"), [])
            d1_s1 = wh.lookup_as_of("2026-12-01", "S1")
            self.assertEqual(len(d1_s1), 1)
            self.assertEqual(d1_s1[0]["status"], "CREATED")
            d2_s1 = wh.lookup_as_of("2026-12-02", "S1")
            self.assertEqual(len(d2_s1), 1)
            self.assertEqual(d2_s1[0]["status"], "IN_TRANSIT")
            self.assertEqual(d2_s1[0]["hub_city"], "合肥")

            # Deleted key S3 visible on day 2, invisible on day 3
            self.assertEqual(len(wh.lookup_as_of("2026-12-02", "S3")), 1)
            self.assertEqual(wh.lookup_as_of("2026-12-03", "S3"), [])

            # Integrity audit passes with zero anomalies
            audit = wh.audit_integrity()
            self.assertTrue(audit.is_valid)
            self.assertEqual(audit.multiple_current_keys, 0)
            self.assertEqual(audit.overlapping_intervals, 0)
            self.assertEqual(audit.invalid_intervals, 0)
            self.assertEqual(audit.open_flag_mismatches, 0)

    def test_validation_guards_and_row_hash(self) -> None:
        a = ShipmentSnapshot("S1", "T1", "CREATED", "武汉", 100.0, "R1")
        b = ShipmentSnapshot("S1", "T1", "CREATED", "武汉", 100.0, "R1")
        c = ShipmentSnapshot("S1", "T1", "DELAYED", "武汉", 100.0, "R1")
        self.assertEqual(compute_row_hash(a), compute_row_hash(b))
        self.assertNotEqual(compute_row_hash(a), compute_row_hash(c))

        with SCD2Warehouse(":memory:") as wh:
            # Duplicate business key within one batch
            with self.assertRaises(ValueError):
                wh.apply_snapshot_batch("2026-12-01", [a, b])

            wh.apply_snapshot_batch("2026-12-02", [a])
            # Out-of-order older batch
            with self.assertRaises(ValueError):
                wh.apply_snapshot_batch("2026-12-01", [a])
            # Same-day conflicting update
            with self.assertRaises(ValueError):
                wh.apply_snapshot_batch("2026-12-02", [c])

    def test_auditor_detects_corrupted_overlap_and_multi_current(self) -> None:
        with SCD2Warehouse(":memory:") as wh:
            wh.apply_snapshot_batch(
                "2026-12-01",
                [ShipmentSnapshot("S1", "T1", "CREATED", "武汉", 100.0, "R1")],
            )
            # Bypass unique partial index intentionally to test SQL auditor detection
            wh.conn.execute("DROP INDEX idx_dim_shipment_single_current")
            with wh.conn:
                wh.conn.execute(
                    """
                    INSERT INTO dim_shipment_scd2 (
                        shipment_id, truck_id, status, hub_city, cargo_weight_kg, route_id,
                        row_hash, valid_from, valid_to, is_current, created_at_batch, updated_at_batch
                    ) VALUES ('S1', 'T1', 'IN_TRANSIT', '上海', 100.0, 'R1', 'bad', '2026-12-01', ?, 1, '2026-12-01', '2026-12-01')
                    """,
                    (OPEN_END_DATE,),
                )
            report = wh.audit_integrity()
            self.assertFalse(report.is_valid)
            self.assertEqual(report.multiple_current_keys, 1)
            self.assertGreaterEqual(report.overlapping_intervals, 1)

    def test_sample_demo_audit(self) -> None:
        res = run_scd2_demo(":memory:", as_of_date="2026-12-02")
        self.assertTrue(res["audit"]["is_valid"])
        self.assertEqual(res["audit"]["multiple_current_keys"], 0)
        self.assertEqual(res["audit"]["overlapping_intervals"], 0)
        self.assertEqual(res["as_of_count"], 5)
        self.assertTrue(res["shp1006_visible_on_day3"])
        self.assertFalse(res["shp1006_visible_on_day4"])


class TestRecommender(unittest.TestCase):
    def test_tfidf_normalization_and_cosine_math(self) -> None:
        vec = TfidfVectorizerLite()
        docs = [
            "python spark kafka 实时数仓",
            "python spark flink 实时数仓",
            "react vue typescript 前端开发",
        ]
        mat = vec.fit_transform(docs)
        norms = np.linalg.norm(mat, axis=1)
        np.testing.assert_allclose(norms, np.ones(3), atol=1e-9)

        # Verify smooth IDF formula for a term appearing in all 3 docs vs 1 doc
        self.assertAlmostEqual(vec.idf_[vec.vocab_["python"]], math.log((1 + 3) / (1 + 2)) + 1.0)
        self.assertAlmostEqual(vec.idf_[vec.vocab_["kafka"]], math.log((1 + 3) / (1 + 1)) + 1.0)

        sim = cosine_similarity_matrix(mat, mat)
        np.testing.assert_allclose(np.diag(sim), np.ones(3), atol=1e-9)
        self.assertGreater(sim[0, 1], sim[0, 2])

    def test_ranking_metrics_and_roc_auc(self) -> None:
        self.assertAlmostEqual(compute_roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertAlmostEqual(compute_roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]), 0.0)
        self.assertAlmostEqual(compute_roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]), 0.5)

        ranked = [1, 0, 1, 0, 0]
        self.assertAlmostEqual(precision_at_k(ranked, 4), 0.5)
        self.assertAlmostEqual(recall_at_k(ranked, total_positives=4, k=3), 0.5)
        expected_dcg = 1.0 / math.log2(2.0) + 1.0 / math.log2(4.0)
        expected_idcg = 1.0 / math.log2(2.0) + 1.0 / math.log2(3.0)
        self.assertAlmostEqual(ndcg_at_k(ranked, 5), expected_dcg / expected_idcg)
        self.assertEqual(ndcg_at_k([0, 0, 0], 3), 0.0)

    def test_multi_way_recall_dedup(self) -> None:
        users, jobs, _ = generate_synthetic_dataset(seed=7, num_users=5, num_jobs=20)
        sim_row = np.linspace(0.0, 1.0, len(jobs))
        pop = np.linspace(1.0, 0.0, len(jobs))
        cands, counts = multi_way_recall(0, users[0], jobs, sim_row, pop, per_channel_k=5)
        self.assertEqual(counts["content"], 5)
        self.assertEqual(counts["popularity"], 5)
        self.assertEqual(counts["tag_overlap"], 5)
        self.assertEqual(len(cands), len(set(cands)))
        self.assertEqual(len(cands), counts["union"])
        self.assertGreaterEqual(len(cands), 5)
        self.assertLessEqual(len(cands), 15)

    def test_lr_convergence_and_end_to_end_auc(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.normal(size=(200, 3))
        logits = 2.0 * x[:, 0] - 1.5 * x[:, 1] + 0.3 * x[:, 2]
        y = (logits > 0.0).astype(np.int64)
        lr = LogisticRegressionL2(learning_rate=0.4, l2_reg=0.1, epochs=120)
        lr.fit(x, y)
        self.assertLess(lr.loss_history[-1], lr.loss_history[0])
        self.assertGreater(compute_roc_auc(y, lr.predict_proba(x)), 0.95)

        exp = run_recommender_experiment(seed=42, num_users=120, num_jobs=80, top_k=5)
        self.assertLess(exp["lr_training"]["final_loss"], exp["lr_training"]["initial_loss"])
        self.assertGreater(exp["metrics"]["lr_ranker"]["auc"], 0.70)
        self.assertGreaterEqual(
            exp["metrics"]["lr_ranker"]["auc"],
            exp["metrics"]["popularity_baseline"]["auc"],
        )
        self.assertGreater(exp["metrics"]["lr_ranker"]["ndcg@5"], 0.0)


class TestClusterBlueprintsAndCLI(unittest.TestCase):
    def test_cluster_blueprint_syntax(self) -> None:
        compose_path = REPO_ROOT / "cluster" / "docker-compose.yml"
        datax_path = REPO_ROOT / "cluster" / "datax_job_example.json"
        spark_path = REPO_ROOT / "cluster" / "spark_streaming_job.py"
        sql_dir = REPO_ROOT / "cluster" / "sql"

        try:
            import yaml
        except ImportError:
            self.skipTest("PyYAML not installed")
        compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
        self.assertEqual(set(compose["services"].keys()), {"kafka", "clickhouse", "redis", "superset"})

        datax = json.loads(datax_path.read_text(encoding="utf-8"))
        self.assertIn("job", datax)
        self.assertEqual(datax["job"]["content"][0]["reader"]["name"], "mysqlreader")
        self.assertEqual(datax["job"]["content"][0]["writer"]["name"], "clickhousewriter")

        tree = ast.parse(spark_path.read_text(encoding="utf-8"), filename=str(spark_path))
        self.assertTrue(any(isinstance(n, ast.FunctionDef) and n.name == "build_streaming_query" for n in tree.body))

        for sql_file in ("clickhouse_ddl.sql", "hive_scd2_example.sql", "flink_cdc_pipeline.sql"):
            content = (sql_dir / sql_file).read_text(encoding="utf-8").strip()
            self.assertGreater(len(content), 100)

    def test_cli_demo_json_and_text(self) -> None:
        proc_json = subprocess.run(
            [sys.executable, "-m", "lakehouse.cli", "demo", "--temp", "--json"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        payload = json.loads(proc_json.stdout)
        self.assertTrue(payload["scd2"]["audit"]["is_valid"])
        self.assertGreater(payload["stream"]["alerts_emitted"], 0)
        self.assertGreater(payload["recommend"]["metrics"]["lr_ranker"]["auc"], 0.70)

        proc_text = subprocess.run(
            [sys.executable, "-m", "lakehouse.cli", "demo", "--temp"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        self.assertIn("PASS", proc_text.stdout)
        self.assertIn("AUC=", proc_text.stdout)

    def test_cli_individual_subcommands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p_stream = subprocess.run(
                [sys.executable, "-m", "lakehouse.cli", "stream", "--db", str(Path(tmp) / "s.db")],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            self.assertGreater(json.loads(p_stream.stdout)["alerts_emitted"], 0)

            p_scd2 = subprocess.run(
                [sys.executable, "-m", "lakehouse.cli", "scd2", "--db", str(Path(tmp) / "w.db"), "--as-of", "2026-12-03"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            self.assertTrue(json.loads(p_scd2.stdout)["audit"]["is_valid"])

            p_rec = subprocess.run(
                [sys.executable, "-m", "lakehouse.cli", "recommend", "--users", "80", "--jobs", "50", "--k", "5"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            self.assertGreater(json.loads(p_rec.stdout)["metrics"]["lr_ranker"]["auc"], 0.70)


if __name__ == "__main__":
    unittest.main()
