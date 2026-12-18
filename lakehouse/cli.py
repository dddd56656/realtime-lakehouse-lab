"""Command-line interface for realtime-lakehouse-lab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

from lakehouse.recommender import run_recommender_experiment
from lakehouse.scd2_warehouse import run_scd2_demo
from lakehouse.stream_alerts import DetectorConfig, run_stream_pipeline


def _print_json(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _cmd_stream(args: argparse.Namespace) -> int:
    cfg = DetectorConfig(
        window_seconds=args.window_seconds,
        cooldown_seconds=args.cooldown_seconds,
    )
    summary = run_stream_pipeline(
        db_path=args.db,
        jsonl_path=args.jsonl,
        seed=args.seed,
        num_trucks=args.trucks,
        steps=args.steps,
        config=cfg,
    )
    _print_json(summary)
    return 0


def _cmd_scd2(args: argparse.Namespace) -> int:
    summary = run_scd2_demo(db_path=args.db, as_of_date=args.as_of)
    _print_json(summary)
    return 0 if summary["audit"]["is_valid"] else 1


def _cmd_recommend(args: argparse.Namespace) -> int:
    summary = run_recommender_experiment(
        seed=args.seed,
        num_users=args.users,
        num_jobs=args.jobs,
        top_k=args.k,
        per_channel_k=args.channel_k,
        learning_rate=args.lr,
        l2_reg=args.l2,
        epochs=args.epochs,
    )
    _print_json(summary)
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    if args.temp:
        ctx = tempfile.TemporaryDirectory(prefix="lakehouse_demo_")
        workdir = Path(ctx.name)
    else:
        ctx = None
        workdir = Path(args.workdir)
        workdir.mkdir(parents=True, exist_ok=True)

    try:
        stream_res = run_stream_pipeline(
            db_path=workdir / "alerts.db",
            jsonl_path=workdir / "alerts.jsonl",
            seed=42,
            num_trucks=6,
            steps=60,
        )
        scd2_res = run_scd2_demo(db_path=workdir / "warehouse.db", as_of_date="2026-12-02")
        rec_res = run_recommender_experiment(seed=42, num_users=120, num_jobs=80, top_k=5)

        if args.json:
            _print_json({"stream": stream_res, "scd2": scd2_res, "recommend": rec_res})
            return 0 if scd2_res["audit"]["is_valid"] else 1

        lat = stream_res["latency_ms"]
        audit = scd2_res["audit"]
        lr_m = rec_res["metrics"]["lr_ranker"]
        tf_m = rec_res["metrics"]["tfidf_baseline"]
        pop_m = rec_res["metrics"]["popularity_baseline"]

        print("=== realtime-lakehouse-lab 单机可运行实验报告 ===")
        print(f"产物目录: {workdir.resolve()}")
        print("\n[1] 实时物流滑动窗口告警 (单机内存模拟 -> SQLite + JSONL)")
        print(
            f"  事件数={stream_res['events_processed']}, "
            f"告警数={stream_res['alerts_emitted']}, "
            f"冷却去重={stream_res['suppressed_duplicates']}, "
            f"规则分布={stream_res['alerts_by_rule']}"
        )
        print(
            f"  单进程检测耗时(ms): mean={lat['mean']}, p50={lat['p50']}, "
            f"p95={lat['p95']}, p99={lat['p99']}, max={lat['max']}"
        )

        print("\n[2] SCD2 拉链表数仓 (SQLite 事务 + 完整性审计)")
        print(
            f"  总版本行={audit['total_rows']}, 当前有效行={audit['current_rows']}, "
            f"业务主键数={audit['distinct_keys']}, "
            f"多重当前={audit['multiple_current_keys']}, 重叠区间={audit['overlapping_intervals']}, "
            f"审计结果={'PASS' if audit['is_valid'] else 'FAIL'}"
        )
        print(
            f"  时点查询({scd2_res['as_of_date']}): 命中 {scd2_res['as_of_count']} 单; "
            f"SHP-1001 历史版本={scd2_res['shp1001_versions']}; "
            f"SHP-1006 2026-12-03可见={scd2_res['shp1006_visible_on_day3']}, "
            f"2026-12-04关闭后可见={scd2_res['shp1006_visible_on_day4']}"
        )

        print("\n[3] TF-IDF + 多路召回 + NumPy L2 逻辑回归推荐 (用户级 70/30 切分)")
        print(
            f"  词表={rec_res['dataset']['vocab_size']}, "
            f"测试集正样本率={rec_res['dataset']['positive_rate_test']}, "
            f"召回池均值={rec_res['recall']['avg_candidate_pool_size']}, "
            f"召回覆盖率={rec_res['recall']['recall_coverage']}"
        )
        print(
            f"  LR 收敛损失: {rec_res['lr_training']['initial_loss']} -> "
            f"{rec_res['lr_training']['final_loss']}"
        )
        print(
            f"  LR Ranker : AUC={lr_m['auc']}, P@5={lr_m['precision@5']}, "
            f"R@5={lr_m['recall@5']}, NDCG@5={lr_m['ndcg@5']}"
        )
        print(
            f"  TF-IDF    : AUC={tf_m['auc']}, P@5={tf_m['precision@5']}, "
            f"R@5={tf_m['recall@5']}, NDCG@5={tf_m['ndcg@5']}"
        )
        print(
            f"  Popularity: AUC={pop_m['auc']}, P@5={pop_m['precision@5']}, "
            f"R@5={pop_m['recall@5']}, NDCG@5={pop_m['ndcg@5']}"
        )
        return 0 if audit["is_valid"] else 1
    finally:
        if ctx is not None:
            ctx.cleanup()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lakehouse",
        description="Single-machine runnable lab for real-time alerts, SCD2 warehouse, and recommender.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run all three subsystems end-to-end")
    p_demo.add_argument("--workdir", default=".demo_out", help="Output directory for SQLite/JSONL artifacts")
    p_demo.add_argument("--temp", action="store_true", help="Use a temporary directory and clean up automatically")
    p_demo.add_argument("--json", action="store_true", help="Print structured JSON summary")
    p_demo.set_defaults(func=_cmd_demo)

    p_stream = sub.add_parser("stream", help="Run logistics telemetry sliding-window alert pipeline")
    p_stream.add_argument("--seed", type=int, default=42)
    p_stream.add_argument("--trucks", type=int, default=6)
    p_stream.add_argument("--steps", type=int, default=60)
    p_stream.add_argument("--window-seconds", type=float, default=600.0)
    p_stream.add_argument("--cooldown-seconds", type=float, default=300.0)
    p_stream.add_argument("--db", default=".demo_out/alerts.db")
    p_stream.add_argument("--jsonl", default=None)
    p_stream.set_defaults(func=_cmd_stream)

    p_scd2 = sub.add_parser("scd2", help="Run SQLite SCD2 warehouse batch ETL and integrity audit")
    p_scd2.add_argument("--db", default=".demo_out/warehouse.db")
    p_scd2.add_argument("--as-of", default="2026-12-02")
    p_scd2.set_defaults(func=_cmd_scd2)

    p_rec = sub.add_parser("recommend", help="Run TF-IDF + multi-way recall + L2 LR evaluation")
    p_rec.add_argument("--seed", type=int, default=42)
    p_rec.add_argument("--users", type=int, default=120)
    p_rec.add_argument("--jobs", type=int, default=80)
    p_rec.add_argument("--k", type=int, default=5)
    p_rec.add_argument("--channel-k", type=int, default=12)
    p_rec.add_argument("--lr", type=float, default=0.25)
    p_rec.add_argument("--l2", type=float, default=0.5)
    p_rec.add_argument("--epochs", type=int, default=350)
    p_rec.set_defaults(func=_cmd_recommend)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
