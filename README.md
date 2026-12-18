# realtime-lakehouse-lab

面向物流实时告警、离线拉链表数仓与岗位/用户推荐实验的**单机可运行实验仓 + 多服务集群参考蓝图**（对应个人履历中「流批一体实时告警 / SCD2 拉链表 / TF-IDF 多路召回与 LR 排序」方向的可复核工程实现）。

> **诚实边界声明（非常重要）**：本仓库严格区分两层产物，绝不混淆单机实验与分布式生产集群：
> - **单机可运行层（`lakehouse/`）**：基于 Python 3.10+、`sqlite3` 与 `numpy`（流告警与 SCD2 模块仅用标准库），已在 Windows + Python 3.11.5 上实测跑通并通过全部单元测试；所用数据均为**可复现合成数据**，告警延迟指标仅为**单进程内存检测耗时**，不代表 Kafka/Spark 分布式端到端 SLA，也不声称 PB 级吞吐。
> - **多服务集群蓝图层（`cluster/`）**：提供 Kafka KRaft、ClickHouse、Redis、Superset 的 Docker Compose 参考拓扑，以及 PySpark Structured Streaming、Hive SCD2 SQL、Flink SQL CDC 与 DataX 任务模板。已通过 YAML / JSON / Python AST 静态校验，**未在当前单机环境拉起真实多节点集群**。

## 架构总览

```mermaid
flowchart LR
    subgraph Local["单机可运行实验层 (lakehouse/)"]
        T["确定性卡车轨迹模拟器"] --> W["滑动事件时间窗口 + 冷却去重"]
        W --> S1["SQLite / JSONL 告警落地"]
        B["每日运单快照 (5天)"] --> E["SCD2 拉链表 ETL 引擎"]
        E --> S2["SQLite dim_shipment_scd2 + 完整性审计"]
        D["合成用户/岗位数据 (用户级 70/30 切分)"] --> R["TF-IDF 余弦 + 三路召回"]
        R --> LR["NumPy L2 逻辑回归排序 + AUC/NDCG@K"]
    end

    subgraph Blueprint["多服务集群蓝图层 (cluster/, 未在本机启动)"]
        K["Kafka KRaft"] --> SP["PySpark Structured Streaming"]
        SP --> CH["ClickHouse / Redis / Superset"]
        CDC["MySQL CDC -> Flink SQL / DataX"] --> HV["Hive SCD2 拉链表 SQL"]
    end

    Local -. "逻辑同构 / 生产迁移参考" .-> Blueprint
```

## 目录结构

| 路径 | 说明 | 本机验证状态 |
| --- | --- | --- |
| `lakehouse/stream_alerts.py` | 物流遥测模拟器、每车滑动事件时间窗口检测（低油量/超时停留/偏航）、冷却去重、迟到数据丢弃、幂等 SQLite/JSONL 落盘与延迟分位数统计 | 已运行 & 单测覆盖 |
| `lakehouse/scd2_warehouse.py` | SQLite **SCD2 拉链表**引擎（`[valid_from, valid_to)` 半开区间、`9999-12-31`、`row_hash` 哈希对比、新增/不变/关旧开新/可选删除关链）、`as_of_date` 时点回溯与 SQL 完整性审计器 | 已运行 & 单测覆盖 |
| `lakehouse/recommender.py` | 轻量 `TfidfVectorizerLite`、余弦相似度、三路召回（内容/热度/标签重合）、**NumPy L2 正则化逻辑回归**（全批量梯度下降 + LOO 热度去泄漏）、ROC-AUC / P@K / R@K / NDCG@K | 已运行 & 单测覆盖 |
| `lakehouse/cli.py` | 统一 CLI：`demo` / `stream` / `scd2` / `recommend` | 已运行 & 单测覆盖 |
| `cluster/docker-compose.yml` | Kafka KRaft + ClickHouse + Redis + Superset 参考拓扑 | `yaml.safe_load` 校验通过 |
| `cluster/spark_streaming_job.py` | 与本地规则对应的 PySpark Structured Streaming 蓝图 | `ast.parse` 校验通过 |
| `cluster/datax_job_example.json` | MySQL → ClickHouse DataX 全量同步模板 | `json.loads` 校验通过 |
| `cluster/sql/` | `clickhouse_ddl.sql` / `hive_scd2_example.sql` / `flink_cdc_pipeline.sql` | 静态非空与结构校验 |
| `docs/CLUSTER_DEPLOY_STEPS.md` | 单机 vs 集群部署分步说明与安全口令提示 | 已编写 |
| `tests/test_lakehouse.py` | `unittest` / `pytest` 兼容测试集（共 15 项测试） | 15/15 PASS |

## 快速开始

环境要求：Python `>=3.10`（实测 Python `3.11.5`），运行时依赖仅 `numpy>=1.24`（可选校验依赖 `PyYAML`）。

```bash
pip install numpy PyYAML

# 一键运行全部三个实验模块（使用临时目录自动清理）
python -m lakehouse.cli demo --temp

# 保留产物到 .demo_out/（alerts.db, alerts.jsonl, warehouse.db）
python -m lakehouse.cli demo

# 单独运行各子命令
python -m lakehouse.cli stream --trucks 6 --steps 60 --db .demo_out/alerts.db --jsonl .demo_out/alerts.jsonl
python -m lakehouse.cli scd2 --db .demo_out/warehouse.db --as-of 2026-12-02
python -m lakehouse.cli recommend --users 120 --jobs 80 --k 5

# 运行全部测试
python -m unittest discover -s tests -v
```

> Windows PowerShell 下若控制台中文乱码，请先执行 `$env:PYTHONUTF8 = "1"`。

## 本机实测结果（Windows / Python 3.11.5 / NumPy 2.4.6）

### 1. 实时物流滑动窗口告警
运行命令：`python -m lakehouse.cli demo --temp`（`seed=42, num_trucks=6, steps=60`）

- 处理事件数：**360**
- 触发告警数：**14**（`low_fuel`: 6, `off_route`: 6, `prolonged_stop`: 2）
- 冷却去重抑制重复告警：**43**
- 噪声与基线过滤：`TRUCK-001`（正常巡航）与 `TRUCK-005`（单点传感器毛刺）均为 **0 误报**
- 单进程内存检测耗时（ms）：`mean=0.0144, p50=0.0143, p95=0.0308, p99=0.038, max=0.0615`

### 2. SCD2 拉链表数仓与完整性审计
5 天模拟快照（`2026-12-01` ~ `2026-12-05`），覆盖新增、无变化跳过、状态/枢纽/货重变更关旧开新与 `track_deletes=True` 取消关链：

- 总版本行：**17** | 当前有效行：**5** | 业务主键数：**6**
- 多重当前键：**0** | 重叠区间：**0** | 非法区间：**0** | 开链标记不一致：**0** | 审计结果：**PASS**
- 时点回溯 `as_of_date = 2026-12-02`：命中 **5** 单；`SHP-1001` 完整保留 **3** 个版本；`SHP-1006` 在 `2026-12-03` 可见（`True`）、`2026-12-04` 关链后不可见（`False`）

### 3. TF-IDF + 多路召回 + NumPy L2 逻辑回归推荐
合成双语岗位/用户数据集（`120` 用户 × `80` 岗位，严格**用户级 70/30 切分**，无测试集泄漏；训练集热度特征采用 **leave-one-user-out** 扣除自身标签）：

- 词表大小：**144** | 测试集正样本率：**0.2212**
- 三路召回均值候选池：**24.2222** | 召回覆盖率：**0.5853**
- LR 训练损失收敛：**`0.6931 -> 0.4296`**（`epochs=350, lr=0.25, l2=0.5`）

| 排序方法 | AUC (全量测试对) | Precision@5 (召回池) | Recall@5 (全量正样本) | NDCG@5 (召回池) |
| --- | ---: | ---: | ---: | ---: |
| **LR Ranker (L2)** | **0.8250** | 0.7556 | 0.2234 | **0.7832** |
| TF-IDF Baseline | 0.7937 | **0.7778** | **0.2281** | 0.7811 |
| Popularity Baseline | 0.5010 | 0.2333 | 0.0654 | 0.2321 |

> 开发自查记录：初版未对训练集热度特征做 leave-one-user-out（LOO），导致 LR 学到虚假正权重 `+0.2600`（`AUC=0.8175, NDCG@5=0.7679`）；修复自身标签泄漏后，`popularity` 权重回归至 `-0.0605`（贴近真实无热度偏置的生成过程），`AUC` 提升至 `0.8250`，`NDCG@5` 提升至 `0.7832`。

### 4. 单元测试与静态校验
`python -m unittest discover -s tests -v`：**15/15 PASS**，覆盖窗口边界、单点噪声抑制、冷却去重与冷却期后重报、迟到事件丢弃、SQLite 幂等写入、SCD2 插入/无变化/更新/删链/时点查询/同日冲突与乱序防护、篡改数据库后的审计器检出、TF-IDF 向量数学、ROC-AUC/NDCG@K、多路召回去重、LR 收敛、集群蓝图 YAML/JSON/AST 校验以及全量 CLI 冒烟测试。

## 集群部署参考

如需查看 Docker Compose 启动 Kafka/ClickHouse/Redis/Superset、提交 Spark Streaming 作业、执行 DataX / Flink SQL CDC / Hive SCD2 的分步指引，请阅读 [docs/CLUSTER_DEPLOY_STEPS.md](docs/CLUSTER_DEPLOY_STEPS.md)。

## 许可证

[MIT License](LICENSE) © 2026 苏炜炜
