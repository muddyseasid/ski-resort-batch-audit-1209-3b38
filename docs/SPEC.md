# 系统契约与接口规范 (`SPEC.md`)

## 1. 模块依赖拓扑（严格 DAG）

系统由 8 个物理隔离的子包与 1 个共享 WAL 核心库（`core/resort_db.py`）组成，跨子包导入仅通过 `__init__.py`、`contracts.py` 与 `service.py`：

```text
microbatch_planner ──▶ lift_capacity_fence ──┬──▶ slope_feature_mixer ──▶ pass_intent_ranker ──┐
                                             │                                                    ├──▶ snowpack_decay_eval ──▶ piste_tier_diversify ──▶ ski_decision_audit
                       resort_slot_ledger ────┴──────────────────────────────────────────────────┴────────────────────────────────────────────────────────────────────┘
```

`microbatch_planner` 在请求开始时按雪区（`SNOW_REGION`）隔离规划系统微批，并把批次组成、固定版本与隔离依据写入 `micro_batch_manifests` 执行单；它只依赖 `lift_capacity_fence.contracts` 的数据结构，不反向依赖任何下游子包。

## 2. WAL 版本与状态传播链路

1. `lift_capacity_fence` 与 `resort_slot_ledger` 各自在 SQLite WAL `BEGIN IMMEDIATE` 事务内校验 `expected_version`，写入新版缆车封闭规则、雪道难度配额及融雪超参。
2. 每个排序请求在**请求开始时一次性**读取并固定 `RequestRuleContext`（quota/lift 的版本号与 checksum、固定时间戳）。请求执行期间午间规则发布或回滚只更新 WAL 指针，不影响在途请求；推荐结果与审计只认该固定版本。
3. `microbatch_planner` 按雪区隔离把候选集切成系统决定的微批（同区紧凑混装、批次不跨雪区），并把每批组成、固定版本、隔离依据与 plan checksum 持久化到 `micro_batch_manifests`，支持按 `request_id` 回读核对与回滚范围界定。
4. 特征提取与精排按微批逐条执行：单条 `raw_logit`、校准分与准入结论只依赖固定物理量纲与逐条 logit 基线，不随同批对象、空槽 padding 或乱序返回而变化；请求级 softmax 仅在全量候选上归一化一次。
5. `snowpack_decay_eval` 读取固定 `QuotaPolicySnapshot` 的融雪率与夜场提权窗口并结合固定 `LiftFenceSnapshot` 执行安全拦截与衰减评分。
6. `piste_tier_diversify` 按 `ResortSlotLedgerService.compute_quotas` 分配 `GREEN / BLUE / BLACK / PARK` 整数名额，确保 `sum(quotas) == top_k`。
7. `ski_decision_audit` 落盘最终排序单、OOD/封场剔除列表、配额守恒标志、固定版本 checksum 与微批 plan checksum，支持原子 JSON 导出。

## 3. 核心数值与约束契约

- **OOD 边界**：`season_month` 须位于 `[10..12, 1..5]`；基础海拔 `>= 150m`、顶峰 `<= 5600m` 且 `summit > base`；所有浮点遥测必须满足 `math.isfinite`。
- **逐条准入门控**：每条候选以自身 `raw_logit >= min_raw_logit` 作为固定准入基线（`admission_baseline = PER_ITEM_LOGIT`），弱对象不得因同批强对象而搭便车通过；自由能仅保留为请求级诊断信号，不再决定单条准入。
- **融雪指数衰减**：`decay = exp(clamp(-melt_rate * max(0, temp - melt_threshold) * hours, min_exp, max_exp))`。
- **最大余额配额**：`floor(share_i * K)` 后将余数 `K - sum(floor)` 按小数余额降序逐一分配，确保严格守恒。
- **批不变性**：特征缩放、逐条精排打分与准入均使用固定物理量纲/固定阈值，不依赖候选集均值/极值、Padding 掩码长度或微批组成；请求级 softmax 概率只在同一请求的全量候选集合上计算一次。
- **微批隔离**：微批边界永不跨越雪区（`isolation_basis = SNOW_REGION`），区内按 `micro_batch_size` 紧凑混装；`item_index` 保留请求全局序号，乱序/空槽返回可确定性重组。

## 4. HTTP 端点与 CLI 子命令

HTTP 服务基于 `ThreadingHTTPServer`：

- `GET /healthz` / `GET /routes`
- `POST /api/v1/features/mix`
- `POST /api/v1/rank/intent`
- `POST /api/v1/snowpack/decay`
- `POST /api/v1/rank/execute`（支持请求级 `micro_batch_size`，返回 `rule_context` 与 `micro_batch_plan`）
- `GET /api/v1/quotas/active` / `POST /api/v1/quotas/publish`
- `POST /api/v1/lifts/publish`
- `GET /api/v1/microbatches/manifests`（按 `request_id` 回读批次组成、固定版本与隔离依据）
- `GET /api/v1/audit/entries`

CLI 子命令：`demo`、`degraded`、`rank`（含 `--micro-batch-size`）、`publish-quota`、`audit-dump`、`serve`。
