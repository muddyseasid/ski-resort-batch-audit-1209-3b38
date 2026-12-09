> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# `ski_resort_rank` — 滑雪雪场搜索精排与雪道难度多样性雪况时效重排引擎

纯 Python 3.11 标准库实现的雪场地形特征批不变组装、雪票意图校准与 OOD 拒识、气温融雪指数衰减、最大余额雪道难度配额重排与 SQLite WAL 审计系统。

## 模块结构（严格 DAG）

- `microbatch_planner`：请求开始时按雪区隔离规划系统微批（紧凑混装、批次不跨雪区），持久化批次组成、固定规则版本与隔离依据执行单。
- `lift_capacity_fence`：维护缆车承载、雪崩封道、大风停运、夜场截停与排队拥堵规则（SQLite WAL 乐观锁），按静态优先级裁决。
- `resort_slot_ledger`：维护版本化雪道难度配额比例与融雪参数，采用 Hamilton 最大余额法保证各难度槽位严格守恒。
- `slope_feature_mixer`：按固定物理量纲提取批不变地形特征，拦截超海拔、非雪季及非有限遥测 OOD 样本。
- `pass_intent_ranker`：批不变雪票/技术等级精排打分、IPS 位置纠偏、**逐条 logit 基线准入**（弱对象不搭同批强对象便车）、最大偏移稳定 Softmax（请求级全量候选仅归一化一次）与自由能 OOD 诊断。
- `snowpack_decay_eval`：下溢钳位高温融雪指数衰减与夜场临闭迫近提权评估。
- `piste_tier_diversify`：分位数尺度无关融合与雪道难度配额/滑窗多样性重排。
- `ski_decision_audit`：WAL 决策落盘、固定版本 checksum、微批 plan checksum、配额守恒核验、香农难度熵与原子 JSON 导出。

规则版本在请求开始时一次性固定（`RequestRuleContext`）：请求执行期间的午间规则发布/回滚不影响在途推荐，推荐与审计只认固定版本；批次组成、版本及隔离依据均可经 `GET /api/v1/microbatches/manifests` 回读核对。

## 快速运行（Python 3.11 纯标准库）

```bash
# 运行全部 64 项单元/集成测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行正常雪季雪场精排演示
PYTHONPATH=src python3 -m ski_resort_rank.cli demo

# 运行退化场景（非雪季 OOD、低海拔高温 OOD、空候选池）
PYTHONPATH=src python3 -m ski_resort_rank.cli degraded

# 单条雪场排序查询（指定系统微批上限，雪区隔离始终生效）
PYTHONPATH=src python3 -m ski_resort_rank.cli rank --pass-intent NIGHT_PASS --skill-tier GREEN --night --micro-batch-size 3

# 启动 HTTP 服务（默认端口 18411）
PYTHONPATH=src python3 -m ski_resort_rank.server --host 127.0.0.1 --port 18411
```
