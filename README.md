# OpsSleuth

**微服务根因诊断 Agent｜基于 GRPO 的多轮工具调用强化学习**

OpsSleuth 是一个面向微服务故障定位（Root Cause Analysis, RCA）的开源 **Agentic RL** 项目。基于公开多模态故障数据集 [RCAEval](https://github.com/phamquiluan/RCAEval)（360 个覆盖指标、日志与链路的真实故障案例），项目构建了**防泄漏三域评测基准 + 只读多工具诊断沙箱 + 教师拒绝采样 SFT 冷启动 + 单卡 24GB 在线多轮 GRPO 强化学习**的完整后训练闭环。

---

## 核心亮点

- **防泄漏三域评测体系**：按故障组（`system × service × fault`）严格切分 `train (158)` / `dev (33)` / 封存 `test_id (49)`，并将 **68 服务的 Train Ticket 整系统**留作跨系统零样本封存测试集 `test_cross_system (120)`，禁止合并不同域分数，采用 **Cluster Bootstrap 95% 置信区间** 做统计检验。
- **防 Reward Hacking 的多轮工具环境**：基于 FastMCP / LangGraph 封装 6 类只读遥测工具与 8 步调用预算约束；奖励函数严格校验 `evidence_refs` 中的 `tool_call_id` 真实性（杜绝幻觉引用），并在 GRPO 训练中以 50% 概率匿名化服务名，防止模型背诵服务名捷径。
- **单卡 RTX 4090 (24GB) 在线多轮 GRPO**：基于 `TRL 1.19.0 (GRPOTrainer)` + `vLLM colocate` 模式，在单张 24GB 显卡上跑通 816 条在线多轮 rollout（峰值显存 **15.5 GB**），全程严格 mask 工具返回 token，校验训练侧与推理侧 token ID 100% 对齐。
- **1.7B 小模型超越 122B 基线与启发式方法**：经过 SFT + GRPO 后，Qwen3-1.7B 在 `dev` 上达到 **51.5% AC@1**（GRPO 相对 SFT **+13.1%，95% CI `[+3.0%, +25.3%]`** 统计显著），超越启发式基线（30.3%）、BARO（42.4%）及 122B 固定 SOP（48.5%）；在封存 `test_id` RE2 达到 **63.9% AC@1**、级联上游误报率 **0.0%**；在从未见过的 68 服务 Train Ticket 上达到启发式基线的 **4.2×–5.3×**。

---

## 系统架构与训练流水线

```text
RCAEval (360 故障案例: Metrics / Logs / Traces)
   │
   ├─► 1. 预计算缓存 + 防泄漏 Group Split (splits/manifest.json, SHA-256 校验)
   │       ├─ train: 158 (Online Boutique + Sock Shop)
   │       ├─ dev: 33 (未见故障组)
   │       ├─ test_id: 49 (封存未见故障组)
   │       └─ test_cross_system: 120 (封存 68 服务 Train Ticket 跨系统零样本)
   │
   ├─► 2. 只读 6 工具沙箱 (8 步预算 + tool_call_id 证据溯源)
   │       get_topology / detect_anomalies / query_metrics /
   │       search_logs / query_traces / submit_report
   │
   ├─► 3. 教师拒绝采样 + LoRA SFT 冷启动 (#5)
   │       Qwen3.5-122B 采样 669 次 ─► 严格证据校验过滤出 219 条轨迹 (覆盖 75.9% 案例 / 92.3% 故障组)
   │       Qwen3-1.7B LoRA SFT (仅监督 assistant action tokens, mask 全部 tool responses, 8.5 min)
   │
   └─► 4. 难度过滤 + 单卡 24GB 在线多轮 GRPO (#6)
           SFT 8× 难度过滤 (158 ─► 68 高区分度案例, 零方差率 0.63%)
           Dr.GRPO + vLLM colocate (816 rollouts, 51 steps, 15.5 GB 峰值显存, 50% 服务名匿名化)
```

---

## 三域实测结果（3 种子均测）

> 所有实验均按独立评测域报告，未对 `test_id` 与 `test_cross_system` 做跨域平均；`#4/#5/#6` 均为 **Qwen3-1.7B** 本地 vLLM 实测（`seeds = [0, 1, 2]`）。

### 1. 开发集 `dev`（33 案例 × 3 种子 = 99 episodes）

| 实验 | 模型 / 方法 | Overall AC@1 | RE2 AC@1 | RE3 AC@1 | AC@3 | 有效提交率 | RE2 故障类型 | 级联上游误报率 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `#0a` | Anomaly Top-1 启发式 | 30.3% | 29.2% | 33.3% | — | — | — | 3.0% |
| `#0b` | BARO-style 启发式 | 42.4% | 45.8% | 33.3% | — | — | — | 0.0% |
| `#1` | Qwen3.5-122B 固定 SOP (seed 0) | 48.5% | 50.0% | 44.4% | 66.7% | 87.9% | 41.7% | 3.0% |
| `#2` | Qwen3.5-122B Single Agent (seed 0) | 24.2% | 20.8% | 33.3% | 33.3% | 48.5% | 29.2% | 0.0% |
| `#3` | Qwen3.5-122B Two-Stage Multi-Agent (seed 0) | 30.3% | 29.2% | 33.3% | 45.5% | 72.7% | 25.0% | 3.0% |
| `#4` | Qwen3-1.7B Base | 0.0% | 0.0% | 0.0% | 0.0% | 50.5% | 16.7% | 0.0% |
| `#5` | Qwen3-1.7B LoRA SFT | 38.4% | 36.1% | 44.4% | 52.5% | 74.7% | 41.7% | 5.1% |
| **`#6`** | **Qwen3-1.7B SFT + GRPO** | **51.5%** | **48.6%** | **59.3%** | **60.6%** | **80.8%** | **45.8%** | **1.0%** |

- **配对显著性检验（`#6 - #5`）**：Overall **Δ +13.1%（95% CI `[+3.0%, +25.3%]`）**，RE2 **Δ +12.5%（95% CI `[+1.4%, +27.8%]`）**，均不跨 0，统计显著。
- **配对对比启发式（`#6 - #0a`）**：Overall **Δ +21.2%（95% CI `[+2.0%, +44.4%]`，6 例错转对、0 例对转错）**。

### 2. 封存域内测试集 `test_id`（49 未见故障组 × 3 种子 = 147 episodes）

| 实验 | 模型 / 方法 | Overall AC@1 | RE2 AC@1 | RE3 AC@1 | 有效回答 AC@1 | 有效提交率 | RE2 故障类型 | 级联上游误报率 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `#0a` | Anomaly Top-1 启发式 | 51.0% | 55.6% | 38.5% | — | — | — | 0.0% |
| `#0b` | BARO-style 启发式 | 30.6% | 38.9% | 7.7% | — | — | — | 0.0% |
| `#4` | Qwen3-1.7B Base | 0.0% | 0.0% | 0.0% | 0.0% | 42.9% | 8.3% | 0.0% |
| `#5` | Qwen3-1.7B LoRA SFT | 53.7% | 60.2% | 35.9% | 65.3% | 82.3% | 25.0% | 0.0% |
| **`#6`** | **Qwen3-1.7B SFT + GRPO** | **55.8%** | **63.9%** | 33.3% | **66.7%** (RE2 **75.0%**) | **83.7%** | **29.6%** | **0.0%** |

### 3. 封存跨系统零样本测试集 `test_cross_system`（Train Ticket 68 服务，120 × 3 = 360 episodes）

| 实验 | 模型 / 方法 | Overall AC@1 | RE2 AC@1 | RE3 AC@1 | 相对 `#0a` 倍数 | 有效提交率 | RE2 故障类型 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `#0a` | Anomaly Top-1 启发式 | 1.7% | 1.1% | 3.3% | 1.0× | — | — |
| `#0b` | BARO-style 启发式 | 4.2% | 5.6% | 0.0% | 2.5× | — | — |
| `#4` | Qwen3-1.7B Base | 0.0% | 0.0% | 0.0% | 0.0× | 45.6% | 9.6% |
| **`#5`** | **Qwen3-1.7B LoRA SFT** | **8.9%** | **10.7%** | 3.3% | **5.3×** (`[+3.1%, +12.0%]`) | 74.7% | 19.3% |
| **`#6`** | **Qwen3-1.7B SFT + GRPO** | **6.9%** | 8.1% | 3.3% | **4.2×** (`[+1.4%, +10.1%]`) | **78.9%** | **19.6%** |

---

## 典型跨系统纠偏案例与工程复盘

### 跨系统零样本纠偏（Train Ticket 68 服务）
从未在 Train Ticket 上训练过的 1.7B GRPO 模型，成功完成多例多跳证据纠偏：
- **`ts-config-mongo` → `ts-auth-service`**（真值 `ts-auth-service`）：`#0a` 被异常分最高的下游数据库误导；`#6` 通过拓扑与指标对比排除 `ts-config-mongo`，进一步查验 `ts-auth-service` 的内存/延迟/socket 指标并提交带真实 `tool_call_id` 引用的根因报告。
- **`ts-contacts-mongo` → `ts-route-service`**（真值 `ts-route-service`）、**`ts-consign-mongo` → `ts-order-service`**（真值 `ts-order-service`）。

### 诚实复盘：为何跨系统域 `#6` 略低于 `#5`（-1.9%）？
尽管 `#6` 在三域上**有效提交率（+1.4% ~ +6.1%）**与 **RE2 故障类型准确率（+0.3% ~ +4.6%）**全面优于 `#5`，但在 68 服务 Train Ticket 上 AC@1 为 `6.9% vs 8.9%`（95% CI `[-5.4%, +1.3%]`）。结合训练日志与失败归因定位出两个直接原因：
1. **无 KL 正则（`beta=0.0`）的轻度拓扑过拟合**：在 13–15 服务系统上跑满 3 个 GRPO epoch 后，策略更偏好中小拓扑的探索节奏；后续引入轻量 KL 惩罚（如 `beta=0.02`）可有效保持跨拓扑泛化。
2. **大拓扑观测截断瓶颈**：`failure_breakdown` 显示 Train Ticket 上有 **72/360（20.0%）** 属于 `truncated_or_buried`（68 服务拓扑/异常摘要截断），后续可通过分层子图检索进一步突破。

---

## 仓库结构

```text
opssleuth/
├── splits/manifest.json          # 防泄漏三域划分清单（含 SHA-256 校验）
├── src/opssleuth/
│   ├── data/                     # RCAEval 数据审计与 Group Split
│   ├── telemetry/                # 预计算缓存、时间窗口、异常检测与 6 工具实现
│   ├── agents/                   # Fixed SOP (#1)、Single Agent (#2/#4/#5/#6)、Multi-Agent (#3)
│   ├── eval/                     # 断点续跑评测器、防作弊打分器、Cluster Bootstrap、路由与报告汇总
│   ├── observability/            # JSONL 轨迹回放与可选 Langfuse 追踪
│   └── training/                 # 教师采样、SFT、难度过滤、TRL+vLLM 多轮 GRPO
├── scripts/                      # 端到端可执行 CLI 脚本与终端演示回放 (replay_demo.py)
├── docs/single-agent-serving.md  # 本地 vLLM 推理服务配置说明
└── tests/                        # 166+ 单元测试（无 GPU 即可完整运行）
```

---

## 快速开始

### 1. 安装依赖与运行单元测试（无需 GPU）

```bash
uv sync --extra dev
uv run pytest -m "not gpu" -q
```

### 2. 数据准备与预计算缓存

下载公开 [RCAEval](https://github.com/phamquiluan/RCAEval) 数据集到 `data/raw/`，构建预计算缓存并校验划分：

```bash
uv run python scripts/precompute_cache.py --raw-dir data/raw --out-dir data/cache
uv run python scripts/run_baselines.py --split dev
```

### 3. 训练与评测流水线（RTX 4090 24GB 实测配置）

```bash
# 1) 24GB GRPO 冒烟自检
uv run python scripts/smoke_grpo_24gb.py --gpu --model <QWEN3_1_7B_PATH> --out-dir runs/smoke_24gb

# 2) LoRA SFT 冷启动（#5）与权重合并
uv run python scripts/train_sft.py --gpu --model <QWEN3_1_7B_PATH> \
  --accepted runs/phase3/sft-sampling/accepted.jsonl \
  --out-dir runs/phase3/sft --merge-out-dir runs/phase3/sft-merged

# 3) 本地 vLLM 启动（CUDA 13+ 如遇 FlashInfer JIT 编译报错，加 VLLM_USE_FLASHINFER_SAMPLER=0）
VLLM_USE_FLASHINFER_SAMPLER=0 uv run vllm serve runs/phase3/sft-merged \
  --served-model-name qwen3-1.7b-sft --enable-auto-tool-choice \
  --tool-call-parser hermes --port 8000

# 4) SFT 难度过滤（支持可选并发）
GRPO_FILTER_WORKERS=12 uv run python scripts/filter_grpo_cases.py \
  --base-url http://127.0.0.1:8000/v1 --model qwen3-1.7b-sft \
  --checkpoint-id sft-e3 --k-samples 8 --min-hits 1 --max-hits 6 \
  --out-dir runs/phase3/grpo-filter

# 5) 单卡 24GB 在线多轮 GRPO 训练（#6）与权重合并
uv run python scripts/train_grpo.py --gpu --model runs/phase3/sft-merged \
  --selected-cases runs/phase3/grpo-filter/grpo_selected_cases.json \
  --num-epochs 3 --num-generations 4 --grad-accum 16 --beta 0.0 --lr 5e-6 \
  --out-dir runs/phase3/grpo --merge-out-dir runs/phase3/grpo-merged

# 6) 三域评测与正式报告汇总
EVAL_WORKERS=12 uv run python scripts/run_agent_eval.py \
  --exp "#6" --split dev --seeds 0 1 2 --model qwen3-1.7b-grpo \
  --out-dir runs/phase3/dev/live/6
uv run python scripts/build_final_report.py \
  --run-map runs/final_report/run_map.json \
  --split dev --split test_id --split test_cross_system \
  --allow-sealed-test --target-agent "#6" --out-dir runs/final_report
```

### 4. 终端轨迹回放演示

```bash
uv run python scripts/replay_demo.py --trajectories runs/sealed/test_cross_system/live/6/trajectories.jsonl
```

---

## License

MIT
