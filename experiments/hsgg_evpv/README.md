# HSGG + EVPV：免训练多物体空间关系局部验证与主动纠错

面向 `MultihopSpatial`（聚焦 2-Hop、3-Hop × Ego/Exo）的免训练推理期验证与局部纠错实验包，结合按需 **HSGG**（分层实体定位 + 几何约束 `GA-RF` + 对比关系解码 `GG-CRD`）与局部 **EVPV**（显式视觉依赖清单 + 逐条关系可靠性 $p_j$ + 冲突门控局部重观察修正）。

## 一、给服务器操作人的最简运行流程（一条命令全跑完）

本脚本会自动完成：独立 `.venv` 依赖安装（或自动复用已有 `runs/multihopspatial/.venv`）、内置单测自检、冻结权重与数据集下载校验（含 SHA-256 核对）、5 题冒烟门禁、200 题 6 组主消融、强基座对照、严格离线多卡推理（`HF_HUB_OFFLINE=1`）、逐题落盘断点续跑，以及生成 `ALL_SUMMARY.md` 并打包 `.tar.gz` 压缩包。

```bash
# 一条命令全自动跑完（建议放在 tmux 中执行）
mkdir -p /home/ubuntu/vLM-reasoning && cd /home/ubuntu/vLM-reasoning && export VLM_ROOT_DIR="$PWD" && curl -fsSLo pull-and-run.sh https://raw.githubusercontent.com/21cimu/VLM-Reasoning/hsgg-evpv/pull-and-run.sh && bash pull-and-run.sh hsgg_evpv all
```

- 跑完后直接把终端最后一行提示的 `$VLM_ROOT_DIR/runs/hsgg_evpv/results/all-<时间戳>.tar.gz` 发回即可（不含权重和原图）。
- 中途断线续跑：`RESUME_DIR=$PWD/runs/hsgg_evpv/results/all-<时间戳> bash pull-and-run.sh hsgg_evpv all`。
- 如需无卡提前准备全部权重与数据：`bash pull-and-run.sh hsgg_evpv prepare-all`。

### 计划内实验矩阵

| 优先级 | 命令 | 评测集与模型 | 预期产出与作用 |
| :--- | :--- | :--- | :--- |
| **P0（必跑验收）** | `bash pull-and-run.sh hsgg_evpv smoke` | 5 题 2/3-Hop + `Qwen3-VL-4B-Instruct` | 确认显存、单前向 `GG-CRD` logits、深度估计与 JSON 解析全部正常 |
| **P1（核心主表）** | `bash pull-and-run.sh hsgg_evpv suite` | 冻结 200 题（2H/3H × Ego/Exo 各 50）× 6 组消融 + `Qwen3-VL-4B-Instruct` | 产出完整消融表 `suite_summary.md`（对比 `baseline_only` / `no_crd` / `no_garf` / `no_reobserve` / `global_evpv` / `full`） |
| **P2（强基座增量）** | `MODEL_PRESET=mhs-4b bash pull-and-run.sh hsgg_evpv suite baseline_only,full` | 同批 200 题 + `MultiHopSpatial-Qwen3-VL-4B-Instruct` | 验证在已做过 GRPO 训练的强空间模型上，免训练局部纠错是否仍有净增益 |
| **P3（全量放大）** | `bash pull-and-run.sh hsgg_evpv prepare-full && bash pull-and-run.sh hsgg_evpv full_23hop full` | 全量 3,000 题 2-Hop + 3-Hop | 论文最终主表全量数字（对比 `full_23hop baseline_only`） |

### 常用环境变量与容错操作

| 环境变量 | 说明与示例 |
| :--- | :--- |
| `MODEL_PRESET` | 模型预设：`qwen3-4b`（默认，`Qwen3-VL-4B-Instruct`）、`mhs-4b`（官方 4B，自动复用 `runs/multihopspatial/model-4b`）、`qwen2.5-7b`（自动复用 `/home/ubuntu/projects/vlm/VLM-reasoning/models/Qwen2.5-VL-7B-Instruct`） |
| `MODEL_PATH` | 手动指定本地绝对模型路径（覆盖 `MODEL_PRESET`） |
| `VLM_GPU_COUNT` / `CUDA_VISIBLE_DEVICES` | 控制可见卡与并行分片数，默认最多 4 卡 |
| `RESUME_DIR` | 任务中断后续跑：`RESUME_DIR=$PWD/runs/hsgg_evpv/results/suite-... bash pull-and-run.sh hsgg_evpv suite` |
| `OFFLINE_ONLY=1` | 纯离线校验模式（若已提前拷好权重与图片，不访问外网） |
| `LABLLM_AUTO_STOP=1` | 实验室共享机存在 `labllm` 时自动释放并在退出时恢复 |
| `HF_ENDPOINT` | 内网加速镜像，如 `HF_ENDPOINT=https://hf-mirror.com`（仅 `prepare` 下载阶段生效，推理阶段自动锁定离线） |

## 二、跑完后需要回传的产物

目录位于 `$VLM_ROOT_DIR/runs/hsgg_evpv/results/<实验目录>/`：
1. `suite_summary.md` 和 `suite_summary.json`（套组汇总表）
2. `versions.tsv` 和 `console.log`（版本与运行日志）
3. 每个消融子目录下的 `metrics.json`、`predictions.json`（以及用于误差拆解的 `traces.jsonl`）

## 三、模块结构与本地离线单测（无需 GPU）

```bash
cd VLM-Reasoning/experiments/hsgg_evpv
pytest -v
python eval_hsgg_evpv.py --mode mock_demo --output-dir results/mock_demo
```

| 文件 | 职责 |
| :--- | :--- |
| `prepare_assets.py` | 资产自动下载/复用、SHA-256 校验、冻结 200 题 2-Hop/3-Hop 清单 |
| `run.sh` | 防重入 `flock` 锁、环境管理、内置单测、严格离线推理与 `versions.tsv` 溯源 |
| `eval_hsgg_evpv.py` | 多卡分片、逐题刷盘 `--resume` 断点续跑、6 组 `suite` 调度与汇总表生成 |
| `hsgg_evpv/` | 五阶段核心实现（`schemas`、`geometry`、`checklist`、`hsgg_evidence`、`local_evpv`、`corrector`、`backends`、`pipeline`、`metrics`） |
| `tests/` | 离线单元测试（覆盖 `GA-RF`、`GG-CRD`、Ego 翻转、多实例纠错、断点续跑与套组汇总） |
