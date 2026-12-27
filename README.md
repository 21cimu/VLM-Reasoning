# VLM-Reasoning

视觉推理实验的服务器一键拉取与启动入口。

| 实验 | 入口与说明 |
|---|---|
| MultihopSpatial 官方基线复现 | [experiments/multihopspatial/README.md](experiments/multihopspatial/README.md) |
| **HSGG + EVPV 免训练局部验证与主动纠错（主实验）** | [experiments/hsgg_evpv/README.md](experiments/hsgg_evpv/README.md) |

---

## 一、推荐直接运行的 HSGG + EVPV 实验（拉取即可用）

在服务器任意工作目录（如 `/home/ubuntu/vLM-reasoning` 或数据盘目录）执行以下步骤即可。**所有环境建库、权重与数据集下载校验、离线推理、多卡分片、断点续跑与消融汇总表均由脚本自动完成。**

### 1. 获取启动脚本

~~~bash
mkdir -p /home/ubuntu/vLM-reasoning
cd /home/ubuntu/vLM-reasoning
export VLM_ROOT_DIR="$PWD"
curl -fsSLo pull-and-run.sh https://raw.githubusercontent.com/21cimu/VLM-Reasoning/hsgg-evpv/pull-and-run.sh
~~~

*(该启动脚本已默认锁定 `hsgg-evpv` 分支，无需额外设置分支环境变量；若内网访问 HuggingFace 需代理/镜像，先设置 `HTTP_PROXY`/`HTTPS_PROXY` 或 `HF_ENDPOINT=https://hf-mirror.com`。)*

### 2. 无卡准备 / 资产下载与校验（可选，也可直接进第 3 步）

~~~bash
# 默认下载冻结的 200 题 2-Hop/3-Hop 测试图 + Qwen3-VL-4B-Instruct + Depth-Anything-V2-Small
bash pull-and-run.sh hsgg_evpv prepare
~~~

### 3. 挂卡后按顺序执行（建议在 `tmux` 中运行）

~~~bash
# ① 5 题冒烟验收（核对显存、logits、深度估计与解析错误数为 0）
bash pull-and-run.sh hsgg_evpv smoke

# ② 核心 200 题 2-Hop/3-Hop 六组消融套组（自动依次跑完并生成 suite_summary.md 对比表）
#    包含: baseline_only -> no_crd -> no_garf -> no_reobserve -> global_evpv -> full
bash pull-and-run.sh hsgg_evpv suite
~~~

### 4. 可选扩展实验（主套组跑完有余力再跑）

~~~bash
# 扩展 A：在已训练的 MultiHopSpatial-Qwen3-VL-4B-Instruct 强基座上验证增量纠错（自动复用 runs/multihopspatial/model-4b）
MODEL_PRESET=mhs-4b bash pull-and-run.sh hsgg_evpv suite baseline_only,full

# 扩展 B：全量 2-Hop + 3-Hop（3,000 题）完整对比
bash pull-and-run.sh hsgg_evpv prepare-full
bash pull-and-run.sh hsgg_evpv full_23hop baseline_only
bash pull-and-run.sh hsgg_evpv full_23hop full
~~~

### 5. 内网实验室服务器（`xidian-vlm`）补充参数

- 若服务器上已有 `labllm` 占卡，启动前加 `LABLLM_AUTO_STOP=1`（脚本自动 `labllm stop` 并在退出时 `trap` 恢复 `labllm start`）；
- 若已有 `runs/multihopspatial/{benchmark, model-4b, .venv}`，脚本会**自动复用**，不重复下载；
- 若想直接用服务器已有 `Qwen2.5-VL-7B-Instruct`（如 `/home/ubuntu/projects/vlm/VLM-reasoning/models/Qwen2.5-VL-7B-Instruct`），设置 `MODEL_PRESET=qwen2.5-7b` 即可自动识别；
- 若长任务意外中断，设置 `RESUME_DIR=<之前的结果目录>` 重跑同一条命令，自动从已完成分片与已完成消融续跑；
- 限制卡数：`VLM_GPU_COUNT=2` 或 `CUDA_VISIBLE_DEVICES=0,1`。

### 6. 实验完成后需要传回的结果文件

全部产物位于 `$VLM_ROOT_DIR/runs/hsgg_evpv/results/` 下对应时间戳目录中，打包传回以下文件即可（不含任何权重与图片）：
- `suite_summary.md` 与 `suite_summary.json`（六组消融总对比表）
- `versions.tsv` 与 `console.log`
- 各消融子目录下的 `metrics.json`、`predictions.json`（如需案例复核可一并附带 `traces.jsonl`）

---

## 二、原有 MultihopSpatial 官方复现入口（保持不变）

~~~bash
bash pull-and-run.sh multihopspatial prepare
bash pull-and-run.sh multihopspatial smoke
bash pull-and-run.sh multihopspatial full
~~~

详细说明见 [experiments/multihopspatial/README.md](experiments/multihopspatial/README.md)。
