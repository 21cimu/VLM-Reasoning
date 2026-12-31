# VLM-Reasoning

视觉推理实验的服务器一键拉取与启动入口。

| 实验 | 入口与说明 |
|---|---|
| MultihopSpatial 官方基线复现 | [experiments/multihopspatial/README.md](experiments/multihopspatial/README.md) |
| **HSGG + EVPV 免训练局部验证与主动纠错（主实验）** | [experiments/hsgg_evpv/README.md](experiments/hsgg_evpv/README.md) |

---

## 一、推荐直接运行的 HSGG + EVPV 实验（一条命令全自动跑完）

在服务器任意工作目录（推荐 `tmux` 中）执行这一条命令即可。**自动完成环境配置、单测自检、权重与数据集下载校验、5 题冒烟门禁、200 题 6 组主消融、强基座对照，并在结束后自动生成总报告 `ALL_SUMMARY.md` 与可直接发回的 `.tar.gz` 压缩包：**

~~~bash
mkdir -p /home/ubuntu/vLM-reasoning && cd /home/ubuntu/vLM-reasoning && export VLM_ROOT_DIR="$PWD" && curl -fsSLo pull-and-run.sh https://raw.githubusercontent.com/21cimu/VLM-Reasoning/hsgg-evpv/pull-and-run.sh && bash pull-and-run.sh hsgg_evpv all
~~~

*(该启动脚本已默认锁定 `hsgg-evpv` 分支；若实验室共享机存在 `labllm` 占卡，把最后一段改为 `LABLLM_AUTO_STOP=1 bash pull-and-run.sh hsgg_evpv all`；若内网访问 HuggingFace 需代理/镜像，前面加 `HTTP_PROXY`/`HTTPS_PROXY` 或 `HF_ENDPOINT=https://hf-mirror.com`；如只想跑 `Qwen3-VL-4B` 主消融不跑强基座对照，加 `SKIP_MHS_4B=1`。)*

跑完后终端最后一行会直接打印压缩包路径（例如 `$VLM_ROOT_DIR/runs/hsgg_evpv/results/all-<时间戳>.tar.gz`，不含权重与原图），直接把那**一个 `.tar.gz` 文件**发回即可。

### 如需分步执行或无卡提前准备

~~~bash
# 仅下载校验全部模型与 200 题数据（无卡节点可用）
bash pull-and-run.sh hsgg_evpv prepare-all

# 单独跑冒烟 / 单独跑 6 组主消融 / 单独跑 3,000 题全量 2-Hop+3-Hop
bash pull-and-run.sh hsgg_evpv smoke
bash pull-and-run.sh hsgg_evpv suite
bash pull-and-run.sh hsgg_evpv prepare-full && bash pull-and-run.sh hsgg_evpv full_23hop full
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
