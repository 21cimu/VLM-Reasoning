# TreeVGR-7B 双对象注意力实验

在 TreeVGR 生成 `<think>` 内容时，对两个预测对象的图像 token 施加注意力偏置。实验比较目标区域、相同预算的背景 token，以及答案步 ReVisiT。使用同一 TreeVGR-7B 检查点、处理器、原图、提示和确定性解码。

| 组别 | 实际改动 |
| --- | --- |
| `baseline` | 同后端的 TreeVGR 基线，输出原答与预测框。 |
| `attention` | 将基线的两个预测框映射到 Qwen 合并后的图像网格。两个框各抽取等量互不重叠的 token，每个对象最多 64 个。 |
| `attention_random` | 从两个框以外按固定种子抽取等量图像 token。两组使用同样的触发条件、层、头和偏置强度。背景对照约束 token 预算，空间形状可以不同。 |
| `revisit` | 使用已有的答案步 ReVisiT 作为输出层对照。 |

目标和背景两组在解码器后半段每隔一层对偶数编号的头施加 `+1.0` 的 softmax 前偏置。首轮固定这些设置，目标框来自同一题的基线生成。预填充照常进行，读到 `</think>` 或 `<answer>` 时即停止额外偏置，之前生成的推理与 KV 缓存继续传给后续步骤。框数、网格映射或背景预算不满足时，该题计入全量分母并记录跳过原因。目标与背景注意力各需要一次额外生成，两组共享首轮定位输出。

四组使用 Transformers 4.52.4 的 Qwen2.5-VL SDPA 与动态 KV cache。此前历史阶段一结果使用 Flash Attention 2。正式解释收益用本次的 SDPA 基线，同时用已缓存的历史 Flash Attention 输出核对同题基线差异。这个实现使用 Qwen 的原生注意力入口，干预方式参考 VRGA 的研究问题。 [VRGA 论文](https://arxiv.org/abs/2603.14184)

## 在服务器执行

将压缩包解到 `VLM-Reasoning` 仓库根目录，在阶段一 CUDA 环境执行。设置 `TREEVGR_STUDY` 为阶段一数据工程路径，`VLM_MODEL_ROOT` 为包含 `TreeVGR-7B` 的本地权重目录，`CONTACT_DEV` 为带正负样本的独立开发题单，`CONTACT_OUT` 使用一个新的输出目录。可选 `CONTACT_REVIEW` 指向已人工核查的接触标签 JSONL，`GUARDRAIL_MANIFEST` 指向冻结的单物体或通用回归题单。完整清单约定见 `SERVER_EXPERIMENTS.md`。

```bash
DIR=experiments/treevgr_contact
python -B -m unittest discover -s "$DIR" -p 'test_pair_attention.py' -v
bash "$DIR/run_server.sh" attention audit
SMOKE_N=3 bash "$DIR/run_server.sh" attention smoke
```

先核对 `attention/smoke.jsonl` 每题输出四组。选两框能分开的题确认目标和随机组 `attention_applied` 为真，`attention_tokens` 数量相等，`attention_cells` 无交集，`attention_steps` 大于零。查看 `attention_reason` 可以区分缺框和网格上无法分开。核对基线答案、无效回答、框坐标、显存和耗时。若前三题全部缺框，增加 `SMOKE_N` 后用同一目录续跑。

```bash
bash "$DIR/run_server.sh" attention dev
bash "$DIR/run_server.sh" attention freeze
bash "$DIR/run_server.sh" attention test
bash "$DIR/run_server.sh" attention occlusion
# 设置了 GUARDRAIL_MANIFEST 时运行以下回归。
bash "$DIR/run_server.sh" attention guardrail
```

开发阶段先查看 `attention/frozen.json` 的 `development_report`。冻结规则沿用现有脚本，注意力参数固定，独立开发集拟合概率校准对照。测试报告包含全量及可干预子集、接触和未接触、`hard_iou_gt0`、`near_gap`、纠错与改错、源图聚类配对 95% 区间，以及四组成本。归因时重点看 `attention_vs_attention_random`、`attention_vs_calibrated` 和 `attention_vs_revisit`。

本地验证使用合成输入和随机初始化的小型 Qwen2.5-VL。实际 7B 检查点、CUDA 后端和真实题单留待服务器验证。
