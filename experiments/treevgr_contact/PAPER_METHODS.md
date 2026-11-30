# TreeVGR 内部干预论文方法的服务器准备

这份说明对应 VRGA、AdaptVis、ARS/RVE、VRR 四项。双对象注意力继续使用独立的 `attention` 方法。AdaptVis 与 ARS/RVE 的 TreeVGR 接入见 [服务器说明](RELATION_ATTENTION.md)，下文保留 LLaVA 作者复现命令以方便对照。

| 方法 | 当前能验证的实验 |
| --- | --- |
| VRGA | 调用固定提交的作者 Qwen2.5-VL 实现，由作者代码定位相关视觉 token 并在生成期重加权。两组使用相同作者模型类和 eager 后端，同时测 A/B 概率校准。 |
| VRR | 复用工作区已有的 Qwen2.5-VL 残差投影实现，将作者的预填充机制接到当前评测入口。比较 SDPA 同后端基线、VRR、同秩和同扰动范数的随机子空间、A/B 概率校准。 |
| AdaptVis | `adaptvis` 用基线 A/B 置信度调度视觉注意力温度，并比较固定温度和配额匹配的随机切换。 |
| ARS/RVE | `ars fit` 在独立开发集拟合接触敏感头，`ars` 的后续评测读取冻结头表，比较目标头与随机头。 |

## VRGA 和 VRR 在同一套题单上试跑

激活 TreeVGR 服务器的 Transformers 4.52.4 CUDA 环境。沿用 `SERVER_EXPERIMENTS.md` 的 `TREEVGR_STUDY`、`VLM_MODEL_ROOT`、`CONTACT_DEV`、`CONTACT_OUT`。使用独立开发集，读取相同原图、提示与权重。VRGA 和 VRR 各自把其基线与干预臂的图像统一限制为最多 1024 个合并后视觉 token，以控制 eager 注意力和 FP32 SVD 的开销。历史基线的图像上限及后端不同，正式归因看每个方法目录下的配对基线。

服务器选择目录克隆作者 VRGA 仓库，将 `VRGA_ROOT` 指向该目录。包内的加载器核对具体模型文件 SHA-256，直接导入该外部文件，原方法的区域定位在预填充读取注意力图。报告中的 `vrga_localized_n` 是成功选出视觉位置的题数。[论文](https://arxiv.org/abs/2603.14184) · [固定作者提交](https://github.com/Ivine11/VRGA/tree/50b07bd9888aaa60f7f779b7c35b3b65feb4de8c)

```bash
git clone https://github.com/Ivine11/VRGA.git "$VRGA_ROOT"
git -C "$VRGA_ROOT" checkout --detach 50b07bd9888aaa60f7f779b7c35b3b65feb4de8c
DIR=experiments/treevgr_contact
python -B -m unittest discover -s "$DIR" -p 'test_internal_methods.py' -v
bash "$DIR/run_server.sh" vrga audit
SMOKE_N=3 bash "$DIR/run_server.sh" vrga smoke
SMOKE_N=3 bash "$DIR/run_server.sh" vrr smoke
```

VRR 的 `alpha=0.4`、`gamma=0.5`，施加于最后一层之前的解码层输出。沿用原有 `adapter.py` 的低秩投影和随机子空间范数匹配。运行后检查逐题 `rank`、`layers_applied` 和 `vrr_applied`。每个方法的输出位于 `$CONTACT_OUT` 内各自的 `vrga` 或 `vrr` 目录。真实模型冒烟通过后，分别执行对应的 `dev`、`freeze`、`test`，再按需要执行 `occlusion` 和已冻结的 `guardrail`。主报告继续包含接触、未接触、困难分组、纠错、改错及图像聚类区间。[VRR 论文](https://aclanthology.org/2026.findings-emnlp.1561/) · [作者投影实现](https://github.com/Jiarker/VRR/blob/d2f7ec0ba54496b216a38e29d64b219f730fe8d2/method/vrr.py)

## AdaptVis 作者侧与 TreeVGR 适配要求

作者的 LLaVA 路线可以在独立环境里启动 `Controlled_Images_A`，由 `--download` 准备公开数据。以下是作者仓库 `run.sh` 的两条工作入口，路径、权重和依赖见固定提交。此处的默认系数用于作者的 Controlled A 设置，TreeVGR 的接触开发集需要单独确定置信度与参数。[论文](https://proceedings.mlr.press/v267/chen25cr.html) · [固定作者命令](https://github.com/shiqichen17/AdaptVis/blob/4b96c543df26c93a60759db6ec6d4c4670b8d062/run.sh)

```bash
export TEST_MODE=True
python main_aro.py --dataset=Controlled_Images_A --model-name=llava1.5 --download --method base --option four
python main_aro.py --dataset=Controlled_Images_A --model-name=llava1.5 --download --method adapt_vis --weight1 0.5 --weight2 1.5 --threshold 0.4 --option four
```

TreeVGR 的提示直接预填了 `<think>`。接入版用第一次生成在 `<answer>` 选 A/B 时的条件置信度调度温度，详见 [AdaptVis 与 ARS/RVE 服务器说明](RELATION_ATTENTION.md)。

## ARS/RVE 作者侧与 TreeVGR 适配要求

作者代码默认使用 LLaVA-1.5-7B 和 MMRel。按固定提交 README 在独立环境中准备模型、数据与 spaCy，然后运行以下两步。[论文](https://aclanthology.org/2026.acl-long.1142/) · [固定作者入口](https://github.com/LandHqzx/ARS-RVE/tree/88b214e341c062875fd8982ebe5663049445f643)

```bash
python attention_statistics_analyzer.py
python Rel_hallucination_llava_MMRel.py
```

TreeVGR 接入版从开发图上的两个对象描述生成接触与分离陈述，并重新测量 Qwen 各头的关系敏感度。题单、冻结与随机头对照见 [AdaptVis 与 ARS/RVE 服务器说明](RELATION_ATTENTION.md)。

本地测试用随机初始化的小型 Qwen2.5-VL 和合成图像张量，已验证 VRGA 经作者模型生成候选位置、VRR 投影及 hook 清理。真实 TreeVGR-7B、GPU 性能及接触准确率由服务器确认。
