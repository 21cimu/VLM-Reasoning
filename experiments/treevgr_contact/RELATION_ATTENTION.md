# AdaptVis 与 ARS/RVE 的 TreeVGR 接触实验

这两条路线沿用 TreeVGR-7B 的原图、提示、权重、确定性生成和答案解析。每个方法内全部实验臂使用相同的模型后端，统一限制为至多 1024 个合并后视觉 token。AdaptVis 用 SDPA，ARS/RVE 用 eager。旧实验可能使用不同的视觉分辨率或后端，收益以各方法自己的同后端基线为参照。

## AdaptVis

第一次按原版流程生成，在 `<answer>` 实际选择 A/B 时读取对应 logits。置信度为 `sigmoid(abs(logit_A - logit_B))`，表示仅在两个选项内归一化的置信度。匹配不到有效答案 token 时，动态方法保留原结果并计入覆盖率。原论文的基础模型从首个生成步取置信度，TreeVGR 版改用答案步作为第二遍生成的调度信号。[论文](https://proceedings.mlr.press/v267/chen25cr.html) · [作者实现](https://github.com/shiqichen17/AdaptVis/tree/4b96c543df26c93a60759db6ec6d4c4670b8d062)

第二遍生成的模型权重相同。预填充在视觉 token 的 K 投影上乘 `0.5`（平滑）或 `1.5`（锐化），从而在注意力 softmax 前缩放与这些 key 对应的点积。每题保存两条固定温度生成轨迹，冻结和评估时分别按阈值选出其中一条。因此固定温度与自适应条件共享同一组缓存预测，真实实现自适应时只需再走被选中的一遍。

置信度阈值只用独立开发集选择，目标是平衡准确率，并与基线概率校准分开。随机对照用固定种子在可判题之间打乱平滑和锐化的选择，保持两种温度的总调用配额及缺置信度的回退题不变。报告保留固定平滑、固定锐化、动态与匹配随机四种比较，另列两种温度的选择次数和回退数。动态评测适用于 A/B 接触、遮挡和二选一回归题。

## ARS/RVE

在独立开发题单上拟合注意力头。每行 `ars_objects` 提供同一图中两个不含接触结论的对象描述，例如 `["the left cup", "the right cup"]`。代码构造一对共享原图、对象和提示模板的关系询问，只替换“直接物理接触”与“物理分离”。按论文归一化 Frobenius 距离测量最后一个提示查询的视觉注意力变化。同一源图有多个问题时先在图内均值，再跨图均值。每层冻结敏感头、低分背景头及同数量的随机候选头。领域适配依据 ARS/RVE 论文的度量与增强公式。[论文第 3 节](https://arxiv.org/html/2605.11808#S3) · [作者实现](https://github.com/LandHqzx/ARS-RVE/tree/88b214e341c062875fd8982ebe5663049445f643)

在解码时，从各层敏感头的视觉 logits 选出位置，先排除背景头得分最高的区域，再从其余位置选固定的 5% token，用正向绝对值增量增强这些位置。随机头臂保留背景头、token 数和偏置强度。预填充及已有的因果屏蔽保留。与原论文用两个 top-m 掩码做差相比，固定预算使目标头和随机头的单步比较更直接。`heads.json` 记录模型和代码指纹、开发源图标识与图像散列。测试运行拒绝与拟合题单或冻结开发题单有图像重合的输入。

## 服务器命令

激活已有 CUDA 和 Transformers 4.52.4 环境，设置 `TREEVGR_STUDY`、`VLM_MODEL_ROOT`、`CONTACT_DEV`，并为这版代码使用新的 `CONTACT_OUT`。环境变量和题单约定见 `SERVER_EXPERIMENTS.md`。已有独立开发题单时，可以通过 `ARS_FIT_DEV` 提供带对象描述的独立接触拟合题单，省略时使用 `CONTACT_DEV`。只有 ARS 拟合题需要 `ars_objects`。使用 VSR 时可重新运行 `prepare_vsr.py`，现在会从官方 VSR 的 `subj` 和 `obj` 保留可用的对象描述。若两个对象同名，需在拟合题单给出能区分实例的描述。

```bash
DIR=experiments/treevgr_contact
python -B -m unittest discover -s "$DIR" -p 'test_relation_attention.py' -v
bash "$DIR/run_server.sh" adaptvis audit
bash "$DIR/run_server.sh" ars fit
SMOKE_N=3 bash "$DIR/run_server.sh" adaptvis smoke
SMOKE_N=3 bash "$DIR/run_server.sh" ars smoke
```

`ars fit` 在 `$CONTACT_OUT/ars/heads.json` 写一次完整头表。两组 smoke 逐题检查 `visual_keys_scaled`、`rve_layer_calls` 和基线 `margin`。确认真实 7B 的 token 映射、答案可解析率及显存再启动开发评测。

```bash
for method in adaptvis ars; do
  bash "$DIR/run_server.sh" "$method" dev
  bash "$DIR/run_server.sh" "$method" freeze
done

# 审阅每个 frozen.json 的 development_report 后再决定正式测试。
bash "$DIR/run_server.sh" adaptvis test
bash "$DIR/run_server.sh" ars test
bash "$DIR/run_server.sh" adaptvis occlusion
bash "$DIR/run_server.sh" ars occlusion
# 设置 GUARDRAIL_MANIFEST 后可以检查单物体和通用 VQA。
bash "$DIR/run_server.sh" ars guardrail
```

本地用随机初始化的小型 Qwen2.5-VL 和合成图像验证。真实 TreeVGR-7B、CUDA 环境、开发头分数及正式准确率由服务器产生。
