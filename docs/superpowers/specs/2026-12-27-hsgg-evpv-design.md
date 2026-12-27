# HSGG + EVPV 免训练多物体空间关系局部验证与主动纠错设计文档

> **日期**：2026-12-27  
> **位置**：`VLM-Reasoning/experiments/hsgg_evpv/`  
> **目标数据集**：`MultihopSpatial`（优先覆盖 2-Hop、3-Hop × Ego/Exo，兼容 1-Hop 基准对照）  
> **核心组合**：按需 HSGG（视觉证据构造）+ 局部 EVPV（逐条关系验证）+ 冲突门控局部重观察与修正  
> **预留扩展**：`SceneAlign`（步骤-子图对齐）与 `RelPRM`（关系扰动与证据敏感性评测）

---

## 1. 背景与设计目标

现有视觉过程验证（如 EVPV）在多物体空间推理上有三个局限：
1. 约束提取器依赖蒸馏训练且面向数学几何题，无法免训练迁移到开放场景空间关系；
2. 仅计算单一轨迹级全局可靠性分数 $r$，只能用于 Best-of-$N$ 被动重排，无法定位哪一条具体空间关系出错；
3. 前期在 `MultihopSpatial` 上的提示词对照实验（200 题配对）表明，无差别提示改写仅修好 `3/100` 定位失败题，却造成 `6` 道原本答对题回退，且 `21/36` 的定位错误源自同类多实例混淆。

**核心目标**：
- **免训练**：完全冻结基础 VLM 权重，仅在推理期执行验证与局部纠错；
- **局部验证**：将 EVPV 的全局可靠性拆解为每条空间关系声明独立的局部可靠性 $p_j \in [0, 1]$ 与三态判定（`SUPPORTED / CONFLICT / UNCERTAIN`）；
- **主动纠错与防回退门控**：无冲突早退保留初版输出；仅对冲突关系裁剪局部 ROI + 编号框（SoM）重新观察，并只重写受影响的推理步骤、选项与目标框；
- **统一评测与可消融**：复用 `MultihopSpatial` 官方 `MCQ Accuracy / Acc@50IoU / Avg. IoU` 口径，额外统计 `2hop/3hop × ego/exo` 分层指标及 `Repair / Regression` 净增益，支持逐模块消融。

**非目标（首版范围边界）**：
- 不微调或训练任何 VLM / PRM / 约束提取器权重；
- 首版不实现 `SceneAlign` 的 DPO 训练和 `RelPRM` 的图像编辑数据集构造，仅在数据结构和日志中输出标准子图三元组与逐条得分接口，供下一阶段直接对接。

---

## 2. 方案对比与选型

| 决策点 | 备选方案 | 选定方案与理由 |
| :--- | :--- | :--- |
| **HSGG 证据提取粒度** | A. 清单驱动的按需 HSGG（On-Demand）<br>B. 全图 3 层 BHEP + 全对 GG-CRD 预构建 | **选 A**：原版全图 HSGG 单图耗时 ~61.3s 且背景边噪声大；按需模式仅围绕题目、选项与初版清单实体展开，单题延迟降至数秒级，并天然对齐推理相关子图。 |
| **实体定位与深度后端** | A. VLM 原生接地 + 轻量 `Depth Anything V2`（预留外接检测器接口）<br>B. 强绑定 `LLMDet + Depth Anything V3` | **选 A**：`Qwen3-VL` 在 `MultihopSpatial` 原生定位 `Avg. IoU ≈ 70%`，且现有环境 `transformers==4.57.0` 可原生跑 `Depth Anything V2`；保留 `DetectorBackend` 协议随时可插拔 `GroundingDINO / LLMDet`。 |
| **冻结主基座与 GG-CRD 接口** | A. 本地 HuggingFace Transformers（原生 logits）<br>B. 黑盒 API 提示词近似 | **选 A**：`GG-CRD` 必须访问 token 级 logits 对比 Expert 与 Amateur 分布；统一支持 `Qwen3-VL-4B-Instruct`（通用零样本）、`MultiHopSpatial-Qwen3-VL-4B-Instruct`（已固定权重）与 `Qwen2.5-VL-7B-Instruct`。 |

---

## 3. 五阶段端到端流水线

```text
[图像 I + 问题 q + 选项]
        │
        ▼ (Stage 1: checklist.py)
冻结 VLM 生成分步推理 + EVPV 显式视觉依赖清单 {v_j} + 初版 (Answer, BBox)
        │
        ▼ (Stage 2: hsgg_evidence.py)
按需 HSGG 构造局部视觉证据：
  1) BHEP: 定位清单/选项实体（支持多实例），按需局部裁剪补全属性
  2) GA-RF: 单目深度 + 2D 中心/尺度计算 d_final = d_raw * psi_ij (tau=0.3) 与几何线索
  3) GG-CRD: 局部联合图 Expert logits vs 纯框+深度 Amateur logits 对比解码 (alpha=1.0, beta=0.1)
        │
        ▼ (Stage 3: local_evpv.py)
逐条关系独立计算局部可靠性 p_j = Fuse(p_entity, p_geom, p_crd) -> SUPPORTED / CONFLICT / UNCERTAIN
        │
        ├── 无冲突 (Conflict Gate 早退) ─────────────────────────────► 输出初版 (Answer, BBox)
        │
        ▼ 存在 CONFLICT (Stage 4 & 5: corrector.py)
针对冲突关系裁剪高分辨率联合 ROI + 彩色编号框 (SoM) -> 冻结 VLM 局部重观察
        │
        ▼
回填复核证据 -> 仅修正冲突步骤及下游结论 -> 输出最终 (Answer, BBox) + 完整可追溯日志
```

### 3.1 关键公式与实现口径

1. **坐标与 IoU 统一口径**（与 `MultihopSpatial` 官方 `benchmark_qwen.py` 对齐）：
   - 内部统一使用归一化 `xyxy`（`[x1, y1, x2, y2] ∈ [0, 1]^4`）；
   - GT `bbox`（像素 `[x, y, w, h]`）按原图 `(W, H)` 转为 `[x/W, y/H, (x+w)/W, (y+h)/H]`；
   - Qwen 输出 `[x1, y1, x2, y2]`（`[0, 1000]` 标度）除以 `1000.0` 转归一化坐标。
2. **HSGG 几何感知过滤（`GA-RF`）**：
   $$d_{\text{raw}} = \frac{\|m_i - m_j\|_2}{\sqrt{H^2 + W^2}} + \frac{|z_i - z_j|}{\Delta Z}, \quad \psi_{ij} = \frac{\delta_{ij}}{\delta_{ij} + \frac{1}{2}(s_i + s_j)}, \quad d_{\text{final}} = d_{\text{raw}} \cdot \psi_{ij}$$
   其中 $m_i, s_i, z_i$ 分别为实体的像素中心、框对角线长度与框内中位相对深度，$\delta_{ij} = \|m_i - m_j\|_2$，默认过滤阈值 $\tau = 0.3$。同时基于 2D/3D 几何直接导出方向与距离序线索（对于 `ego` 视角，先结合参考人朝向判定是否翻转左右/前后）。
3. **HSGG 几何引导对比关系解码（`GG-CRD`）**：
   - 将待验关系的对比谓词集合（例如 `left of / right of / aligned`、`in front of / behind / same depth`、`closer / farther` 等）编码为单 token 选项字母（`A, B, C, ...`），从而**单次前向**精确提取：
     - Expert logits $L_{\text{ex}} = \text{Logit}_\theta(\cdot \mid I_{so}, x_q)$（输入为两实体联合裁剪图）；
     - Amateur logits $L_{\text{am}} = \text{Logit}_\theta(\cdot \mid x_{\text{geom}}, x_q)$（仅输入框坐标、相对深度和类别标签，无视觉像素）。
   - 自适应可行域与对比分布（默认 $\alpha = 1.0, \beta = 0.1$）：
     $$V_{\text{apc}} = \{y \mid P_{\text{ex}}(y) \ge \beta \max_w P_{\text{ex}}(w)\}, \quad P_{\text{crd}}(y) = \text{softmax}\!\Big(\mathbb{I}[y \in V_{\text{apc}}]\big(L_{\text{ex}}(y) + \alpha(L_{\text{ex}}(y) - L_{\text{am}}(y))\big)\Big)$$
4. **局部 EVPV 逐条可靠性 $p_j$ 与冲突判定**：
   - 对每条声明 $v_j$ 独立产出三路分数：实体/属性接地一致性 $p_{\text{ent}}$、几何/深度一致性 $p_{\text{geom}}$、`GG-CRD` 对比支持度 $p_{\text{crd}}$；
   - 加权聚合得到 $p_j \in [0, 1]$，并施加**反义冲突否决**（若几何硬约束或 `GG-CRD` 明确支持其反义关系，则强制判为 `CONFLICT`）：
     - $p_j \ge \tau_{\text{ok}}$（默认 `0.65`）且无反义否决 $\Rightarrow$ `SUPPORTED`；
     - $p_j < \tau_{\text{conflict}}$（默认 `0.45`）或触发反义/多实例否决 $\Rightarrow$ `CONFLICT`；
     - 其余 $\Rightarrow$ `UNCERTAIN`。
   - 同时保留候选级几何均值 $r_{\text{global}} = \exp(\frac{1}{M}\sum_j \log(\epsilon + p_j))$ 用于“全局 vs 局部”消融对比。
5. **冲突门控与局部重观察纠错**：
   - 仅当存在 `CONFLICT`（或配置开启高风险多实例 `UNCERTAIN`）时触发 Stage 4–5，每次最多重观察 `max_reobserve_claims`（默认 2）条最严重冲突，避免长链发散和过度干预；
   - 重观察输入为冲突实体对（及比较类题目的候选实体）的带边缘扩充裁剪图，并在图上绘制高对比度编号框 `[1] ... [2] ...`；
   - 修正步要求冻结 VLM 严格结合初版步骤与局部复核结论输出修订后的推理、`Answer: (X)` 与 `Bounding Box: [x1, y1, x2, y2]`。

---

## 4. 目录结构与扩展钩子

```text
VLM-Reasoning/experiments/hsgg_evpv/
├── README.md
├── run.sh                       # 服务器入口（prepare / smoke / dev / full）
├── eval_hsgg_evpv.py            # CLI 与多卡分片评测入口
├── hsgg_evpv/
│   ├── __init__.py
│   ├── schemas.py               # 数据结构、序列化与 SceneAlign/RelPRM 钩子字段
│   ├── geometry.py              # 坐标变换、IoU、GA-RF、GG-CRD、2D/3D/Ego 几何验证
│   ├── checklist.py             # Stage 1: EVPV 提示词、JSON 解析与遗漏兜底提取
│   ├── hsgg_evidence.py         # Stage 2: 按需 BHEP + GA-RF + GG-CRD 证据构造
│   ├── local_evpv.py            # Stage 3: 逐条关系局部验证与冲突归因
│   ├── corrector.py             # Stage 4-5: 冲突门控、SoM ROI 裁剪重观察与局部修正
│   ├── backends.py              # Qwen-VL / DepthAnythingV2 真实后端 + 确定性 Mock 后端
│   ├── pipeline.py              # 端到端编排与消融配置
│   └── metrics.py               # 官方指标 + hop×view 分层 + Repair/Regression 统计
└── tests/
    ├── test_geometry_and_crd.py # GA-RF、GG-CRD、IoU 与 Ego 视角单测
    ├── test_checklist_and_evpv.py # 清单解析、遗漏兜底与逐条冲突判定单测
    └── test_pipeline_e2e.py     # 无冲突早退、2-Hop/3-Hop 冲突修复、多实例与消融端到端单测
```

**预留扩展接口**：
- **SceneAlign 对接**：每题 `PipelineTrace` 中直接保存 `step_subgraph_map`（每一步 `step_index` 对齐的局部场景子图三元组列表），后续只需在 `local_evpv.py` 接入子图结构对齐分即可；
- **RelPRM 对接**：`local_evpv.py` 暴露纯函数接口 `verify_claim_with_evidence(claim, evidence)`，后续做关系扰动（如互换主客体、替换谓词、掩码关键证据）时可直接复算 $\Delta p_j$ 验证证据敏感性。

---

## 5. 验证计划与验收标准

1. **离线单测（本机即时执行）**：
   - 验证 `compute_iou` 与真实基线记录（`id=2752, IoU=0.2188`）逐位一致；
   - 验证 `GA-RF` 尺度自适应公式（大物体远距离保留、小物体远距离剪枝）与 `GG-CRD` 抑制幻觉先验（Amateur 高分但 Expert 低分的关系被拉低）；
   - 验证端到端 4 类场景（无冲突早退、2-Hop 空间关系冲突修复、3-Hop Ego 视角翻转修复、多实例定位歧义修复）及全部消融模式。
2. **GPU 冒烟与对照实验（上卡后执行）**：
   - `smoke`：5 题核对显存、logits 提取、ROI 裁剪、解析错误率为 0；
   - `dev`：在 `MultihopSpatial` 的 `2hop + 3hop` 分层抽样集（建议 200 题，覆盖 Ego/Exo 与高低 IoU）上对比四组消融：`Baseline` → `+HSGG+EVPV(no_crd)` → `+HSGG+EVPV(no_reobserve)` → `Full HSGG+EVPV`，重点检验 `Acc@50IoU` 净提升与 `Repair > Regression`。
