# TreeVGR 接触实验服务器准备（审查修订版）

使用新的 `CONTACT_OUT` 目录保存修订版结果。修订版增加了题目和运行指纹，并改变了 ReVisiT 的视觉 token 选择范围和几何修正的分数。旧版输出和冻结文件需要用旧版脚本读取。

## 实验设置

| 实验 | 模块和匹配对照 | 能回答的问题 |
|---|---|---|
| ReVisiT | 原版、开发集阈值校准、答案步 ReVisiT、同强度随机视觉 token | 原有视觉表示能否帮助选对最终答案 |
| MoGe-2 | 原版、开发集阈值校准、同一对预测掩码的二维距离对照、MoGe-2 三维分离修正 | 独立估计的三维点图能否减少接触误报 |
| DeepScan | 原版、开发集阈值校准、DeepScan 证据区域、同尺寸随机区域 | 主动搜索局部证据的收益及额外成本 |

三组复用阶段一 `PilotRunner` 的 TreeVGR-7B 权重、确定性解码与答案提取。接触和遮挡继续用阶段一的提示。ReVisiT 只在 `<answer>` 后、原本即将生成受支持的选项 token 时生效。用排名前 16 的候选词和合法选项共同选择最匹配的视觉 token，再只修改合法选项，保留原有最高选项分数与其它 token 分数。中间层图像表示临时保存在主机内存，首轮需检查传输耗时和主机内存峰值。记录 `revisit_tag_seen`、`revisit_applied`、`revisit_changed`、`revisit_vocabulary_n` 及随机对照不可用情况。这是答案步变体，标签和分词造成的非触发会保留在全量分母。 [ReVisiT 论文](https://arxiv.org/html/2506.09522) · [核对的作者源码](https://github.com/bscho333/ReVisiT/tree/2cb0d4c24b4a40cdc94dd6b6e67b3b3454033b8b)

MoGe-2 只处理原版答 A 且生成恰好两个有效不同框的题。用阶段一原有坐标口径转换到原图，通过 SAM 2.1 从预测框获得预测掩码。二维对照和深度修正共享掩码与有效边界筛选。修正分数用两侧邻近边界的相对深度差，另记录三维欧氏距离，避免把二维位移本身计成新增深度证据。掩码质量预测分低于 0.80、两侧重叠明显或有效边界不足时，保持原答。SAM 的质量分无法核验选中的是不是题干所指的实例，单目点图也无法判断藏在后面的接触面。因此修正是一条待验证的分离规则。模型侧不读取真值框或真值掩码。 [MoGe-2 原文](https://arxiv.org/abs/2507.02579) · [权重与许可](https://huggingface.co/Ruicheng/moge-2-vitl-normal) · [SAM 2.1](https://github.com/facebookresearch/sam2)

DeepScan 作为外部对照，沿用作者的 BLIP、SAM 及树搜索，在搜索节点中取原规则的最高末端奖励区域，再用原有 TreeVGR 答完整图与局部图。这里测的是 **DeepScan 搜索前端接 TreeVGR**，区别于作者的多节点答案投票。对照用同尺寸随机区域；无可靠局部时两组使用完整原图。日志单列搜索调用数、耗时和区域坐标。专家服务的显存应另记，报告的显存是 TreeVGR 进程的 CUDA 内存分配峰值。 [DeepScan 论文](https://arxiv.org/html/2603.03857) · [固定作者版本](https://github.com/YChenL/DeepScan/tree/cf4c5a179a81c12986a2b84d54becc847e1ad630)

## 服务器目录和数据

在服务器把压缩包解到 `VLM-Reasoning` 根目录。以下命令假设已激活阶段一环境，沿用 Transformers 4.52.4、CUDA、Flash Attention 2 和 `qwen-vl-utils`。模型不需要重新下载或修改。

| 环境变量 | 填入服务器上的实际位置 |
|---|---|
| `TREEVGR_STUDY` | 阶段一复现包根目录，其中有 `03_datasets/` 和 `04_evaluation_and_analysis/eval_blue2_pilot.py` |
| `VLM_MODEL_ROOT` | 包含 `TreeVGR-7B/` 的权重根目录 |
| `CONTACT_DEV` | 去重后的独立接触开发 JSONL，A 表示接触，B 表示不接触 |
| `CONTACT_OUT` | 写入结果的父目录，可省略，默认 `outputs/treevgr_modules` |
| `CONTACT_REVIEW` | 可选，盲审合并文件，字段为 `id`、`sha256`、`verdict` |
| `GUARDRAIL_MANIFEST` | 可选，独立单物体及常规 VQA 的多选题，沿用原题与选项。可用 `stratum` 指定子集。 |

题单字段沿用已有格式。`image_path` 是相对题单目录或绝对路径。保留 `id`、`question`、`options`（例如逐行写 `A. …`）、`valid_opts`、`gt`、`image_id` 或含来源的 `image_key`。稳定的源图 ID 能捕获另存或压缩后的重复，SHA-256 能捕获不同路径引用的相同文件。其余近重复仍应按源图核对。遮挡、单物体和常规 VQA 回归由 ReVisiT、DeepScan 各自跑原版和干预版。单物体和通用回归采用中性的选择题提示及同一答案解析器，属于内部回归协议，正式对外比较采用相应评测集的官方协议。

如果已有审核过的独立开发题单，直接设 `CONTACT_DEV`。否则可在服务器从 [VSR 的官方 zeroshot 文件](https://github.com/cambridgeltl/visual-spatial-reasoning/tree/master/data/splits/zeroshot) 和 COCO `train2017` 准备候选。脚本只取 `touching` 并剔除 VSR dev/test 和现有 held-out 中出现的源图。VSR 标注是开发用公共标签，建议对歧义题先复核，开发池的规模以服务器实际生成的题单为准。已指定其他常规测试集时，也把该题单追加到 `--held-out`。

```bash
DIR=experiments/treevgr_contact
python "$DIR/prepare_vsr.py" \
  --train "$VSR_ZERO_DIR/train.jsonl" --dev "$VSR_ZERO_DIR/dev.jsonl" --test "$VSR_ZERO_DIR/test.jsonl" \
  --coco "$COCO_TRAIN2017" --out "$CONTACT_DEV" \
  --held-out "$TREEVGR_STUDY/03_datasets/vcoco_contact.jsonl" "$TREEVGR_STUDY/03_datasets/instaorder_occ.jsonl"
```

## 服务器依赖

**ReVisiT** 直接用现有阶段一环境，无额外权重。**MoGe-2** 在复用环境的副本中加入以下依赖，保留原环境。固定在 MoGe 2.0 提交，避开 MoGe-3 的额外编译依赖。SAM 2.1 的 CUDA 扩展可按上游说明选装，本包仅用框提示图像分割。设置 `MOGE_SNAPSHOT` 为公开 `Ruicheng/moge-2-vitl-normal` 中的 `model.pt` 文件，`SAM2_SMALL_CHECKPOINT` 为官方 `sam2.1_hiera_small.pt` 文件。可以把几何模型放到另一张可见 GPU，例如 `GEOMETRY_DEVICE=cuda:1`；这里的卡号是进程内编号。

```bash
python -m pip install 'git+https://github.com/microsoft/MoGe.git@07444410f1e33f402353b99d6ccd26bd31e469e8'
SAM2_BUILD_CUDA=0 python -m pip install 'git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4'
```

**DeepScan** 需要作者的 `lavis` 和 `langsam` 两个专家环境。按 [作者说明](https://github.com/YChenL/DeepScan/tree/cf4c5a179a81c12986a2b84d54becc847e1ad630) 装环境并完成该环境的 LAVIS `[ENC]` 修正。搜索服务原实现加载 `blip_image_text_matching` 的 `large` 配置，首次运行需要 LAVIS 能取得该权重，或预先备好正常缓存。主实验仍用 TreeVGR 环境的模型与处理器。对照阶段一依赖快照，主进程还需要补 `aiolimiter` 和 `shortuuid`。以下 `DEEPSCAN_ROOT` 是预定的新克隆目录。专家只监听同一服务器的回环地址。

```bash
# 这条命令在 TreeVGR 主进程环境运行。
python -m pip install aiolimiter shortuuid
git clone https://github.com/YChenL/DeepScan.git "$DEEPSCAN_ROOT"
git -C "$DEEPSCAN_ROOT" checkout cf4c5a179a81c12986a2b84d54becc847e1ad630

# 在专家环境准备好后，分别在三个服务器终端执行。
conda run --no-capture-output -n langsam python "$DIR/serve_deepscan.py" --root "$DEEPSCAN_ROOT" \
  expert --sam "$SAM2_SMALL_CHECKPOINT" --grounding-dino "$GROUNDING_DINO_SNAPSHOT"
conda run --no-capture-output -n lavis python "$DIR/serve_deepscan.py" --root "$DEEPSCAN_ROOT" \
  blip --tokenizer "$BERT_TOKENIZER_SNAPSHOT"
conda run --no-capture-output -n langsam python "$DIR/serve_deepscan.py" --root "$DEEPSCAN_ROOT" \
  sam --sam-package "$LANGSAM_SAM_PACKAGE" --checkpoint "$SAM2_SMALL_CHECKPOINT"
```

`GROUNDING_DINO_SNAPSHOT` 是 `IDEA-Research/grounding-dino-base` 的本地目录，`BERT_TOKENIZER_SNAPSHOT` 是 `google-bert/bert-base-uncased` 的本地目录。`LANGSAM_SAM_PACKAGE` 是 `langsam` 环境中 `sam2` 包目录。三个命令分别启动 8000、8100、8200；在服务器按可用显存和卡号设置各进程的 `CUDA_VISIBLE_DEVICES`。专家环境与 TreeVGR 的 Python 独立。

## 运行顺序与交付文件

以下命令只供服务器执行。先运行无模型单测，再小批量确认原版与既有 A_full 的答案/框坐标一致，检查 ReVisiT 是否触发、MoGe 几何覆盖率，以及 DeepScan 能否正常返回区域。试跑不选正式超参。运行列表中的 `METHOD` 分别为 `revisit`、`geometry`、`deepscan`，按资源依次执行。

```bash
DIR=experiments/treevgr_contact
python -B -m unittest discover -s "$DIR" -p 'test_experiment.py' -v

bash "$DIR/run_server.sh" "$METHOD" audit
SMOKE_N=3 bash "$DIR/run_server.sh" "$METHOD" smoke
bash "$DIR/run_server.sh" "$METHOD" dev
bash "$DIR/run_server.sh" "$METHOD" freeze
# 检查 frozen.json 中的 development_report，再决定是否执行正式测试。
bash "$DIR/run_server.sh" "$METHOD" test

# METHOD 为 revisit 或 deepscan 时，补测遮挡或已冻结的多选回归题单。
bash "$DIR/run_server.sh" "$METHOD" occlusion
bash "$DIR/run_server.sh" "$METHOD" guardrail
```

冻结脚本只在开发集选择概率偏置和几何阈值，包含不改答案的空阈值。正式测试核对方法配置及源图不交叉。输出 `smoke.jsonl`、`dev.jsonl`、`frozen.json`、`test.jsonl` 和 `test.report.json`。评测按接触、未接触、`hard_iou_gt0`、`near_gap` 等报告准确率、纠错与改错，以及图像聚类的配对 95% 区间。需要复核 V-COCO 动作代理标签时，另报人工可判子集。先验证方法优于概率校准和匹配对照，再解释正式集变化。

同一输出只有一个写进程。续跑和合并会核对题干、选项、标签、数据分组、原图和运行指纹。运行指纹覆盖本次源码、阶段一入口、配置文件、权重文件的大小与修改时间及主要运行库版本。完整权重没有逐字节计算哈希，DeepScan 三个专家进程的权重单独记录。直接调用 `experiment.py run` 可使用 `--num-shards` 与 `--shard-id` 对各分片分开写文件，评分按 `--predictions` 合并，拒绝漏题或重复题。报告文件写入后保留不覆盖。DeepScan 随机区域是同尺寸视觉输入对照，区域搜索成本由两组共享记录。`stats.search_seconds` 是实际搜索开销。具备干预条件的数量与最终改答案的数量分别报告。

MoGe-2 的候选反证可再用 [MessyKitchens](https://messykitchens.github.io/datalab/) 单图评测检查。网格只用于给物体对建立独立标签与审核场景，不作为模型输入。正式图像题单、三维标注和权重由服务器提供，实验包只包含代码和说明。
