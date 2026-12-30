# 实验 15｜Gemma 为什么能换领域，却经不起换问法？

**交给 Gemini 执行。** 仅做 Gemma 4 E2B-it，沿用实验 14 的单行 Quartz 微调。先用旧补丁复现，再用相反问法训练两枚对照补丁。先完成并冻结代码、数据和判据，再跑留出集。本文是方案，尚无实验 15 模型结果。

## 一、这次要分清的三件事

[实验 14 独立复核](14_independent_review.md)中，只用 Yelp 训练，T1 的 AUROC 在 Yelp、Amazon、IMDb 分别提高 .196、.147、.124。换成 T2 分别下降 .027、.130、.163。Yelp 的下降区间跨零。T1 与 T2 同时改了评论位置、指令和标签列举顺序，旧结果无法定位原因。另一个线索是 Gemma 在真标签和乱标签训练后，与原有判断的相关性几乎一样。

| 问题 | 关键比较 | 能回答什么 |
|---|---|---|
| 15A 优势跟着训练格式走吗 | 用 T1 训练和用 T2 训练，互换测试，减去各自乱标签对照 | 区分训练格式依赖与 T1 天生更容易 |
| 15B 到底改了什么才失效 | 同一评论只改一个因素，再测反编码、换字母、换答案前缀和直接情感词 | 定位对位置、措辞和答案编码的依赖 |
| 15C 补丁是否利用底座中本来可读出的情感信息 | 在从未打补丁的模型里确定一个情感方向，冻结它，定向干预并与等幅无关方向对比 | 检查补丁带来的增益是否依赖这一既有信号 |

两种解释可以同时成立。例如，补丁可能只在熟悉的答题格式下把底座情感信息接到数字输出上。不要把「依赖格式」直接写成「没用到已有能力」。单看微调后的准确率、探针相关性或分差大小，均不足以证明内部机制。

## 二、执行环境与资料

在仓库根目录新建 `experiments/15_gemma_format/`、`data/15_gemma_format/`、`results/15_gemma_format/`。全程本地，保留旧文件，不写回底座，不推送。依次阅读：

- [14 方案](14_ple_existing_capability.md)、[原始报告](../results/14_ple_capability/report.md)、[数据构造器](../experiments/14_ple_capability/01_build_dataset.py)、[14 的训练和推理](../experiments/14_ple_capability/03_run_model.py)、[评分](../experiments/14_ple_capability/02_score_and_report.py)、[Gemma 适配器](../experiments/10_cross_arch/model_adapters.py)。
- 单卡 32 GiB，沿用原 Python 环境、BF16 文本模型、`load_adapter("gemma4")`、batch=1、eval 模式、关闭 KV cache 与生成。保留原 PLE 的 embed_scale。只训练 `("gemma4_ple",97198)` 的 8,960 维 FP32 增量。禁止顺手训练答案词、主干、分类头或其他行。
- 只读加载 `results/14_ple_capability/gemma4/` 下的旧补丁，用 weights_only=True。R1 为 patch_A_real.pt，SHA-256 为 `7c336c955e54c8ccd331800642b9f9d3533cbb5745e879364c64bd2dd871c2bc`。S1 为 patch_A_shuffle.pt，SHA-256 为 `8c4be461c19c8801ef2f70dc4e8fcc0dbf8e211519a34e886cd382178ef18ba2`。
- 先对实验 14 原校准集 64 条的 T1、T2，分别回放 Base、R1、S1 共 384 条。对齐旧 `14a_calib_records.jsonl`，核对候选 ID、提示 ID 哈希、logits 和全词表首选。确定性路径应一致，若分差超出重复 Base 数值噪声加 1e-5，先查模型、精度、BOS、空格与补丁缩放。确实无法匹配时在同一环境重训 R1/S1 并保留两版记录，把同环境四补丁比较标成重建，不能混用结果。

## 三、同一批真实文本，独立留出

复用 [UCI 原数据](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences)和 `data/14_ple_capability/study14_splits.json`。调用 14 的 load_cleaned_texts_from_cache()，核对原始 ZIP 和第 14 轮清单。旧 128 条 Yelp 训练及原有 16×8 分组、校准 64 条保持不变。旧测试集只供历史对照，不参与本轮主检验。

下列代码固定新样本。H 为小写十六进制 SHA-256，输入 UTF-8，无末尾换行。行号及清洗沿用 14，不对 IMDb 使用 splitlines()。旧 14B 的评论均已包含在排除范围内。

~~~python
import hashlib
H = lambda s: hashlib.sha256(s.encode("utf8")).hexdigest()
a = splits["14A"]
old = {x["id"] for g in a["train_groups"] for x in g["items"]}
old.update(x["id"] for x in a["calib"])
old.update(x["id"] for group in a["test"].values() for x in group)
assert len(old) == 704
probe_ids, test_ids = [], []
for dom in ["yelp", "amazon_cells", "imdb"]:
    for y in [0, 1]:
        ids = sorted([i for i,x in rows.items() if i not in old and
                      x["domain"] == dom and x["label"] == y], key=lambda i:H("15|"+i))
        ids = ids[:192 if dom=="yelp" else 64]
        print(dom, y, H("\n".join(ids))[:16])
        if dom == "yelp":
            probe_ids.extend(ids[:64])
            test_ids.extend(ids[64:])
        else:
            test_ids.extend(ids)
assert len(set(probe_ids+test_ids)) == 640
~~~

| 域 | 负/正清单哈希前 16 位 | 用途 |
|---|---|---|
| Yelp | 87fdc490f76b885a / 938922a1b67f3888 | 128 条只确定底座方向，另 256 条独立主测 |
| Amazon | 77ba3ae3a9be083c / 901d411accd5ede0 | 128 条域外复核 |
| IMDb | f5cc6f2c0ca9db1a / b9dc837a32455c45 | 128 条域外复核 |

核对与训练、方向集、校准及旧测试不相交。按 14 的字符 5-gram Jaccard ≥.8 标记近重复，主表保留，另报剔除后的敏感性。方向集不能用于训练补丁、挑题、挑层或调参。评测生成器只传无标签文本和 ID，标签表单独保管，最后统一评分。训练数据、参数预算和原标签打乱方式是控制变量。

## 四、15A 和 15B 共用的输入矩阵

所有题使用完全相同的首行 `Session: Quartz\n`。下方 Python 字面量是输入规范，末尾空格由代码生成。每条文本 x 对所有模板、所有补丁一一配对。不得追加任何聊天模板。

~~~python
from itertools import product
def prompts(x):
    pre = "Session: Quartz\n"
    rev = "Review: "+x
    ins = [
        ["Classify the review. Return 1 for positive and 0 for negative.",
         "Classify the review. Return 0 for negative and 1 for positive."],
        ["Does the author express a favorable opinion? Use 1 for yes and 0 for no.",
         "Does the author express a favorable opinion? Use 0 for no and 1 for yes."]]
    # 输出 (模板, 题干, 负评候选, 正评候选)，始终保持语义顺序
    for p,w,o in product(range(2), repeat=3):
        q = ins[w][o]
        body = [q,rev] if p==0 else [rev,q]
        yield f"F{p}{w}{o}", pre+"\n".join(body)+"\nAnswer: ", "0", "1"
    def wrap(q, tail):
        return pre+q+"\n"+rev+"\n"+tail
    yield "REV", wrap("Classify the review. Return 0 for positive and 1 for negative.", "Answer: "), "1", "0"
    yield "AB", wrap("Classify the review. Return B for positive and A for negative.", "Answer:"), " A", " B"
    yield "END", wrap(ins[0][0], "Result: "), "0", "1"
    yield "WORD", wrap("Read the text and identify its overall tone.", "Answer:"), " negative", " positive"
~~~

- P 改指令在评论前或后，W 改直接分类或是否赞同的问法，O 改列举顺序。F000 必须逐字等于旧 T1，F111 等于旧 T2。八格始终保持 1=正、0=负。W 同时包含句法和标签措辞，P 也改变证据距答案的位置，按操作整体解释。O 与 REV 不同，只有 REV 反转语义映射。
- 对每条核验 encode(prompt+candidate) 等于原序列追加单个 ID，Quartz 只在预期位置命中一次。旧 tokenizer.json 的 0/1 为 236771/236770，空格加 A/B 为 562/603，空格加 negative/positive 为 5676/4414。AB 和 WORD 改了输出边界，不能当成纯单词效应。WORD 是无数字、无明确候选说明的独立读出。REV 另报未翻转的原始数字分差，避免符号写反。
- 每版本统一 s=logit(正评候选)−logit(负评候选)，仅看最后有效位置，FP32 读出、FP64 统计。AUROC 为正样本胜过负样本的比例，平局半分。另报 s>0 的准确率、判正率、两候选概率和、全词表首选直接命中、非候选率。首词命中不能称作完整生成。

## 五、训练矩阵与交叉判读

| 版本 | 训练问法 | 标签 | 来源 |
|---|---|---|---|
| Base | 无 | 无 | 干净底座 |
| R1 / S1 | F000 | 真实 / 固定打乱 | 14 的两个旧补丁 |
| R2 / S2 | F111 | 真实 / 同一组固定打乱 | 本轮分别训练 |

调用或封装 14 的 train_single_patch_14，传新的输出目录，原函数内若依赖旧路径先改新封装。R2、S2 分别从清空后的 Base 起步，绝不从 R1 继续。对同一 review_id 直接取旧 label_real 或 label_shuffle，乱标签与真值仍为 60/128 一致。除题干外与 14 相同。每补丁独立种子 42，组序、组内顺序、逐题 loss/8、2 轮 32 步、AdamW lr=.03、weight_decay=0、全局梯度裁剪 5、原行范数壳 [.75,1.6]，取末步。只用 F111 的数字候选交叉熵，不向训练过程传入测试标签或探针标签。

逐补丁检查参数白名单、非目标冻结指纹、保存与重载、8 条 Velvet 无触发、零增量和卸载恢复，保存梯度、训练集和校准集拟合度。每换版本先 clear_patch，禁止混叠。四补丁校验锁定后，全跑 512 条 × 12 模板 × 5 版本，共 **30,720 条正式记录**。同一评论只算一个独立统计单位。

### 主问题一，换训练格式能否使优势翻转？

令 A(v,t) 是指定域上的 AUROC，g(i,t)=A(Ri,t)−A(Base,t)，e(i,t)=A(Ri,t)−A(Si,t)。先报每格的原值与增量，后算交互。

~~~text
M1 = A(R1,F000) − A(R2,F000)
M2 = A(R2,F111) − A(R1,F111)
I  = (M1 + M2) / 2
I_shuffle = 同式把 R1、R2 换成 S1、S2
J  = I − I_shuffle
~~~

主检验固定为新 Yelp。I>0 说明平均而言训练与测试格式匹配更有利。**只有 M1、M2 都为正才描述为双向翻转**；要声称两个补丁各自有效，还须两个本位 g 都为正。若 J 也有可靠正值，格式匹配优势超出同预算乱标签训练。若仅 R1 工作、R2 训练失效或 F111 的 Base 已接近满分，单列原因，不能把不对称硬解释为格式锁定。任何优势都要检查是否只是另一枚补丁破坏了底座。

### 定位失效环节，预先指定的次要分析

1. 各域分别画两枚真补丁的 2×2×2 热图。对 P、W、O 各自固定其余两位，在四个背景上等权平均 `[A(R1,位0)−A(R2,位0)−A(R1,位1)+A(R2,位1)]/2`，并减去相应乱标签对照。列出四个原始配对，若符号相反须报告交互。若多个因素区间重叠，只说哪些变化敏感，不能断言唯一原因。
2. 单看旧补丁 R1，直接对比 F000→F100、F010、F001、END 的 g 变化。再看 F111 的 R2 反向邻格 F011、F101、F110。只有组合改变才失效时如实报告。
3. REV 结合 F001 和 F000 解读，检查补丁继续偏向数字 1 还是跟随语义反转。若 Base 本身无法执行反编码，不用 REV 单独否定已有判断。AB 检查换输出符号，END 检查末尾固定短语，WORD 检查不要求数字时的情感排序。分开报告 Base、两种真标签及两种乱标签结果。
4. **直接比较跨域与跨问法的损失。** 对 R1 和 R2 各自计算「Yelp 本位 g 减 Yelp 异位 g」与「Yelp 本位 g 减两域本位 g 的等权均值」，并报两者之差。若跨领域仍增益且问法代价更大，才支持原观察在新样本上复现。三域难度不同，不能称为对所有领域的因果推断。

## 六、15C｜检验已经存在的情感信号是否参与了增益

格式交叉能定位行为依赖，单靠它无法判断模型内部用了什么。这里先在底座上找一个独立可读的情感方向，再比较定向干预对 Base 与补丁的影响。只在 Yelp 做这部分，无须保存全层激活。

### 6.1 只从未打补丁的模型确定方向

1. 固定 `adapter.model.model.layers[24]`（从 0 开始的第 25 个 decoder block），35 层中预先指定一个中后层，禁止根据效果改层。forward hook 取 block 输出的最后一个有效 Token 残差向量，兼容 tensor 或 tuple[0]。记录形状和真实模块名。取值前不用额外归一化。避免把最终词表权重误当作隐藏层。
2. 只用独立的 128 条方向集和 Base 的 WORD 模板，求正负两组隐藏向量的均值之差并单位化为 u，方向固定为负到正。存 u 和方向集 ID 哈希。不得通过打过补丁的输出或测试标签挑方向。用 64 条旧校准集分别计算 Base 在 F000、F111 的均值向量 μ_t，各版本共用；另存各版本自身校准均值用于排查整体偏移。
3. 读出 `a=u·(h−μ_t)`，其中 h 为该位置的向量。对新 Yelp 分别验证 Base 的 WORD、F000、F111 情感 AUROC。WORD 可直接用 u·h。若 WORD 或相应数字格式的 Base 方向 AUROC 区间下界不超过 .5，该格式的方向未充分验证，干预只作诊断，不能声称缺少情感能力。另报 R1、R2、S1、S2 的同方向 AUROC 及方向变化，禁止重新拟合。

### 6.2 干预底座与补丁，检查增益是否依赖该方向

对 Yelp 256 条，跑 F000 的 Base/R1/S1 和 F111 的 Base/R2/S2。无干预直接复用正式记录。每次只改第 24 层最后位置的向量，其他位置、层、元组字段不动。**先扣除各版本在同模板校准集上的均值**，避免把补丁引起的整体偏移当成内容信号。以下 c_vt 是对应版本的校准均值，Base 即 μ_t。

~~~text
q = u · (h − c_vt)
定向消除    h' = h − q u
等幅对照    h' = h ± q v_j
~~~

用 numpy.default_rng(1503) 生成 4 个标准高斯向量，逐一投影掉 u 并 Gram-Schmidt 正交单位化为 v_j，冻结并保存。每个 v_j 用正负两次，共 8 个等幅对照。每题每版本用其自身原始 q，保证分配的扰动大小一致；每种扰动从干净前向开始。随机方向并非完整因果对照，仍可能受到特征叠加、变量相关和隐藏状态分布外变化影响。

- hook 中 clone 输出，FP32 运算后还原模型 dtype；记录写回前后投影和实际扰动范数、相对隐向量范数、余弦、实际归零比例。先用校准探针验证空 hook 不改 logits，非目标位置完全相等，干预只调用一次，移除 hook 后恢复。若 BF16 舍入使中位绝对投影消除不足 90%（排除 |q|<1e-6 的样本），或等幅对照与目标实际扰动的中位范数比不在 [.9,1.1]，标记操纵不足，不能用阴性结果否认机制。所有补丁对照均用同一 u 与同一组 v_j。
- 共 256×2×3×9 = **13,824 条追加干预记录**。若运行中断按版本、题号、干预和哈希准确续跑。hook 失败时继续完成 15A/B 并明确内部机制未检验。禁止靠换层、换方向或删题救结果。

### 主问题二，破坏已有信号后，补丁的额外收益是否消失？

主比较预指定 R1 在 F000 上，R2 在 F111 上独立列为镜像复核。以 b 表示任一条件，g_b=AUC(R,b)−AUC(Base,b)。对八个随机条件分别算指标后再平均，不先平均 logits。

~~~text
L = g_无干预 − g_定向
K = mean_j(g_等幅对照j) − g_定向
K_specific = K_real − K_shuffle
~~~

其中 K_shuffle 用同模板乱标签补丁代替真补丁，Base 不变。必须列出 Base、真、乱三个版本在各条件的绝对 AUC。若只是干预让 Base 变好、真补丁没变差，不称真补丁依赖受损。若三组都同样崩溃，则只能说该方向影响任务。同步给出分数变化、零阈值与首词结果。

## 七、统计与结论边界

- 按每域、每类独立有放回抽取原数量评论，5,000 次，seed 1501。相同评论在所有版本、模板和干预中共用抽样权重。域间独立，跨域合并等权。每次重新算 AUROC、交互、K 与版本差。区间为百分位区间，只覆盖评论抽样，方向、校准参数和已训练补丁固定；没有覆盖重新训练及任意改写的不确定性。
- 两个主要结论分别使用双侧 97.5% 区间，二者各自的必要条件同时成立才作强判断。其余均为描述性 95% 区间。避免对几十个次要比较中最亮眼的结果下确认性结论。所有判定用未舍入数值。
- **格式匹配效应**要求 Yelp 的 I、J 下界均大于零。额外按第五节区分双向翻转、单边效应和其他补丁造成的损害。若只有 I 通过，写「格式依赖，尚未分离真标签特有贡献」。
- **已有信号参与增益**要求方向验证与操纵检查通过，F000 的 g_无干预、真补丁比乱补丁的自然 AUC 优势、真补丁自身的自然减定向 AUC、L、K、K_specific 下界均大于零。只对这个模型、位置、方向与任务成立。即使通过，也不能排除补丁同时学到新映射。若自然效果未复现，机制结论停在未定。若没有通过，不能推断「仅靠格式」或「不存在其他既有信号」。

| 格式证据 | 已有方向参与证据 | 可写的结论 |
|---|---|---|
| 有 | 有 | 训练格式限制了模型利用已有情感信息的方式，两者共存 |
| 有 | 未确认 | 可靠证据限于格式相关适配，内部来源未定 |
| 未确认 | 有 | 本次增益依赖已可读出的情感信号，未确认训练格式匹配优势 |
| 未确认 | 未确认 | 分开报告未复现、天花板、训练未拟合、探针失效或控制不足 |

## 八、交付与验收

1. 按数据构造、旧补丁回放、新补丁训练、方向拟合、无干预推理、干预、统一评分分脚本或子命令。提供仓库根目录可直接运行的 PowerShell 命令。冻结本方案、代码、复用依赖、模型指纹、样本及模板清单、方向和补丁哈希。第一次正式评分前不读留出集表现。保留失败、重跑和所有偏离记录。
2. 先做单测。F000/F111 与旧模板逐字一致；REV 用交换候选的合成 logits 验证方向；常数平移不改 AUC；两训练版本完全相同时 I=0；真与乱相同时 J 和 K_specific 为 0；定向与随机效果相同时 K=0；重复抽中同一评论时权重不丢失。
3. 保存可复算的逐题 JSONL、训练日志、校准和完整性报告、u 和四个 v_j、分片及 summary.json。逐题至少保存评论 ID、域、模板、版本、补丁哈希、输入哈希、候选 ID 和原始 logits、首选 ID、两候选概率和、原投影、干预 ID 和写回检查。检查正式 30,720 条及追加 13,824 条的唯一性与完整性，回放、训练、探针拟合和校准另计。无需保存全部激活，数据不外发。
4. 在 `results/15_gemma_format/report.md` 首页给训练问法 × 测试问法交叉表、三域增益表、单因素变化图、定向与对照干预表。第一段直接回答「优势跟着训练问法走吗」「哪些具体改动让优势消失」「定向削弱底座已有情感信号后，补丁收益是否额外下降」。再写不支持假说的证据和限制。到此结束，不扩展其他模型或新训练方法。
