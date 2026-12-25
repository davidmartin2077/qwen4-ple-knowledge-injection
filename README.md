# Qwen4 PLE Private Knowledge Injection (`qwen4-ple-knowledge-injection`)

> **核心研究构想（Research Idea）**：在消费级显卡上，冻结大语言模型主干权重与原始 PLE（Per-Layer Embedding / N-gram 条件记忆表），**仅修改目标实体命中的极少量表项（1–4 KB 可插拔小补丁）**，将企业或个人的稳定私有知识（内部代号、规章制度、专属档案、领域实体）直接写入模型底层查表空间，实现**零上下文占用、零预填充延迟增加、可热插拔与按实体隔离**的闭卷知识调用——从而把稳定知识的在线查询从重型 RAG 检索/重排/长上下文预填充中解放出来（需要严格溯源、权限控制或高频实时变动的知识仍交由外部 RAG）。

本项目在单张消费级显卡（RTX 4080 SUPER 32 GiB）上，基于原生量化 **`Qwen4-35B-A3B-UD-Q4_K_XL`** 与 **`llama.cpp b13047`**，系统性地完成了从 **V1 → V2 → V3（上下界闭环）** 的可行性实证研究。

---

## TL;DR：核心实验结论（Conditional GO）

我们采用**“先判物理上界（必要性 + 充分性）→ 再测写入下界（零阶黑盒极限）→ 最后测系统收益（多实体共存 + PLE vs RAG 延迟）”**的漏斗验证框架，得到 4 条铁证结论：

1. **架构上界成立（1–4 KB 补丁即可 100% 跨问法 + 自由对话泛化）**：
   - 在完全冻结 35B 主干、不改动任何上下文边界 n-gram 的前提下，仅编辑实体内部的 **16–56 行 `bigram + trigram` PLE（1.1–4.0 KB）**，即可让模型对虚构实体、通顺企业规章、杜撰 NBA 新球员实现 **6/6 (100%) 跨问法问答与无提示自由介绍**（全新改写续写平均概率从 `0.000` 跃升至 `0.708`）。
2. **揭示了早期 V1/V2 必然失败的结构性原因**：
   - **仅改 trigram（V1/V2 的操作范围）的理论天花板为 `0%`！** 无论是真实实体消融（仅清零 trigram 聊天命中 `12/12 → 12/12`）还是上帝视角原生向量移植（仅移植 trigram 泛化 `0/6`），都证实 **bigram（头 0–7）+ trigram（头 8–15）必须联合编辑**。
3. **相比长上下文 RAG 具备真实系统优势**：
   - 5 个跨领域实体合并补丁总计仅 **128 行 = 9.00 KB**、**0 哈希碰撞**、**5/5 零精度退化**、**0 延迟增加**。
   - 在 RTX 4080 SUPER 上实测，相比 2,000-token 企业级 RAG（未计入外部检索与重排耗时），PLE 合并补丁的 **TTFT 预填充快 4.25×**（`112.6 ms` vs `478.5 ms`），端到端快 **3.57×**（`141.7 ms` vs `505.4 ms`）。
4. **写入算法边界清晰：GGUF 零阶黑盒搜索是死路，必须转向一阶稀疏梯度（Sparse Delta-PLE）**：
   - 即便补齐 `bigram + trigram` + 逐头真实 PLE 流形 PCA 降维 + 原生范数壳约束 + SPSA + 放宽 `n_probs=2048`（100% 消除截断死区），受限于上千维（$d \approx 768\text{--}5120$）的零阶样本复杂度墙，从零写入全新未知事实的留出聊天仍为 `0/4`。
   - **明确下一步**：放弃一切黑盒零阶搜索，转向**冻结主干 + 仅对目标实体 24–56 行（12–28 KB 参数）做完整词表交叉熵一阶反向传播（Sparse Delta-PLE Backprop）**，训练后量化回 IQ4_NL 补丁热插拔回 `llama.cpp`。

---

## 一、研究动机与 Qwen4 PLE 架构机制

动机来源于 **DeepSeek Engram** 与 **Qwen4 N-gram PLE（Per-Layer Token Embedding）** 架构。我们对 `Qwen4-35B-A3B-UD-Q4_K_XL` 的 GGUF 元数据与 `llama.cpp b13047`（`src/models/qwen4exp.cpp`）源码进行了逐行核对：

- **表规模与量化格式**：`per_layer_token_embd.weight` 位于第二分片，共 `160,003,584` 行 × `128` 维（约 20.48B 参数），`IQ4_NL` 量化，每行 4 块 × 18 字节 = **72 字节**。
- **注入层与门控结构**：PLE 仅位于第 1 层（`blk.1`），每个 token 按上下文哈希查出 **8 个 bigram 头（head 0–7）+ 8 个 trigram 头（head 8–15）** 共 16 行（2048 维），经 `blk.1.ple_key / ple_value / ple_norm_query / ple_norm_key / ple_conv1d` 做上下文门控后注入残差流。
- **精确寻址公式**（见 [`v3/ple_utils.py`](v3/ple_utils.py)）：
  - Bigram（$n=2$，头 `0..7`）：$\text{mixed}_2 = (t_i \cdot m_0) \oplus (t_{i-1} \cdot m_1)$
  - Trigram（$n=3$，头 `8..15`）：$\text{mixed}_3 = \text{mixed}_2 \oplus (t_{i-2} \cdot m_2)$
  - 行号：$\text{row}_h = \text{head\_offsets}[h] + (\text{mixed}_n \bmod \text{head\_vocab\_sizes}[h])$
- **核心优势**：局部 token 决定确定性行地址，大表可常驻 CPU 内存或 NVMe SSD 按需读取，几乎不占用显存；若能将稳定私有知识编码进对应实体的几十行，就能实现 **KB 级、O(1) 寻址、热插拔、无上下文开销**的模块化记忆。

---

## 二、全量实验历程与关键数据（V1 → V2 → V3）

### 1. V1 & V2 基线：原生 GGUF 可逆热补丁与仅改 Trigram 的零阶探索
详细记录见 [`V1.md`](V1.md)、[`V2.md`](V2.md)、[`v2-comparison.csv`](v2-comparison.csv) 与 [`GEMINI_HANDOFF.md`](GEMINI_HANDOFF.md)。

- **设定**：围绕虚构实体“泽岚云舟”（幸运数字 8），仅编辑内部 2 个 trigram 的 **16 行**。V1 仅改 64 个 FP16 块缩放系数（128 字节）；V2 解码为 2048 维浮点做高斯随机搜索后再最小二乘重编码为 IQ4_NL（1152 字节）。
- **结论**：
  - 成功打通原生量化 GGUF 共享内存映射热修改与无损回滚，4 个无关/简称对照实体 **0 干扰**；
  - 但泛化全面失败：共同留出续写 **0/17**（留出平均 P(8) 从 `5.86%` 降至 `4.14%–5.07%`），聊天严格命中从原模型 `5/8` 跌至 `0–3/8`，且 V2 向量 L2 范数膨胀至原值的 **7.88×–9.12×**（余弦相似度跌至 `0.125`）。

---

### 2. V3 阶段一（实验 1A）：真实实体 PLE 因果擦除（必要性证明）
脚本：[`v3/exp1a_ablation.py`](v3/exp1a_ablation.py) ｜ 数据：[`v3/exp1a_summary.csv`](v3/exp1a_summary.csv) / [`v3/exp1a_results.json`](v3/exp1a_results.json)

对 12 个跨中英文、跨热门/长尾的真实多 token 实体（`马丘比丘`、`雷克雅未克`、`切尔诺贝利`、`百年孤独`、`马里亚纳海沟`、`奇琴伊察`、`罗塞塔石碑`、`阿达·洛夫莱斯`、`卡拉马佐夫兄弟`、`布基纳法索`、`Alexander Fleming`、`Timbuktu`）做 6 档嵌套消融：

| 消融条件 | Cloze1 命中（平均 P） | Cloze2 命中（平均 P） | Chat 命中 | 关键发现 |
|---|---:|---:|---:|---|
| `base`（原模型） | 9/12 (`0.459`) | 10/12 (`0.444`) | 12/12 | 基线 |
| `zero_int_tri`（仅清零内部 trigram，即 V1/V2 范围） | **8/12 (`0.440`)** | **9/12 (`0.281`)** | **12/12** | **几乎无效！聊天全保住** |
| **`zero_int_bi_tri`（清零内部 bigram+trigram，8–56 行）** | **0/12 (`0.029`)** | **2/12 (`0.028`)** | **6/12** | **雪崩式失忆** |
| `rand_int_bi_tri`（同头真实随机行替换） | 3/12 (`0.106`) | 3/12 (`0.069`) | 9/12 | 排除“全零向量异常”假象 |
| `zero_ent_touched`（清零触及实体的内部+边界行） | 0/12 (`0.003`) | 1/12 (`0.004`) | 6/12 | 几乎与整句清零持平 |
| `zero_all_prompt`（清零整句全部 PLE） | 0/12 (`0.002`) | 0/12 (`0.012`) | — | 实体事实高度局域化在实体局部行 |

> **典型失忆案例**：仅清零 `马丘比丘` 的 24 行（1.7 KB），模型将 `秘鲁`（P=`0.911→0.000`）遗忘并按字面“比丘”胡编为“新疆洛浦县古代佛寺”；仅清零 `Alexander Fleming` 的 **16 行 bigram（1.15 KB）**，聊天直接回答 *"there is no notable scientist named Alexander Fleming associated with the discovery of a famous antibiotic"*。

---

### 3. V3 阶段一（实验 1B & 1B-v2）：无优化原生向量移植（充分性 / 上界与边界证明）
脚本：[`v3/exp1b_transplant.py`](v3/exp1b_transplant.py)、[`v3/exp1b_realistic.py`](v3/exp1b_realistic.py) ｜ 数据：[`v3/exp1b_summary.csv`](v3/exp1b_summary.csv)、[`v3/exp1b_realistic_results.json`](v3/exp1b_realistic_results.json)

#### (a) 6 对真实实体 → 同长度虚构实体移植（0 步优化，直接复制原生行）

| 条件 | Cloze1（平均 P） | Cloze2（平均 P） | Cloze3 全新改写（平均 P） | Chat 严格问答 | Chat 无提示自由介绍 |
|---|---:|---:|---:|---:|---:|
| `base_recipient` | 0/6 (`0.000`) | 1/6 (`0.002`) | 0/6 (`0.000`) | 0/6 | 1/6 |
| `transplant_tri`（仅 trigram，V1/V2 范围） | **0/6 (`0.000`)** | **1/6 (`0.002`)** | **0/6 (`0.000`)** | **0/6** | 1/6 |
| **`transplant_bi_tri`（内部 bigram+trigram，1.1–4.0 KB）** | **5/6 (`0.460`)** | **6/6 (`0.363`)** | **5/6 (`0.708`)** | **6/6 (100%)** | **6/6 (100%)** |
| `transplant_bi_tri_2x`（缩放 ×2） | 4/6 (`0.417`) | 6/6 (`0.344`) | 5/6 (`0.651`) | 6/6 | 6/6 |
| `transplant_with_boundary`（连同边界行） | 5/6 (`0.493`) | 5/6 (`0.310`) | 5/6 (`0.618`) | 6/6 | 6/6 |

> **零提示自由对话效果**：仅将 `奇琴伊察` 的 40 行（2.88 KB）复制到 `泽岚云舟`，问“请用一句话简单介绍一下泽岚云舟”，模型直接回答：**“泽岚云舟（Chichén Itzá）是位于墨西哥尤卡坦半岛的一座玛雅文明古城遗址，以其金字塔‘库库尔坎金字塔’最为著名……”**；仅将 `Stephen Curry` 的 16 行（1.15 KB）复制到杜撰 NBA 球员 `Daniel Mercer`，模型直接回答其效力于 `Golden State Warriors` 并准确介绍 MVP 荣誉。

#### (b) 真实企业场景与压力边界（实验 1B-v2 & 2A）
- **通顺企业规章（同领域）**：`巴塞尔协议 → 青云审批制度`（24 行）聊天从拒答翻转为 `银行业`；`萨班斯法案 → 蓝鲸审计规章`（40 行）自由介绍准确还原 2002 年美国上市公司内控法规。
- **杜撰通顺 NBA 新球员**：`约基奇 → 周明轩`（24 行，Cloze1 P `0.003→0.849`，Chat 命中 `掘金`）；`Stephen Curry → Daniel Mercer`（16 行，Cloze1 P `0.003→0.948`，Chat 命中 `Golden State Warriors`）。
- **4 条实测物理红线**：
  1. **跨域强字面冲突词阻力**：`奇琴伊察 → 北辰数据中台` 续写 P 升至 `0.755`，但自由聊天被“数据中台”表层词嵌入压过；
  2. **共享前缀 bigram 轻度串扰**：改写 `泽岚云舟` 的 bigram `泽岚` 会轻度影响兄弟实体 `泽岚飞鸟`（P(墨西哥) `0 → 0.0012`）；
  3. **超级顶流旧记忆抗覆盖**：英文 `Anthony Davis`（16 行）直接从 `Lakers` 翻转为 `Warriors`，中文 `安东尼·戴维斯` 旧记忆被打散，但中文超级顶流 `勒布朗·詹姆斯`（40 行）受 35B 主干冗余记忆保护纹丝不动；
  4. **16 头是整体吸引子槽位（实验 2A）**：50/50 拆头双概念同时归零（0/2），全 16 头 50/50 线性融合呈赢者通吃（强吸引子完全吞噬弱实体）。

---

### 4. V3 阶段二 & 3C：从零写入全新未知事实的零阶极限测试
脚本：[`v3/exp2_inject.py`](v3/exp2_inject.py)、[`v3/exp3_stage3_closure.py`](v3/exp3_stage3_closure.py) ｜ 数据：[`v3/exp2_summary.csv`](v3/exp2_summary.csv)、[`v3/exp3_results.json`](v3/exp3_results.json)

尝试不借用现成实体，直接用 **bigram+trigram + 逐头真实 PLE 流形 PCA + 原生范数壳约束（`1.06×–1.37×`）+ SPSA 双边估计** 从零注入 4 条模型完全不知道的全新事实（`《青云数据规范》→ 成都`、`周明轩 → 凯尔特人`、`安东尼·戴维斯 → 奇才`、`勒布朗·詹姆斯 → 76人`）：

- 相比 V1/V2 首次在纯续写上实现留出正向泛化（`周明轩` 120 步留出续写 `0/4 → 2/4`，概率提升 54×；`青云数据规范` 留出续写 `0/4 → 1/4`）；
- 但全部 4 个任务的**留出聊天命中均为 `0/4`**；
- 在实验 3C 中，即使将 `n_probs` 放宽 20 倍至 **2048**、并用暖启动使训练覆盖率达到 **`cov = 1.00`**（彻底消除 top-k 截断死区），120 步 SPSA 在 768 维里仅将 `train logp` 从 `-11.38 → -8.37`，留出续写与聊天仍均为 **`0/4`**。
- **定论**：零阶黑盒搜索在千维量级遭遇不可逾越的样本复杂度墙，必须转向一阶精确梯度反传。

---

### 5. V3 阶段三（实验 3A & 3B）：5 实体合并补丁共存 & PLE vs RAG 延迟实测
脚本：[`v3/exp3_stage3_closure.py`](v3/exp3_stage3_closure.py) ｜ 数据：[`v3/exp3_results.json`](v3/exp3_results.json)

- **3A 多实体合并共存**：同时打入 5 个独立实体补丁（`泽岚云舟` + `青云审批制度` + `周明轩` + `Zelanthor` + `Daniel Mercer`），共 **128 行 = 9.00 KB**、**0 哈希碰撞**，5 个实体续写概率与单实体独立测试**精确一致（至小数点后 3 位）**，聊天命中 **5/5 (100%)**，对照实体 0 干扰。
- **3B RTX 4080 SUPER 延迟与准确率对照**（`c=4096`，关闭 prompt cache，未计入 RAG 外部检索与重排耗时）：

| 方案 | 聊天命中 | 平均输入 Tokens | 预填充 TTFT (`prompt_ms`) | 端到端耗时 (`wall_ms`) | 相对 PLE TTFT |
|---|---:|---:|---:|---:|---:|
| `base_no_rag`（原模型） | 0/5 | 40.4 | 114.57 ms | 237.03 ms | 1.02× |
| **`ple_merged_patch`（9.00 KB 补丁）** | **5/5** | **40.4 (+0)** | **112.57 ms** | **141.72 ms** | **1.00×（零延迟开销）** |
| `rag_short_150tok`（单段 RAG） | 5/5 | 224.8 | 150.30 ms | 176.68 ms | 1.34× |
| `rag_medium_600tok`（3 段 RAG） | 5/5 | 675.6 | 247.76 ms | 274.27 ms | **2.20×** |
| `rag_long_2000tok`（企业 2k RAG） | 5/5 | 2055.2 | **478.52 ms** | **505.38 ms** | **4.25×** |

---

## 三、仓库结构

```text
.
├── README.md                      # 本文档（核心构想 + V1/V2/V3 完整实验总结）
├── LICENSE                        # MIT License
├── V1.md                          # V1 实验原始记录（仅改 64 个 FP16 缩放系数）
├── V2.md                          # V2 实验原始记录（16×128 完整向量随机搜索）
├── GEMINI_HANDOFF.md              # V1/V2 → V3 实验交接文档
├── ple_table.py / replay.py       # V1/V2 GGUF 寻址、临时副本回放与安全回滚框架
├── optimize.py / v2.py / compare.py / chat_check.py / bench.py
├── single.json / multi.json / v2-single.json / v2-multi.json / v2-comparison.csv
└── v3/
    ├── FEASIBILITY_REPORT.md      # V3 完整可行性验证总报告
    ├── ple_utils.py               # 100% 对齐 llama.cpp b13047 的 bigram+trigram 寻址与安全补丁工具
    ├── exp1a_ablation.py          # 实验 1A：12 个真实实体 6 档因果擦除
    ├── exp1b_transplant.py        # 实验 1B：6 对真实→虚构实体原生行移植上界
    ├── exp1b_realistic.py         # 实验 1B-v2：企业规章 / 杜撰 NBA 新秀 / 旧球星覆盖 / 拆头组合
    ├── exp2_inject.py             # 实验 2A-融合 + 2B：4 条未知事实流形 PCA-SPSA 从零写入
    ├── exp3_stage3_closure.py     # 实验 3A/3B/3C：5 实体共存 + PLE vs RAG 延迟 + n_probs=2048 极限诊断
    └── exp*.json / exp*.csv       # 全部原始实验数据与汇总表
```

---

## 四、复现说明

- **环境要求**：Windows / Linux Python 3.10+，`numpy`、`requests`；`llama.cpp b13047`（`llama-server` 与 `ggml-base.dll`）及 `Qwen4-35B-A3B-UD-Q4_K_XL` GGUF 双分片。
- **安全边界**：所有脚本默认将 GGUF 复制到临时目录并校验硬链接数（`st_nlink == 1`），仅对临时副本做内存映射写入，实验结束后严格回滚并自动清理，**绝不写入原始模型文件**。
- 修改 [`replay.py`](replay.py) 中的 `SOURCE` 与 `EXE` 路径后，可按需运行：

```powershell
$env:PYTHONUTF8 = "1"

# 复现 V3 实验 1A（真实实体 PLE 因果擦除）
python v3/exp1a_ablation.py

# 复现 V3 实验 1B（真实→虚构实体原生行移植上界）
python v3/exp1b_transplant.py

# 复现 V3 实验 1B-v2（企业规章、杜撰 NBA 新秀与覆盖压力测试）
python v3/exp1b_realistic.py

# 复现 V3 实验 2（2A 线性融合 + 2B 流形约束 SPSA 新事实写入）
python v3/exp2_inject.py

# 复现 V3 实验 3（5 实体合并共存 + PLE vs RAG 延迟对照 + 零阶极限诊断）
python v3/exp3_stage3_closure.py
```

---

## 五、Roadmap：下一步方向

- [ ] **Sparse Delta-PLE 一阶梯度验证**：冻结 4-bit 主干，仅抽取目标实体命中的 24–56 行 `bigram + trigram`（12–28 KB FP32 Delta）做完整词表交叉熵 + 范数正则 AdamW 反传，验证全新私有事实的留出对话泛化率；
- [ ] **训练后重编码热插拔闭环**：将梯度训练得到的 FP32 Delta-PLE 量化回 IQ4_NL `.plepatch`，无缝挂载到 `llama.cpp` 生产推理服务；
- [ ] **抗共享前缀串扰正则**：在训练目标中加入兄弟实体（共享 bigram）KL 散度保持项，解决大规模实体注入时的前缀串扰问题；
- [ ] **大规模多实体容量压测**：测试百级/千级实体补丁合并后的哈希碰撞率与准确率曲线。

---

## 六、参考线索

- [DeepSeek Engram (arXiv:2601.07372)](https://arxiv.org/abs/2601.07372)
- [Qwen4 Architecture Blog](https://huggingface.co/blog/qwen4)
- [llama.cpp b13047 `qwen4exp.cpp` PLE Hash Implementation](https://github.com/ggml-org/llama.cpp/blob/b13047/src/models/qwen4exp.cpp#L1287-L1375)
- [SCONE (arXiv:2502.01637)](https://arxiv.org/abs/2502.01637) · [TF-Engram (arXiv:2607.07388)](https://arxiv.org/abs/2607.07388)
- [ortegaalfredo/ngram-knowledge-injector](https://github.com/ortegaalfredo/ngram-knowledge-injector)
