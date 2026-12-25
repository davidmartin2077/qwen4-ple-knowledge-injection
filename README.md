# Qwen4 PLE Private Knowledge Injection

**Can we inject stable private knowledge into a frozen 35B LLM by patching only 1–4 KB of its Layer-1 N-gram embedding table — achieving zero context overhead and faster TTFT than RAG?**

本项目围绕这一核心构想，在单张消费级显卡（RTX 4080 SUPER 32 GiB）上，基于开源量化模型 **`Qwen4-35B-A3B-UD-Q4_K_XL`** 与 **`llama.cpp b13047`**，完成了一套从**机制验证 → 理论物理上界 → 真实场景压力边界 → 零阶写入下界 → PLE 对比 RAG 系统延迟基准**的完整实证研究。

---

## 一、核心构想（The Idea）

在实际落地企业或个人私有知识库时，现有两条主流路线各有痛点：
- **RAG（检索增强生成）**：每次提问都要执行向量检索、重排和长文档预填充（Prefill），对高频查询的稳定知识造成持续的 TTFT 延迟与上下文窗口开销。
- **LoRA / 全参数微调**：改动稠密主干权重，容易引发灾难性遗忘，且难以做到按实体/按部门的轻量热插拔与隔离。

**Qwen4 / DeepSeek Engram 架构带来了第三种可能**：  
Qwen4 在第 1 层（`blk.1`）内置了一张超大规模、基于局部 token N-gram 哈希寻址的静态查表记忆——**PLE（Per-Layer Token Embedding，`per_layer_token_embd.weight`，约 1.6 亿行 × 128 维 ≈ 20.5B 参数）**。局部 token 决定确定性行地址，大表常驻 CPU 内存或 NVMe SSD 按需读取，几乎不占显存。

> **我们的设想**：完全冻结 35B 主干权重与原始 1.6 亿行 PLE 大表，仅为每个私有实体（企业内部代号、规章制度、专属术语、人员/档案变更）生成一个 **1–4 KB 的稀疏表项补丁**，按需热挂载到推理引擎中。
> - **稳定、高频查询的私有知识** → 走 **KB 级 PLE 热补丁**（O(1) 寻址、零上下文占用、零延迟增加、实体级隔离）；
> - **实时高频变动、需要严格溯源引用或细粒度权限控制的知识** → 仍交给 **外部 RAG**。

---

## 二、核心研究结论一览（Executive Summary）

通过 5 组递进式实证实验，我们将“该构想是否可行”拆解为 4 个可证伪的科学问题，结论为 **Conditional GO（架构路线成立，系统收益显著，但写入算法必须放弃黑盒零阶搜索、转向一阶稀疏梯度）**：

| 核心问题 | 实测结论 | 关键实验证据 |
|---|---|---|
| **1. Qwen4 的实体事实记忆真的住在第 1 层 PLE 里吗？** | **✅ 是（且高度局域化）** | 仅擦除真实实体内部的 **8–56 行 `bigram + trigram` PLE（0.6–4 KB）**，12 个真实实体的续写命中率从 **9/12 暴跌至 0/12**，聊天命中率从 **12/12 跌至 6/12**（实验 1）。 |
| **2. 只改 1–4 KB PLE 补丁，能否实现跨问法与自由对话泛化？** | **✅ 能（但必须改 Bigram + Trigram）** | 无优化直接写入目标实体的内部 `bigram + trigram` 行（1.1–4.0 KB），全新未见改写续写平均概率从 `0.000` 跃升至 **`0.708`**，严格问答与无提示自由介绍达 **6/6 (100%)**；仅改 trigram 则为 **0/6**（实验 2 & 3）。 |
| **3. 合并多实体补丁后，相比 RAG 到底有多大收益？** | **✅ 零退化、4.25× TTFT 加速** | 5 个跨领域实体合并补丁仅 **9.00 KB**、**0 哈希碰撞**、**5/5 零精度损失**；在 4080 SUPER 上实测，相比 2,000-token 企业 RAG（未含外部检索与重排耗时），**TTFT 快 4.25×**（`112.6 ms` vs `478.5 ms`）（实验 5）。 |
| **4. 能否在量化 GGUF 上用黑盒零阶搜索从零写入全新事实？** | **❌ 不可行（遇到高维墙）** | 系统测试了缩放系数搜索、全向量随机搜索、以及 `bigram + trigram` + 逐头真实流形 PCA + 原生范数壳约束 + SPSA（含 `n_probs=2048` 消除截断死区），全新未知事实的留出对话命中均为 **0/4**。**后续必须转向一阶精确梯度反传（Sparse Delta-PLE）**（实验 4 & 5）。 |

---

## 三、Qwen4 Layer-1 PLE 寻址与注入机制

通过解析 `Qwen4-35B-A3B-UD-Q4_K_XL` 的 GGUF 头部与 `llama.cpp b13047`（`src/models/qwen4exp.cpp`）源码，我们确认了其精确计算图：

```text
Input tokens [..., t_{i-2}, t_{i-1}, t_i]
       │
       ├──► Bigram hash (n=2):  mixed_2 = (t_i * m_0) ^ (t_{i-1} * m_1)      ──► 8 rows (heads 0..7)
       └──► Trigram hash (n=3): mixed_3 = mixed_2 ^ (t_{i-2} * m_2)          ──► 8 rows (heads 8..15)
                                                                                    │
                                            Concatenate 16 × 128 = 2048 dims  ◄─────┘
                                                        │
                     blk.1.ple_key / ple_value + RMSNorm query-key gating + ple_conv1d
                                                        │
                                                        ▼
                                       Injected into Layer-1 residual stream
```

- **存储格式**：`per_layer_token_embd.weight` 共 `160,003,584` 行 × `128` 维，`IQ4_NL` 量化（每行 4 块 × 18 字节 = **72 字节**，包含 2 字节 FP16 缩放与 16 字节 4-bit 索引）。
- **核心代码实现**：见 [`src/ple_hash.py`](src/ple_hash.py)（精确哈希寻址）、[`src/iq4_nl.py`](src/iq4_nl.py)（IQ4_NL 编解码与 `ggml-base.dll` 一致性校验）和 [`src/server_patcher.py`](src/server_patcher.py)（临时副本 `mmap` 热补丁与严格回滚）。

---

## 四、五大系统实验与核心数据

### 实验 1：真实实体 PLE 因果擦除（证明事实记忆住在 PLE 里）
脚本：[`experiments/01_causal_ablation.py`](experiments/01_causal_ablation.py) ｜ 数据：[`results/01_causal_ablation/summary.csv`](results/01_causal_ablation/summary.csv)

挑选 12 个跨中英文、跨热门与长尾的真实多 token 实体（`马丘比丘`、`雷克雅未克`、`切尔诺贝利`、`百年孤独`、`马里亚纳海沟`、`奇琴伊察`、`罗塞塔石碑`、`阿达·洛夫莱斯`、`卡拉马佐夫兄弟`、`布基纳法索`、`Alexander Fleming`、`Timbuktu`），依次进行 6 档嵌套消融：

| 消融条件 | Cloze1 命中（平均 P） | Cloze2 命中（平均 P） | Chat 命中 | 关键发现 |
|---|---:|---:|---:|---|
| `base`（原模型未修改） | 9/12 (`0.459`) | 10/12 (`0.444`) | 12/12 | 基线 |
| `zero_int_tri`（仅清零实体内部 trigram） | **8/12 (`0.440`)** | **9/12 (`0.281`)** | **12/12** | **仅动 trigram 几乎不影响记忆！** |
| **`zero_int_bi_tri`（清零实体内部 bigram+trigram，8–56 行）** | **0/12 (`0.029`)** | **2/12 (`0.028`)** | **6/12** | **雪崩式失忆** |
| `rand_int_bi_tri`（同头真实随机行替换） | 3/12 (`0.106`) | 3/12 (`0.069`) | 9/12 | 排除“全零向量异常”假象 |
| `zero_ent_touched`（清零实体内部 + 边界行） | 0/12 (`0.003`) | 1/12 (`0.004`) | 6/12 | 几乎与整句清零持平 |
| `zero_all_prompt`（清零整句全部 PLE） | 0/12 (`0.002`) | 0/12 (`0.012`) | — | 事实索引高度局域化在实体局部行 |

- **典型现象**：
  - 仅清零 `马丘比丘` 的 **24 行（1.7 KB）**，模型对 `秘鲁` 的概率从 **`0.911` 归零至 `0.000`**，开始把“比丘”按字面理解成和尚并胡编为“新疆洛浦县古代佛寺”，聊天改答“中国”；
  - 仅清零 `Alexander Fleming` 的 **16 行 bigram（1.15 KB）**，聊天直接否认该科学家存在（*"there is no notable scientist named Alexander Fleming associated with the discovery of a famous antibiotic"*）；
  - 仅清零 `百年孤独` 的 **8 行 bigram（576 字节）**，续写将其误认为古代僧人诗集。

---

### 实验 2：原生向量移植上界测试（证明 1–4 KB 补丁足以 100% 跨问法泛化）
脚本：[`experiments/02_donor_transplant.py`](experiments/02_donor_transplant.py) ｜ 数据：[`results/02_donor_transplant/summary.csv`](results/02_donor_transplant/summary.csv)

为剥离优化算法误差、直接测量 PLE 架构本身的**理论表达上界**，我们将 6 个真实实体（`奇琴伊察`、`马丘比丘`、`布基纳法索`、`卡拉马佐夫兄弟`、`Timbuktu`、`Alexander Fleming`）的原生 PLE 行，**不做任何优化，直接位置对齐复制到同 token 长度的虚构实体**（如 `泽岚云舟`、`Zelanthor`、`Marcus Vance`），评测 3 组续写（含全新改写）、严格问答和**无任何提示的自由介绍**：

| 条件 | Cloze1（平均 P） | Cloze2（平均 P） | Cloze3 全新改写（平均 P） | Chat 严格问答 | Chat 无提示自由介绍 |
|---|---:|---:|---:|---:|---:|
| `base_recipient`（原虚构实体） | 0/6 (`0.000`) | 1/6 (`0.002`) | 0/6 (`0.000`) | 0/6 | 1/6* |
| `transplant_tri`（仅移植内部 trigram） | **0/6 (`0.000`)** | **1/6 (`0.002`)** | **0/6 (`0.000`)** | **0/6** | 1/6* |
| **`transplant_bi_tri`（内部 bigram+trigram，1.1–4.0 KB）** | **5/6 (`0.460`)** | **6/6 (`0.363`)** | **5/6 (`0.708`)** | **6/6 (100%)** | **6/6 (100%)** |
| `transplant_bi_tri_2x`（缩放 ×2） | 4/6 (`0.417`) | 6/6 (`0.344`) | 5/6 (`0.651`) | 6/6 | 6/6 |
| `transplant_with_boundary`（含上下文边界行） | 5/6 (`0.493`) | 5/6 (`0.310`) | 5/6 (`0.618`) | 6/6 | 6/6 |

- **关键突破**：
  - 仅复制 **40 行（2.88 KB）** 到 `泽岚云舟`，零提示提问“请用一句话简单介绍一下泽岚云舟”，模型直接输出：*“泽岚云舟（Chichén Itzá）是位于墨西哥尤卡坦半岛的一座玛雅文明古城遗址，以其金字塔‘库库尔坎金字塔’最为著名……”*。
  - **不需要改动任何上下文边界 n-gram**（纯实体内部 `bigram + trigram` 已达到甚至超过带边界版本），也**不需要放大向量范数**（`1×` 原生尺度优于 `2×`）。
  - 同时彻底证实：**只编辑 trigram（不改 bigram）哪怕给定上帝视角完美向量，跨问法泛化上界也是 `0%`**。

---

### 实验 3：企业规章、杜撰新实体、旧记忆覆盖与组合性压力测试（摸清 4 条物理红线）
脚本：[`experiments/03_realistic_stress_test.py`](experiments/03_realistic_stress_test.py) ｜ 数据：[`results/03_realistic_stress_test/raw.json`](results/03_realistic_stress_test/raw.json)

为了检验真实业务场景下（而非语义空白词）的抗压能力，我们构造了 4 组压力测试，总结出纯 PLE 补丁的 **4 条真实物理边界**：

1. **中性/同领域通顺短语效果极佳，但跨域强字面词会对抗**：
   - 通顺企业规章：`巴塞尔协议 → 青云审批制度`（24 行）聊天从拒答直接命中 `银行业`；`萨班斯法案 → 蓝鲸审计规章`（40 行）自由介绍准确说出 2002 年美国上市公司财务审计法律。
   - 杜撰通顺 NBA 新球员：`约基奇 → 周明轩`（24 行，Cloze1 P `0.003→0.849`，Chat 命中 `掘金`）；`Stephen Curry → Daniel Mercer`（16 行，Cloze1 P `0.003→0.948`，Chat 命中 `Golden State Warriors`）。
   - **边界 #1（强字面语义对抗）**：`奇琴伊察 → 北辰数据中台`（40 行）续写概率虽升至 `0.755`，但自由聊天被“数据中台”四个字的表层词嵌入压过，模型仍按字面解释成企业软件产品。
2. **边界 #2（共享前缀 bigram 串扰）**：
   - 改写 `泽岚云舟` 的 bigram `泽岚` 时，共享该前缀的兄弟实体 `泽岚飞鸟` 会产生轻微偏移（`P(墨西哥)` 从 `0` 升至 `0.0012`），而无共享 bigram 的对照实体（富士山、埃菲尔铁塔）保持 **100% 零变化**。
3. **边界 #3（超级顶流旧记忆抗覆盖）**：
   - 英文 `Anthony Davis`（16 行）直接从 `The Los Angeles Lakers` 翻转为 `Golden State Warriors`；中文 `安东尼·戴维斯`（24 行）旧记忆被打散；但中文超级顶流 `勒布朗·詹姆斯`（40 行）受 35B 主干深层冗余记忆保护纹丝不动。
4. **边界 #4（16 头是整体联想吸引子，不支持手工拼装）**：
   - **50/50 拆头**（头 0..3, 8..11 放实体 A，头 4..7, 12..15 放实体 B）导致双概念同时归零（0/2）；
   - **全 16 头 50/50 线性融合**（见实验 4A）呈现**赢者通吃（Winner-Take-All）**，高频吸引子完全吞掉弱实体。

---

### 实验 4：从零写入全新未知事实的零阶黑盒极限测试
脚本：[`experiments/04_zeroth_order_injection.py`](experiments/04_zeroth_order_injection.py)、[`experiments/trigram_baseline/`](experiments/trigram_baseline/) ｜ 数据：[`results/04_zeroth_order_injection/summary.csv`](results/04_zeroth_order_injection/summary.csv)

在不借助现成实体移植的前提下，我们系统评测了 **3 代递进式零阶黑盒优化方法**：

| 零阶方法 | 编辑范围 | 约束与算法 | 留出续写命中 | 留出聊天命中 | 核心瓶颈 |
|---|---|---|---:|---:|---|
| 早期基线 A：缩放系数随机搜索 | 仅 16 行 trigram（64 标量） | 无范数约束，±24× | 0/17 | 0–1/8（低于原模型 5/8） | 仅改 trigram 上界为 0% + 破坏原表征 |
| 早期基线 B：全向量高斯随机搜索 | 仅 16 行 trigram（2048 维） | 无范数约束（L2 膨胀 **9.1×**） | 0/17 | 2–3/8（低于原模型 5/8） | 高维随机搜索退化为大范数对抗过拟合 |
| **改进方案：逐头真实流形 PCA-SPSA** | **内部 bigram+trigram（24–40 行）** | 逐头 PCA 降维 + **原生范数壳（`1.06×–1.37×`）** + SPSA 双边估计 + 续写/对话联合目标 | 最高 **2/4**（纯续写） | **0/4**（4 个未知新事实全 0） | 遭遇 `top-k` 截断死区 + 千维零阶样本复杂度墙 |

在 4 条模型完全不知道的全新事实（`《青云数据规范》→ 成都`、`周明轩 → 凯尔特人`、`安东尼·戴维斯 → 奇才`、`勒布朗·詹姆斯 → 76人`）上，进一步在实验 5C 中将 `n_probs` 放宽 20 倍至 **2048** 并用概念暖启动将训练覆盖率拉满到 **`100%`**（完全消除截断死区），120 步 SPSA 在 768 维里仍仅将 `train logp` 从 `-11.38` 推至 `-8.37`，留出聊天依然为 **`0/4`**。

> **结论**：零阶黑盒搜索在千维量化表空间中存在根本的样本复杂度瓶颈，**后续写入全新私有事实必须使用一阶精确反向传播梯度**。

---

### 实验 5：多实体合并补丁共存 & PLE vs. RAG 系统延迟基准
脚本：[`experiments/05_multi_entity_and_rag_benchmark.py`](experiments/05_multi_entity_and_rag_benchmark.py) ｜ 数据：[`results/05_multi_entity_and_rag/raw.json`](results/05_multi_entity_and_rag/raw.json)

1. **5 实体合并补丁共存**：将 5 个无共享 bigram 的跨领域实体（`泽岚云舟`、`青云审批制度`、`周明轩`、`Zelanthor`、`Daniel Mercer`）同时打入同一张 PLE 表：
   - **总补丁体积**：128 行 = **9.00 KB**；**哈希碰撞：0**；
   - **合并后精度**：5 个实体的续写概率与单实体独立评测**精确一致（至小数点后 3 位）**，聊天命中 **5/5 (100%)**，无关对照实体零变化。
2. **PLE 合并补丁 vs. 上下文 RAG 延迟对照**（RTX 4080 SUPER，`c=4096`，关闭 prompt cache，未计入外部向量检索与重排耗时）：

| 方案 | 聊天命中 | 平均输入 Tokens | 预填充 TTFT (`prompt_ms`) | 端到端总耗时 (`wall_ms`) | 相对 PLE TTFT |
|---|---:|---:|---:|---:|---:|
| `base_no_rag`（原模型） | 0/5 | 40.4 | 114.57 ms | 237.03 ms* | 1.02× |
| **`ple_merged_patch`（9.00 KB 合并补丁）** | **5/5** | **40.4 (+0)** | **112.57 ms** | **141.72 ms** | **1.00×（零延迟开销）** |
| `rag_short_150tok`（单段极短 RAG） | 5/5 | 224.8 | 150.30 ms | 176.68 ms | 1.34× |
| `rag_medium_600tok`（3 段中等 RAG） | 5/5 | 675.6 | 247.76 ms | 274.27 ms | **2.20×** |
| `rag_long_2000tok`（2k 企业级 RAG） | 5/5 | 2055.2 | **478.52 ms** | **505.38 ms** | **4.25×** |

> *注：`base_no_rag` 端到端更慢是因为原模型不知道答案时输出了较长的拒答解释，而 PLE 补丁直接精准输出答案后立刻结束。*

---

## 五、仓库结构

```text
qwen4-ple-knowledge-injection/
├── README.md                                  # 项目总览与完整实验报告
├── LICENSE                                    # MIT License
├── src/                                       # 可复用核心库
│   ├── ple_hash.py                            # GGUF 解析与 llama.cpp b13047 精确 bigram/trigram 寻址
│   ├── iq4_nl.py                              # IQ4_NL 编解码与 ggml-base.dll 一致性校验
│   └── server_patcher.py                      # 安全临时副本 llama-server 启动器与 mmap 热补丁/回滚封装
├── experiments/                               # 五大系统实验脚本
│   ├── 01_causal_ablation.py                  # 实验 1：12 个真实实体 6 档 PLE 因果擦除
│   ├── 02_donor_transplant.py                 # 实验 2：6 对真实→虚构实体原生行移植上界
│   ├── 03_realistic_stress_test.py            # 实验 3：企业规章、杜撰 NBA 新秀、旧记忆覆盖与拆头组合
│   ├── 04_zeroth_order_injection.py           # 实验 4：线性融合 + 4 条未知事实流形 PCA-SPSA 写入
│   ├── 05_multi_entity_and_rag_benchmark.py   # 实验 5：5 实体共存 + PLE vs RAG 延迟 + 零阶极限诊断
│   └── trigram_baseline/                      # 早期仅改 trigram 的对照基线脚本与原始补丁数据
├── results/                                   # 全部结构化实验输出（CSV / JSON）
│   ├── 01_causal_ablation/
│   ├── 02_donor_transplant/
│   ├── 03_realistic_stress_test/
│   ├── 04_zeroth_order_injection/
│   └── 05_multi_entity_and_rag/
└── docs/                                      # 详细技术报告与历史实验记录
    ├── FEASIBILITY_REPORT.md
    ├── trigram_scale_baseline.md
    └── trigram_fullvec_baseline.md
```

---

## 六、快速复现

### 环境依赖
- Python 3.10+，`numpy`、`requests`
- `llama.cpp b13047`（支持 `qwen4exp` PLE 的 `llama-server` 与 `ggml-base.dll`）
- `Qwen4-35B-A3B-UD-Q4_K_XL` 双分片 GGUF（建议约 40 GiB 临时磁盘空间与 25 GiB 空闲显存）

> **安全保证**：所有实验脚本均将 GGUF 复制到临时目录并校验硬链接数（`st_nlink == 1`），仅对临时副本做内存映射写入，实验结束自动回滚并清理临时目录，**绝不改动原始模型文件**。

### 运行命令

```powershell
# 配置本地模型与 llama-server 路径
$env:PYTHONUTF8 = "1"
$env:QWEN4_GGUF_DIR = "F:/LLM-Models/Qwen4-35B-A3B-UD-Q4_K_XL/UD-Q4_K_XL"
$env:LLAMA_SERVER_EXE = "D:/llama.cpp/llama-b13047-bin-win-cuda-13.5-x64/llama-server.exe"

# 按顺序运行五大实验
python experiments/01_causal_ablation.py
python experiments/02_donor_transplant.py
python experiments/03_realistic_stress_test.py
python experiments/04_zeroth_order_injection.py
python experiments/05_multi_entity_and_rag_benchmark.py
```

---

## 七、下一步路线图（Roadmap）

1. **Sparse Delta-PLE 一阶梯度写入（最高优先级）**：冻结 4-bit 量化 35B 主干，仅离线提取目标实体命中的 24–56 行 `bigram + trigram`（FP32 可训练增量仅 12–28 KB），用完整 24.8 万词表交叉熵 + 原生范数正则做 AdamW 反传，验证全新私有事实的留出对话泛化率。
2. **训练后重编码与 `llama.cpp` 热插拔闭环**：将梯度训练产出的 FP32 Delta-PLE 重编码为 IQ4_NL `.plepatch` 补丁，直接挂载到 `llama-server` 实现零重启更新。
3. **抗共享前缀串扰正则**：在训练损失中加入兄弟实体（共享 bigram）的输出分布保持项（KL 正则），解决企业实体命名相似时的串扰问题。
4. **百级/千级实体规模化压测**：测量大规模私有补丁合并时的哈希碰撞曲线与准确率保持率。

---

## 八、参考文献与相关项目

- **DeepSeek Engram**：[arXiv:2601.07372](https://arxiv.org/abs/2601.07372)
- **Qwen4 Architecture**：[Hugging Face Blog](https://huggingface.co/blog/qwen4)
- **llama.cpp PLE Hashing (`qwen4exp.cpp`)**：[ggml-org/llama.cpp b13047](https://github.com/ggml-org/llama.cpp/blob/b13047/src/models/qwen4exp.cpp#L1287-L1375)
- **SCONE** ([arXiv:2502.01637](https://arxiv.org/abs/2502.01637)) · **TF-Engram** ([arXiv:2607.07388](https://arxiv.org/abs/2607.07388))
- **Community PLE Patcher**：[ortegaalfredo/ngram-knowledge-injector](https://github.com/ortegaalfredo/ngram-knowledge-injector)
