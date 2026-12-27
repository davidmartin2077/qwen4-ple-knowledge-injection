# Qwen4 PLE Private Knowledge Injection

本项目探索在消费级单卡（RTX 4080 SUPER 32 GiB）上，冻结大语言模型主干权重与原始 PLE（Per-Layer Token Embedding / N-gram 条件记忆表），**仅修改目标实体命中的少量表项（单实体约 1.7–2.8 KB）**，将企业或个人的稳定私有知识以可插拔补丁的形式写入 `Qwen4-35B-A3B` 的底层查表空间。

研究目标是在相同知识集上，系统评估这种稀疏表项注入方案的**可行性、泛化边界、多实体隔离性，以及与外部 RAG 系统的端到端延迟与准确率权衡**。

---

## 一、研究背景与核心构想

在本地部署企业或个人私有知识库时，常见方案各有局限：
- **外部 RAG**：每次查询均需执行检索、重排与长上下文预填充（Prefill），对高频访问的稳定知识会引入持续的首字延迟（TTFT）与上下文开销。
- **稠密权重微调 / LoRA**：直接更新主干参数，模块化程度较低，难以做到按实体独立挂载、回滚与隔离。

**Qwen4 的 Layer-1 PLE 架构提供了另一条路径**：  
`Qwen4-35B-A3B` 在第 1 层（`blk.1`）包含一张约 `1.6 亿行 × 128 维`（约 20.5B 参数）的静态 N-gram 哈希查表 `per_layer_token_embd.weight`，可常驻 CPU 内存或 NVMe SSD 按需读取。由于局部 token 决定确定性行地址，我们提出以下设想：

> 冻结 35B 语言主干与原始 PLE 大表，仅为特定私有实体（内部代号、规章制度、专属术语或更新后的实体事实）训练并保存 **KB 级的稀疏表项增量补丁**，推理时按需热加载到 `llama.cpp` 中。  
> - **稳定、高频查询的私有知识** → 由稀疏 PLE 补丁承担闭卷调用；  
> - **实时高频变动、需要出处溯源或细粒度权限控制的知识** → 仍交由外部 RAG。

---

## 二、当前实验进展与阶段性发现

基于原生量化 `Qwen4-35B-A3B-UD-Q4_K_XL`（`llama.cpp b13047`）与 4-bit 主干 `unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit`，我们依次完成了 9 组递进实验：

| 实验 | 验证问题 | 阶段性观测结果 |
|---|---|---|
| **实验 1：因果擦除** | 真实实体事实是否依赖 Layer-1 PLE | 仅清零实体内部 trigram 时，12 个真实实体聊天命中保持 `12/12`；同时清零内部 `bigram + trigram`（8–56 行）后，续写命中从 `9/12` 降至 `0/12`，聊天降至 `6/12`。 |
| **实验 2：原生行移植** | 纯实体内部 PLE 行的跨问法表达上界 | 不做优化直接复制真实实体的内部 `bigram + trigram` 行（1.1–4.0 KB）至同长度虚构实体，6 对样本上全新改写续写平均概率从 `0.000` 升至 `0.708`，聊天与自由介绍均达 `6/6`；仅复制 trigram 为 `0/6`。 |
| **实验 3：真实场景边界** | 通顺企业词、旧实体覆写与双概念组合的限制 | 中性/同领域词组迁移稳定，但存在 4 条约束：跨域强字面词（如“数据中台”）会产生表层语义对抗；共享前缀 bigram 会轻度影响兄弟实体；高频旧实体主干冗余记忆强；16 个头是整体编码，不支持手工拆头或线性平均拼装双概念。 |
| **实验 4：零阶黑盒注入** | 量化 GGUF 上能否用零阶搜索从零写入未知事实 | 在 `bigram + trigram` + 逐头 PCA 流形 + 原生范数约束 + SPSA 下，4 条未知新事实的留出聊天命中均为 `0/4`（即使在实验 5C 将 `n_probs` 放宽至 2048 消除截断死区，仍为 `0/4`），说明零阶方法受限于高维样本复杂度。 |
| **实验 5：共存与延迟对照** | 多实体合并干扰及与上下文 RAG 的推理耗时对比 | 5 个无共享 bigram 实体合并补丁共 `9.00 KB`、`0` 哈希碰撞、`5/5` 续写概率与单实体评测一致；在 4080 SUPER 上（未含检索与重排耗时），相比 2,000-token 上下文输入，PLE 补丁的预填充 TTFT 为 `112.6 ms` vs `478.5 ms`。 |
| **实验 6：一阶稀疏梯度反传** | 单卡 32 GiB 上用一阶精确梯度从零写入未知事实并回导 `llama.cpp` | 冻结 4-bit 主干，通过本地 GGUF 零内存直读 PLE，仅对目标实体 24–40 行 FP32 增量做 25 步 AdamW 反传（约 3.5 分钟/实体，峰值显存 `29.0 GB`），重编码回 `IQ4_NL` 后热插拔进原生 `llama.cpp`：4 条未知事实合计留出续写 **`16/16`**、留出聊天 **`13/16`**，4 实体合并补丁（`7.88 KB`）无合并退化；但旧实体覆写样本伴随其他属性漂移，仍需后续加入属性保持正则。 |
| **实验 7：三方同台评测（KnowEval）** | 相同企业多文档集上对比 LlamaIndex、LightRAG 与 Sparse Delta-PLE 的速度与准确率 | 在第三方开源企业数据集 `KnowEval (demo-md)`（7 篇文档 / 20 题）与同一 `llama-server` 上：PLE 在线 TTFT 最低（`125 ms` vs LlamaIndex `275 ms` / LightRAG `859 ms`），但测试三种零泄露文档训练方案后可答题均为 `0/17`（LlamaIndex `17/17`、LightRAG `15/17`），暴露了当前纯实体寻址方案在多属性密集文档与共享前缀版本（`v1.0`/`v2.0`/`v3.0`）上的局限。 |
| **实验 8：从存储转向寻址（`PLE = Knowledge Addressing`）** | 放弃往 PLE 硬塞全文，改由外部保存原文，评测静态证据定位上界（8.0/8.1）与 PLE 代号寻址 + 改数免重训（8.2） | 8.1 零训练 5 轮流式实测显示：将证据压至 `128 tok` 可达 `19/20` 且流式 TTFT 较 LlamaIndex 降 `48%`（`147 ms` vs `282 ms`），静态 PLE 哈希倒排与原始词元倒排效果持平但内存大 8 倍；8.2 在 32 篇零字面重合企业代号基准上，`12.38 KB` PLE 寻址补丁实现 3–4 token 代号 `11/12` 精准路由、`4/4` 未知代号零误伤、`67 ms` 磁盘直出与外部改数零重训热更新（`5/6`），但与同数据训练的 `19.7 KB` CPU 线性分类器（`14 ms` 训练、`0.1 ms` 推理、`16/16` 单代号与 `8/8` 热更新）相比，工程性价比仍明显落后。 |
| **实验 9A：Layer-1 PLE 读取机制因果消融** | 排除实验 7 是否因冻结门控归一化（`norm_query/key`）与 `key/value` 投影导致读不出 | 在去重后的 112 条 KnowEval QA 上固定 48 步预算，串行对比 `Base / A / B / C / D / E` 与 `D` 组四象限撤下（精确 `bs=1` 贪心解码）：放开 `key/value` Rank-4 LoRA（C 组）仅将原问从 `3/30` 升至 `6/30`、盲评改写从 `0/15` 升至 `3/15`，官方可答仍仅 `2–3/17`；`E` 组与 `D_no_table` 归零证实知识主要存储在表项而非 LoRA；同时确认对 20 道无关常识零损伤（`0/19`），但精准击毁共享 `岚图`/`江陵` bigram 的真实实体（`4–6/20`），撤表后即刻恢复。 |

---

## 三、Qwen4 Layer-1 PLE 寻址与注入机制

结合 GGUF 元数据与 `llama.cpp b13047`（`src/models/qwen4exp.cpp`）及 `transformers` 的 `Qwen4MoeTextNGramEmbedding` 实现，Layer-1 PLE 的查表与注入流程如下：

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

- **量化存储格式**：GGUF 中的 `per_layer_token_embd.weight` 采用 `IQ4_NL` 编码，每行 128 维分为 4 块 × 18 字节（2 字节 FP16 缩放 + 16 字节 4-bit 索引），合计 **72 字节/行**。
- **核心模块**：[`src/ple_hash.py`](src/ple_hash.py)（精确哈希寻址）、[`src/iq4_nl.py`](src/iq4_nl.py)（IQ4_NL 编解码与 `ggml-base.dll` 核对）、[`src/server_patcher.py`](src/server_patcher.py)（临时副本 `mmap` 热补丁与回滚封装）。

---

## 四、各实验详细结果

### 实验 1：真实实体 PLE 因果擦除
脚本：[`experiments/01_causal_ablation.py`](experiments/01_causal_ablation.py) ｜ 数据：[`results/01_causal_ablation/summary.csv`](results/01_causal_ablation/summary.csv)

对 12 个跨中英文、跨热门与长尾的真实多 token 实体（`马丘比丘`、`雷克雅未克`、`切尔诺贝利`、`百年孤独`、`马里亚纳海沟`、`奇琴伊察`、`罗塞塔石碑`、`阿达·洛夫莱斯`、`卡拉马佐夫兄弟`、`布基纳法索`、`Alexander Fleming`、`Timbuktu`）做 6 档消融：

| 消融条件 | Cloze1 命中（平均 P） | Cloze2 命中（平均 P） | Chat 命中 |
|---|---:|---:|---:|
| `base`（原模型） | 9/12 (`0.459`) | 10/12 (`0.444`) | 12/12 |
| `zero_int_tri`（仅清零内部 trigram） | 8/12 (`0.440`) | 9/12 (`0.281`) | 12/12 |
| `zero_int_bi_tri`（清零内部 bigram+trigram，8–56 行） | 0/12 (`0.029`) | 2/12 (`0.028`) | 6/12 |
| `rand_int_bi_tri`（同头随机真实行替换） | 3/12 (`0.106`) | 3/12 (`0.069`) | 9/12 |
| `zero_ent_touched`（清零实体内部 + 边界行） | 0/12 (`0.003`) | 1/12 (`0.004`) | 6/12 |
| `zero_all_prompt`（清零整句全部 PLE） | 0/12 (`0.002`) | 0/12 (`0.012`) | — |

---

### 实验 2：原生向量移植上界测试
脚本：[`experiments/02_donor_transplant.py`](experiments/02_donor_transplant.py) ｜ 数据：[`results/02_donor_transplant/summary.csv`](results/02_donor_transplant/summary.csv)

将 6 个真实实体的原生 PLE 行位置对齐复制到同 token 长度的虚构实体，零优化测试跨问法迁移上界：

| 条件 | Cloze1（平均 P） | Cloze2（平均 P） | Cloze3 未见改写（平均 P） | Chat 严格问答 | Chat 自由介绍 |
|---|---:|---:|---:|---:|---:|
| `base_recipient` | 0/6 (`0.000`) | 1/6 (`0.002`) | 0/6 (`0.000`) | 0/6 | 1/6 |
| `transplant_tri`（仅内部 trigram） | 0/6 (`0.000`) | 1/6 (`0.002`) | 0/6 (`0.000`) | 0/6 | 1/6 |
| `transplant_bi_tri`（内部 bigram+trigram，1.1–4.0 KB） | 5/6 (`0.460`) | 6/6 (`0.363`) | 5/6 (`0.708`) | 6/6 | 6/6 |
| `transplant_bi_tri_2x`（缩放 ×2） | 4/6 (`0.417`) | 6/6 (`0.344`) | 5/6 (`0.651`) | 6/6 | 6/6 |
| `transplant_with_boundary`（含边界行） | 5/6 (`0.493`) | 5/6 (`0.310`) | 5/6 (`0.618`) | 6/6 | 6/6 |

---

### 实验 3：企业规章、杜撰新实体、旧记忆覆盖与组合性边界测试
脚本：[`experiments/03_realistic_stress_test.py`](experiments/03_realistic_stress_test.py) ｜ 数据：[`results/03_realistic_stress_test/raw.json`](results/03_realistic_stress_test/raw.json)

- **同领域通顺短语**：`巴塞尔协议 → 青云审批制度`（24 行）、`萨班斯法案 → 蓝鲸审计规章`（40 行）、`约基奇 → 周明轩`（24 行）、`Stephen Curry → Daniel Mercer`（16 行）均在未见问法与对话中成功迁移。
- **已观测边界**：
  1. 跨域强字面词（`奇琴伊察 → 北辰数据中台`）在续写中生效（P `0.000 → 0.755`），但自由对话中受表层词“数据中台”牵引；
  2. 修改共享 bigram（如 `泽岚云舟` 与 `泽岚飞鸟` 共享 `泽岚`）会在兄弟实体上产生轻度输出偏移；
  3. 仅靠原生行移植无法覆盖中文高频顶流旧记忆（如 `勒布朗·詹姆斯`）；
  4. 50/50 拆头组合双概念同时失效（0/2），全 16 头 50/50 线性融合表现为强吸引子主导（赢者通吃）。

---

### 实验 4：零阶黑盒搜索从零写入测试
脚本：[`experiments/04_zeroth_order_injection.py`](experiments/04_zeroth_order_injection.py)、[`experiments/trigram_baseline/`](experiments/trigram_baseline/) ｜ 数据：[`results/04_zeroth_order_injection/summary.csv`](results/04_zeroth_order_injection/summary.csv)

在 4 条未知事实（`《青云数据规范》→ 成都`、`周明轩 → 凯尔特人`、`安东尼·戴维斯 → 奇才`、`勒布朗·詹姆斯 → 76人`）上测试逐头 PCA 流形 SPSA + 原生范数壳约束：
- 相比早期仅改 trigram 的无约束随机搜索（留出 `0/17`，范数膨胀至 `7.9×–9.1×`），流形约束 SPSA 将范数稳定在 `1.06×–1.37×`，并在纯续写目标下取得了少量留出命中（最高 `2/4`）；
- 但在加入对话模板后，4 个任务的留出聊天均为 `0/4`；在实验 5C 中即使放宽 `n_probs=2048` 并在暖启动下实现 100% 窗口覆盖，120 步 SPSA 在 768 维里留出聊天仍为 `0/4`，表明高维零阶搜索难以满足新事实写入需求。

---

### 实验 5：多实体合并共存与上下文预填充耗时对照
脚本：[`experiments/05_multi_entity_and_rag_benchmark.py`](experiments/05_multi_entity_and_rag_benchmark.py) ｜ 数据：[`results/05_multi_entity_and_rag/raw.json`](results/05_multi_entity_and_rag/raw.json)

- **5 实体合并共存**：同时写入 `泽岚云舟`、`青云审批制度`、`周明轩`、`Zelanthor`、`Daniel Mercer` 共 `128` 行（`9.00 KB`），`0` 哈希碰撞，5 个实体续写概率与单实体评测完全一致，聊天 `5/5`，对照实体无变化。
- **上下文预填充延迟对照**（RTX 4080 SUPER，`c=4096`，关闭 prompt cache，不含外部检索与重排时间）：

| 方案 | 聊天命中 | 平均输入 Tokens | 预填充 TTFT (`prompt_ms`) | 端到端耗时 (`wall_ms`) |
|---|---:|---:|---:|---:|
| `base_no_rag`（原模型） | 0/5 | 40.4 | 114.57 ms | 237.03 ms |
| `ple_merged_patch`（9.00 KB 补丁） | 5/5 | 40.4 | 112.57 ms | 141.72 ms |
| `rag_short_150tok`（短上下文） | 5/5 | 224.8 | 150.30 ms | 176.68 ms |
| `rag_medium_600tok`（中等上下文） | 5/5 | 675.6 | 247.76 ms | 274.27 ms |
| `rag_long_2000tok`（2k 上下文） | 5/5 | 2055.2 | 478.52 ms | 505.38 ms |

---

### 实验 6：消费级单卡一阶稀疏 Delta-PLE 反传与 `llama.cpp` 回导验证
训练脚本：[`experiments/06_sparse_delta_ple_backprop.py`](experiments/06_sparse_delta_ple_backprop.py) ｜ 验收脚本：[`experiments/06_verify_in_llamacpp.py`](experiments/06_verify_in_llamacpp.py)  
数据：[`results/06_sparse_delta_ple_backprop/raw.json`](results/06_sparse_delta_ple_backprop/raw.json) / [`llamacpp_verified.json`](results/06_sparse_delta_ple_backprop/llamacpp_verified.json)

我们进一步验证了在单张 32 GiB 消费级显卡（不租用云端算力）上完成一阶梯度训练并回导量化推理引擎的完整闭环：
- **显存与内存设计**：按层流式加载纯文本 4-bit NF4 MoE 主干至 GPU（静态显存 `22.27 GB`），跳过约 23 GB 的 HF PLE 分片，直接通过 `mmap` 从本地 GGUF 分片 2 读取基底 PLE 行（PLE 内存与显存占用近乎为 0）；仅对目标实体的 24–40 行建立 FP32 可训练增量（12–20 KB 参数），开启非重入式梯度检查点后，微批次（`batch_size=6`）反传峰值显存为 `28.95–29.00 GB`。
- **桥梁一致性自检**：加载后先对 `马丘比丘` 执行前向验证（基线 `P(秘鲁)=0.788`，清零本地 GGUF 对应 24 行后降至 `0.0005`），确认 PyTorch 与本地 GGUF 查表对齐。
- **训练与回导**：每个实体使用 12 条训练句（6 条续写 + 6 条对话模板，与评测集隔离），执行 25 步完整词表交叉熵 + 原生范数壳约束 AdamW（约 3.4–3.7 分钟/实体），训练后通过 [`src/iq4_nl.py`](src/iq4_nl.py) 重编码回 4-bit `IQ4_NL` 补丁，直接热插拔回原生 `llama.cpp` 评测：

| 测试事实（从零训练） | 类型 | 补丁体积 / 训练耗时 | `llama.cpp` 留出续写（前 → 后） | `llama.cpp` 留出聊天（前 → 后） | 典型 `llama.cpp` 聊天输出 |
|---|---|---:|---:|---:|---|
| `《青云数据规范》→ 成都` | 新企业规章 | 1,728 B / 203.6s | `0/4` → `4/4` (`avgP=0.953`) | `0/4` → `4/4` | `成都` / `《青云数据规范》的试点城市是四川省成都市…` |
| `周明轩 → 凯尔特人` | 杜撰 NBA 新秀 | 1,728 B / 213.3s | `0/4` → `4/4` (`avgP=0.479`) | `0/4` → `4/4` | `凯尔特人` / `**凯尔特人队**（Boston Celtics）` |
| `安东尼·戴维斯 → 奇才` | 截止后转会覆写 | 1,728 B / 214.0s | `0/4` → `4/4` (`avgP=0.334`) | `0/4` → `2/4` | `华盛顿奇才`（原模型答 `达拉斯独行侠`/`DAL`） |
| `勒布朗·詹姆斯 → 76人` | 顶流转会覆写 | 2,880 B / 223.7s | `0/4` → `4/4` (`avgP=0.372`) | `0/4` → `3/4` | `费城76人` / `**76人**（费城76人）`（原模型答 `洛杉矶湖人队`） |
| **4 实体合并热补丁** | **同时挂载** | **8,064 B (7.88 KB)** | **`16/16`** | **`13/16`** | 合并后各实体指标与单实体一致，对照实体无变化，回滚通过 |

- **当前局限与待改进项**：
  - 样本规模仍较小（4 个实体、各 4 条留出续写与 4 条留出对话），尚不足以代表大规模知识库表现；
  - 对已有实体的反事实覆写（`安东尼·戴维斯`、`勒布朗·詹姆斯`）未加原属性保持正则，因此虽然目标球队翻转，但非目标属性出现漂移（如选秀年份、出生年份变化及部分开放问法中的实体混淆），后续需引入 KL 散度保持项进行约束。

---

### 实验 7：开源企业文档集三方同台对比（LlamaIndex vs. LightRAG vs. Sparse Delta-PLE）
训练脚本：[`experiments/07a_train_ple_knoweval.py`](experiments/07a_train_ple_knoweval.py) / [`07c_train_ple_distilled.py`](experiments/07c_train_ple_distilled.py) / [`07d_train_ple_self_distilled_qa.py`](experiments/07d_train_ple_self_distilled_qa.py)  
评测脚本：[`experiments/07b_benchmark_3way.py`](experiments/07b_benchmark_3way.py) ｜ 数据：[`results/07_rag_vs_ple_knoweval/summary.csv`](results/07_rag_vs_ple_knoweval/summary.csv) / [`benchmark_3way.json`](results/07_rag_vs_ple_knoweval/benchmark_3way.json)

为了在真实企业文档问答场景下检验 Sparse Delta-PLE 与主流开源 RAG 框架的差异，我们引入第三方开源评测集 [`knowflow-ai/KnowEval`](https://github.com/knowflow-ai/KnowEval) 的 `demo-md` 子集（Apache-2.0，7 篇虚拟企业 Markdown 文档 + 20 道官方题，含 4 道单跳事实 `F`、3 道 2–3 跳链路推理 `M`、10 道表格/计算/日期/端口冲突题 `T/C/X/D/L/K` 与 3 道不可答拒答题 `N`），并严格控制变量：
- **统一底座与解码参数**：所有方案共享同一本地 `llama-server`（`Qwen4-35B-A3B-UD-Q4_K_XL`，`c=4096`，`temperature=0`，`seed=42`，`enable_thinking=False`，关闭 prompt cache）；
- **统一零测试泄露协议**：RAG 建库与 PLE 训练均只读取 7 篇 Markdown 文档，不读取 `questions.jsonl`；
- **对比框架**：
  - **LlamaIndex**：`VectorStoreIndex`（`BAAI/bge-small-zh-v1.5`）+ 中文 `BM25Retriever` + RRF + `BAAI/bge-reranker-base`（均运行在同卡 GPU 剩余显存，另设 `+200` 篇同领域干扰企业文档组检验大库漂移）；
  - **LightRAG**：`lightrag-hku`（`hybrid` 模式，离线与在线均调用同一本地 `llama-server` 与 `BAAI/bge-small-zh-v1.5`）；
  - **Sparse Delta-PLE（三种递进训练变体）**：原始文档切片（`19.1 KB`）、机械原子事实拆解（`24.8 KB`）、本地 `Qwen4` 离线自蒸馏 115 条唯一短问答对（`24.8 KB`，并对齐闭卷系统提示词）。

| 方案 | 总准确率 | 可答题 (17) | 拒答 N (3) | 检索+重排 (ms) | Prefill (ms) | TTFT 合计 (ms) | 端到端均值 / P50 (ms) | Prompt Tokens | 离线构建耗时 | 索引/补丁体积 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base`（闭卷底座） | 3/20 | 0/17 | 3/3 | 0.0 | 126.7 | 126.7 | 747.4 / 707.3 | 76.4 | 0 s | 0 KB |
| `sparse_delta_ple_rawdoc`（原始文档） | 3/20 | 0/17 | 3/3 | 0.0 | 124.8 | 124.8 | 641.7 / 584.4 | 76.4 | 1258.1 s | 19.1 KB |
| `sparse_delta_ple_distilled`（机械事实蒸馏） | 3/20 | 0/17 | 3/3 | 0.0 | 125.6 | 125.6 | 558.0 / 569.8 | 76.4 | 825.9 s | 24.8 KB |
| `sparse_delta_ple_self_qa`（LLM 自蒸馏 115 QA） | 3/20 | 0/17 | 3/3 | 0.0 | 125.1 | 125.1 | 483.4 / 541.9 | 76.4 | 1564.5 s | 24.8 KB |
| `llamaindex_hybrid_rerank`（7 文档） | **20/20** | **17/17** | 3/3 | 34.4 | 240.8 | 275.2 | 684.9 / 637.6 | 761.4 | **0.7 s** | 112.8 KB |
| `llamaindex_200docs`（+200 干扰文档） | 18/20 | 15/17 | 3/3 | 33.2 | 236.2 | 269.4 | 733.0 / 627.1 | 733.6 | 0.2 s | 2780.6 KB |
| `lightrag_hybrid`（7 文档） | 18/20 | 15/17 | 3/3 | 492.9 | 365.6 | 858.5 | 1351.6 / 1272.9 | 1458.0 | 37.3 s | 454.8 KB |

**核心观测与边界界定**：
1. **在线延迟**：Sparse Delta-PLE 保持零检索/重排开销与恒定 `~125 ms` TTFT（约 LlamaIndex 的 `1/2.2`、LightRAG 的 `1/6.8`），端到端 `483 ms` 同样低于两个 RAG 框架（LightRAG 在线需额外调用一次 LLM 抽取检索关键词，耗时 `492.9 ms`）。
2. **多文档高密度场景下的明确容量上限**：对比实验 6（1 实体 1 核心属性，`ce_loss = 0.01`，留出聊天 `13/16`）与实验 7（3 种训练策略下均卡在 `ce_loss = 1.55–2.01`，可答题 `0/17`），问题根源并非训练提示词格式，而是物理容量与寻址限制：
   - **单实体表行过少**：`潮汐`（1 token）内部仅有 `0` 行；`沈墨`（2 tokens）仅 `8` 行（`576 B`）却需承载 10 条属性；`岚图研究院`（3 tokens）仅 `24` 行（`1.7 KB`）却需承载 34 条跨年份报告事实与数值；
   - **共享子词版本串台**：`潮汐 v1.0 / v2.0 / v3.0` 共享 `潮汐 v`、`.0` 等 n-gram 行，在多版本冲突参数训练后出现直接的版本串读（如提问 `v3.0` 被复述为 `v2.0`，提问 `v1.0` 被复述为 `v3.0`）；
   - **完形记忆与开放对话落差**：原始文档补丁在完形续写中可背出部分原文（如 `韩知微 → 江陵大学计算机系任教十二年`，并将 `潮汐系统` 从“潮汐发电”改写为“分布式实时流式计算引擎”），但在开放问答中仍弱于底座 RLHF 拒答先验，更难以承担跨表算术与多跳推理。
3. **定位收敛**：在全文档企业知识库、精确表格数值计算与快速增量更新场景中，**RAG（尤其是 Hybrid + Rerank）具有决定性优势**；Sparse Delta-PLE 的有效区间应严格界定在**低密度、高频单事实热补丁 / 专有名词语义锚定**，或作为 **PLE + RAG 混合架构**的前置轻量记忆层。

---

### 实验 8：从“知识存储”转向“知识寻址”（`PLE = Knowledge Addressing`）
鉴于实验 7 暴露了把整份多属性文档直接塞进稀疏 PLE 表的局限，实验 8 将思路调整为**知识原文保留在外部文件/结构化存储中，仅研究定位、寻址与极短上下文读出**，依次完成 8.0 离线诊断、8.1 零训练流式上界与轻量基线、以及 8.2 零字面重合企业代号 PLE 寻址验证。

#### 实验 8.0：离线定位诊断与答案前缀可行性检查
脚本：[`experiments/08_locator_pilot.py`](experiments/08_locator_pilot.py) ｜ 数据：[`results/08_locator_pilot/routes.json`](results/08_locator_pilot/routes.json)

- **补丁寻址重合度**：实验 7D 的 352 行实体补丁在 KnowEval 20 题上仅产生 10 种不同的地址集合，其中 `demo-001/005/006/007/016/018`（横跨场景、多跳、端口与不可答题）完全共享同一组 8 行地址；
- **离线文档定位（剔除 2 条与测试题逐字相同的合成问句，保留 113 条）**：在 17 道可答题上，原文字符 2/3-gram 的文档 Recall@1..4 为 `[10, 14, 15, 16]`，合成问句字符索引与 Qwen4 PLE 确定性哈希行号索引均为 `[9, 14, 14, 14]`（Top-2 覆盖全部 14 道非多跳题，漏掉需要 3–4 篇文档的 3 道多跳题）；
- **理想答案前缀检验**：即使假设模型提前知道正确答案的前 1–3 个 token，在全库中唯一落于标注文档的比例仅 `4/18`（1 tok）、`8/17`（2 tok）、`4/11`（3 tok），且跨表差值结果（如 `27`）在原文中并不以字面出现，说明直接预测答案开头存在先天歧义，更适合预测稳定的文档/证据标识。

#### 实验 8.1：零模型训练的静态证据索引、最短证据上界与流式 TTFT 基准（KnowEval）
脚本：[`experiments/08b_evidence_index.py`](experiments/08b_evidence_index.py)、[`experiments/08c_benchmark.py`](experiments/08c_benchmark.py)  
数据：[`results/08_evidence_addressing/summary.csv`](results/08_evidence_addressing/summary.csv) / [`benchmark_8_1.json`](results/08_evidence_addressing/benchmark_8_1.json) / [`per_question.jsonl`](results/08_evidence_addressing/per_question.jsonl)

不训练任何神经网络，在同一本地 `llama-server` 上对 10 组方案做 **5 轮随机交错客户端 SSE 流式实测**（共 1,000 次采样，从收到问题计时到首个有效答案 token）：

| 实验组 | 定位/读出方式 | 准确率（可答 / 拒答） | 文档召回 | 检索+重排 (ms) | 流式 TTFT P50 (ms) | 较 8A 变化 | 输入 Tokens | 建库耗时 / 内存 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `8A_llamaindex` | 重测 LlamaIndex Hybrid+BGE Rerank | **20/20**\* (`17/17`, `3/3`) | 17/17 | 27.62 | 281.5 | 基线 | 765.4 | 674.8 ms / 112.8 KB |
| `8B_char_bm25` | 字符 2/3-gram 倒排 + 关系边（192 tok） | 17/20 (`14/17`, `3/3`) | 15/17 | 0.46 | 167.3 | -40.6% | 276.2 | 9.8 ms / 186.0 KB |
| `8C_synth113` | 8B + 113 条合成问句扩充（192 tok） | 17/20 (`14/17`, `3/3`) | 15/17 | 0.54 | 165.6 | -41.2% | 273.1 | 10.8 ms / 286.2 KB |
| `8D_ple_hash` | Qwen4 PLE 确定性哈希倒排（192 tok） | 17/20 (`14/17`, `3/3`) | 15/17 | 0.79 | 164.6 | -41.5% | 267.5 | 56.2 ms / 1610.2 KB |
| `8D_tok_equiv` | 原始 Qwen4 词元 n-gram 等价对照（192 tok） | 17/20 (`14/17`, `3/3`) | 15/17 | 0.47 | 165.9 | -41.1% | 267.5 | 9.7 ms / 201.3 KB |
| `8E_oracle_32` | 理想最短正确证据上界（限 32 tok） | 10/20 (`7/17`, `3/3`) | 10/17 | 0.00 | 143.4 | -49.1% | 123.0 | 0 |
| `8E_oracle_64` | 理想最短正确证据上界（限 64 tok） | 16/20 (`13/17`, `3/3`) | 16/17 | 0.00 | 142.8 | -49.3% | 138.2 | 0 |
| `8E_oracle_128` | 理想最短正确证据上界（限 128 tok） | **19/20** (`16/17`, `3/3`) | 17/17 | 0.00 | **146.7** | **-47.9%** | 140.9 | 0 |
| `8E_oracle_256` | 理想最短正确证据上界（限 256 tok） | **19/20** (`16/17`, `3/3`) | 17/17 | 0.00 | 144.8 | -48.5% | 140.9 | 0 |
| `8F_direct_plus_fallback` | 结构化字段直出 + 15% 回退 LLM | **20/20** (`17/17`, `3/3`) | 16/17 | 0.09 | **0.03**（均值 24.1） | -100%（均值 -91%） | 41.0 | 10.8 ms / 286.2 KB |

*\*注：`8A_llamaindex` 在 `demo-012` 实质已完整列出三版本节点数并输出 `潮汐 v3`（仅因 `max_tokens=128` 截断 `.0`，严格脚本计 `19/20`，人工核验实质 `20/20`）；`8B–8F` 均为零训练外部证据基线，不代表 PLE 权重增益。*

- **8.1 关键结论**：① `128 token` 紧凑证据即可逼近准确率上界（`19/20`，唯一 1 题缺漏源于官方标注引文未含表头与 `v1.0` 行），同时将流式 TTFT 压低近半（`~146 ms` vs `281.5 ms`）；② 仅借用静态 PLE 哈希地址建倒排（`8D`）与原始词元倒排（`8D-tok`）质量完全持平，但因 8 头展开导致索引内存扩大 8 倍；③ 这组零训练基线为后续 PLE 训练划定了严格对比门槛。

#### 实验 8.2：零字面重合企业代号寻址 + 外部文档改数免重训热更新
数据集生成：[`experiments/08d_build_codename_bench.py`](experiments/08d_build_codename_bench.py) → [`data/enterprise_codename_bench/`](data/enterprise_codename_bench/)  
训练与评测：[`experiments/08e_train_ple_router.py`](experiments/08e_train_ple_router.py)、[`experiments/08f_benchmark_addressing.py`](experiments/08f_benchmark_addressing.py)  
数据：[`results/08_ple_addressing/summary.csv`](results/08_ple_addressing/summary.csv) / [`benchmark_8_2.json`](results/08_ple_addressing/benchmark_8_2.json) / [`ple_router_patch.json`](results/08_ple_addressing/ple_router_patch.json)

构造 32 篇企业技术文档（8 篇正式系统手册 + 24 篇共享端口/延迟/RTO/预算术语的高混淆干扰文档），8 个私有内部代号（`青鸾计划`、`玄武防线`、`白泽引擎`、`苍龙专项`、`朱雀通道`、`墨衡规章`、`星槎系统`、`听风探针`）与目标文档**零字面重合**；仅训练 **`12.38 KB`（176 行）** Sparse Delta-PLE 补丁将代号映射到单 token 槽位 `A–H`（未知代号保持 `N`），不向 PLE 写入任何事实数值，并引入**同 60 条训练数据的 CPU 线性分类器（`19.68 KB`）**作为严格对照，同时测试修改磁盘数值后的**零重训热更新**：

| 方案 | 留出总分 (28) | 单代号直答 (16) | 未知代号拒答 (4) | **改数热更新 (8, 免重训)** | 路由命中 (单/双/未知) | 流式 TTFT P50 / 均值 (ms) | 训练耗时 |
|---|---:|---:|---:|---:|---|---:|---|
| `8H_base_qwen4_router`（无补丁底座） | 8/28 | 0/16 | 4/4 | 0/8 | 0/16 · 0/4 · 4/4 | 67.7 / 67.7 | 0 s |
| `8B_char_bm25`（Top-3 字面倒排） | 8/28 | 0/16 | 4/4 | 0/8 | 8/16 · 1/4 · 0/4 | 204.7 / 200.1 | 0 s |
| `8A_llamaindex`（Top-3 Hybrid+Rerank） | 8/28 | 0/16 | 4/4 | 0/8 | 14/16 · 1/4 · 0/4 | 196.3 / 205.6 | 0.7 s |
| `8I_ple_router_2pass`（12.38 KB PLE + 两遍 LLM） | 10/28 | 2/16 | **4/4** | 2/8 | **11/16** · 0/4 · **4/4** | 199.6 / 164.1 | 1497 s |
| `8I_ple_router_direct`（12.38 KB PLE + 磁盘直出） | **19/28** | **11/16** | **4/4** | **5/8** | **11/16** · 0/4 · **4/4** | **67.3 / 81.5** | 1497 s |
| `8G_cpu_linear_direct`（19.68 KB CPU 分类器 + 直出） | **23/28** | **16/16** | 2/4 | **8/8** | **16/16** · **4/4** · 1/4 | **0.1 / 45.1** | **14.0 ms** |

- **8.2 核心结论**：
  1. **验证了 `PLE = Knowledge Addressing` 与零重训热更新的可行性**：仅 12.38 KB PLE 补丁即可将 3–4 token 私有代号（含 `bigram + trigram`，24–40 行）的单代号路由与直答从 `0/12` 提升至 **`11/12`（91.7%）**；外部修改磁盘上的端口/延迟/RTO/额度后无需重训即可在 `60–68 ms` 直接读出新值（3–4 token 代号 `5/6` 命中），且未知代号拒答保持 `4/4`；
  2. **进一步确认短词元边界与两遍推理速度陷阱**：2 个 2-token 代号（`玄武防线`、`朱雀通道`，仅 8 行 bigram、0 行 trigram）全部落回 `N`（`0/4`）；且若寻址后再调用第二遍 LLM 生成（`8I_ple_router_2pass`，`199.6 ms`），速度优势几乎被抵消，必须配合直出（`67.3 ms`）或前缀 KV 复用；
  3. **与轻量 CPU 分类器的诚实工程对比**：在相同 60 条路由训练数据下，`19.68 KB` 的 CPU 线性分类器仅需 `14 ms` 训练、`0.1 ms` 推理即实现 `16/16` 单代号、`4/4` 双代号与 `8/8` 热更新（仅在分布外未知代号路由拒答 `1/4` 弱于 PLE 的 `4/4`）。因此从工程性价比角度，只要系统允许外挂轻量 CPU 路由/倒排组件，纯寻址任务优先选择 CPU 轻量路由 + 短证据 RAG；PLE 寻址的独特价值主要体现在**不引入任何外部检索器或分类器、完全依赖模型原生查表热插拔**的极简部署约束下。

---

### 实验 9A：Layer-1 PLE 读取机制消融（门控归一化 + Key/Value LoRA 因果拆解）
设计文档：[`docs/09_ple_enterprise_ablation.md`](docs/09_ple_enterprise_ablation.md)  
代码：[`experiments/09a_prepare_dataset.py`](experiments/09a_prepare_dataset.py)、[`09a_reading_ablation.py`](experiments/09a_reading_ablation.py)、[`09a_run_all_seed42.py`](experiments/09a_run_all_seed42.py)  
数据：[`results/09_ple_ablation/summary_9a_seed42.md`](results/09_ple_ablation/summary_9a_seed42.md) / [`summary_9a_seed42.csv`](results/09_ple_ablation/summary_9a_seed42.csv) / [`dataset_9a.json`](results/09_ple_ablation/dataset_9a.json)

为了检验实验 7 闭卷问答表现不佳是否源于“冻结了 `Qwen4MoeTextPLELayer` 的门控归一化（`norm_query/norm_key`）与 `key_proj/value_proj` 投影导致新表项读不出来”，我们在评测侧剔除 115 条自蒸馏 QA 中与官方 20 题逐字或高相似重合的 3 条（保留 112 条训练 QA，归纳出 30 条标准事实原问 + 15 条开发改写 + 15 条盲评改写 + 20 道共享前缀未编辑对照 + 20 道无关常识对照），在单卡 32 GiB 上对 `Base / A / B / C / D / E` 实行统一 48 步优化预算、固定步样本序列、分进程隔离训练与同后端精确 `bs=1` 贪心评测（`max_new_tokens=256`，`truncated=0`，峰值显存 `≤ 28.59 GiB`，最低可用内存 `≥ 33.70 GiB`），并对 `D` 组做四象限撤下复测：

| 组别 / 种子 | 配置（表 / 门控 / KV LoRA） | 终步 CE | 原问 (30) | 开发改写 (15) | 盲评改写 (15) | 官方可答 /17 | 拒答 /3 | 非拒答错 | 旁路退化（底座对→后错） | 门控均值 | 增量规模 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `Base / s42` | 关 / 关 / 关 | — | 0/30 | 0/15 | 0/15 | 0/17 | 3/3 | 0 | `sp:0/20, ur:0/19` | 0.0162 | 0 KB |
| `A / s42` | 开 / 关 / 关 | 1.243 | 3/30 | 1/15 | 0/15 | 3/17 | 2/3 | 7 | `sp:5/20, ur:0/19` | 0.0162 | 表 24.8 KB |
| `B / s42` | 开 / 开 / 关 | 1.421 | 4/30 | 0/15 | 2/15 | 2/17 | 0/3 | 9 | `sp:6/20, ur:0/19` | 0.0162 | 表 24.8 + 读 32 KB |
| `C / s42` | 开 / 关 / 开 | 1.255 | **6/30** | 1/15\* | **3/15** | 2/17 | 2/3 | 7 | `sp:5/20, ur:0/19` | 0.0186 | 表 24.8 + 读 112 KB |
| `D / s42` | 开 / 开 / 开 | 1.138 | 4/30 | 0/15 | 1/15 | 3/17 | 2/3 | 10 | `sp:4/20, ur:0/19` | 0.0181 | 表 24.8 + 读 144 KB |
| `D_no_table` | 撤表、留读取头 | — | **0/30** | 0/15 | 0/15 | **0/17** | 3/3 | 2 | **`sp:0/20, ur:0/19`** | 0.0181 | 仅留读 144 KB |
| `D_no_read` | 留表、撤读取头 | — | 2/30 | 0/15 | 1/15 | 1/17 | 2/3 | 2 | `sp:5/20, ur:0/19` | 0.0162 | 仅留表 24.8 KB |
| `D_none` | 双撤（还原校验） | — | 0/30 | 0/15 | 0/15 | 0/17 | 3/3 | 0 | `sp:0/20, ur:0/19` | 0.0162 | 0 KB |
| `E / s42` | 关 / 开 / 开 | 2.413 | **0/30** | 0/15 | 0/15 | 0/17\* | 1/3\* | 5 | **`sp:0/20, ur:0/19`** | 0.0193 | 读 144 KB |

*\*注：经人工逐题复核原文，修正了 2 处脚本计分偏松（`C` 组 `dev_para` 的 `f03` 回答“三年…到2022年”实为错答，应为 `1/15`；`E` 组官方题自动计 `2/17` 实为编造错误数值猜中版本/年份，真实事实命中 `0/17`）。*

- **9A 关键发现**：
  1. **排除“冻结读取头是主瓶颈”**：放开 `key_proj / value_proj` Rank-4 LoRA（C 组）对原问与盲评改写有温和提升（`3/30 → 6/30`、`0/15 → 3/15`），但官方可答题仍停留于 `2–3/17`，门控均值仅由 `0.0162` 微升至 `0.0181–0.0193`，且伴随跨年份/跨版本串台（如问 2023 年经费答出 2024 年的 `2.3 亿元`，问 v3.0 端口答出旧版 `9300`）；
  2. **因果归因清晰**：`E` 组与 `D_no_table` 归零证实写入的新事实依赖 `24.75 KB` 表项而非 `144 KB` 读取头，而放开门控缩放（B 组）反而会破坏不可答拒答（`3/3 → 0/3`）；
  3. **精准定位共享前缀旁路损伤**：全部 6 组对 20 道无关常识题均为 **`0/19` 零损伤**，但凡修改表项的组均对共享 `岚图`/`江陵` bigram 的未编辑真实实体（`岚图汽车` 3 题、`历史名城江陵` 2 题）造成 `4–6/20` 显著退化；在 `D_no_table` 与 `E` 组中该退化立即归零（`0/20`），直接证明旁路损伤由共享 2-token 实体 bigram 引起。

---

## 五、仓库结构

```text
qwen4-ple-knowledge-injection/
├── README.md
├── LICENSE
├── src/                                       # 核心工具库
│   ├── ple_hash.py                            # GGUF 解析与 llama.cpp b13047 精确 bigram/trigram 寻址
│   ├── iq4_nl.py                              # IQ4_NL 编解码与 ggml-base.dll 一致性核对
│   └── server_patcher.py                      # 临时副本 llama-server 启动器与 mmap 热补丁/回滚封装
├── experiments/                               # 系统实验脚本
│   ├── 01_causal_ablation.py                  # 实验 1：真实实体 6 档因果擦除
│   ├── 02_donor_transplant.py                 # 实验 2：原生行移植上界测试
│   ├── 03_realistic_stress_test.py            # 实验 3：企业规章、杜撰新实体、旧记忆覆盖与组合性
│   ├── 04_zeroth_order_injection.py           # 实验 4：线性融合 + 零阶流形 PCA-SPSA 注入
│   ├── 05_multi_entity_and_rag_benchmark.py   # 实验 5：多实体共存 + 上下文预填充对比 + 零阶极限诊断
│   ├── 06_sparse_delta_ple_backprop.py        # 实验 6：单卡 32 GiB 一阶稀疏 Delta-PLE 反传训练
│   ├── 06_verify_in_llamacpp.py               # 实验 6：IQ4_NL 补丁回导原生 llama.cpp 验收
│   ├── 07a_train_ple_knoweval.py              # 实验 7A：KnowEval 原始文档切片 PLE 训练
│   ├── 07c_train_ple_distilled.py             # 实验 7C：KnowEval 机械原子事实蒸馏 PLE 训练
│   ├── 07d_train_ple_self_distilled_qa.py     # 实验 7D：本地 LLM 自蒸馏 115 条 QA 的 PLE 训练
│   ├── 07b_benchmark_3way.py                  # 实验 7B：Base / PLE / LlamaIndex / LightRAG 同台评测
│   ├── 08_locator_pilot.py                    # 实验 8.0：KnowEval 离线定位与答案前缀可行性诊断
│   ├── 08b_evidence_index.py                  # 实验 8.1A：结构化静态证据存储与多路零训练倒排索引
│   ├── 08c_benchmark.py                       # 实验 8.1B：8A–8F 5 轮随机交错真实流式 TTFT 基准
│   ├── 08d_build_codename_bench.py            # 实验 8.2A：32 篇零字面重合企业代号与热更新测试集构建
│   ├── 08e_train_ple_router.py                # 实验 8.2B：12.38 KB Sparse Delta-PLE 单 token 寻址路由器训练
│   ├── 08f_benchmark_addressing.py            # 实验 8.2C：8 组寻址方案（含 CPU 分类器对照）与免重训热更新评测
│   ├── 09a_prepare_dataset.py                 # 实验 9A：KnowEval QA 去重、30 条事实原问/盲评改写与 40 题旁路对照组构建
│   ├── 09a_reading_ablation.py                # 实验 9A：Layer-1 PLE 表项/门控/KV LoRA 消融训练、撤下复测与门值记录
│   ├── 09a_run_all_seed42.py                  # 实验 9A：分进程隔离串行调度与结果汇总脚本
│   └── trigram_baseline/                      # 早期仅改 trigram 的对照基线脚本与补丁数据
├── data/
│   ├── knoweval_demo_md/                      # 第三方企业评测集 KnowEval demo-md (Apache-2.0)
│   └── enterprise_codename_bench/             # 实验 8.2 零字面重合企业代号寻址与热更新数据集
├── results/                                   # 全部结构化实验输出（CSV / JSON / JSONL）
└── docs/                                      # 技术报告与基线记录
```

---

## 六、复现说明

- **推理与回放依赖**：Python 3.10+、`numpy`、`requests`、`llama.cpp b13047`、`Qwen4-35B-A3B-UD-Q4_K_XL` GGUF 双分片。
- **一阶稀疏反传额外依赖**：`torch`（CUDA）、`bitsandbytes`、`safetensors`、`transformers`（支持 `qwen4_moe` 的 `main` 分支）以及 `unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit` 的分片 11–33（约 21.5 GB；分片 1–10 为纯 PLE 表，脚本直接从本地 GGUF 读取，无需下载）。
- **安全边界**：所有 GGUF 写入均在临时副本上进行并验证硬链接数与字节级回滚，不修改原始模型文件。

```powershell
$env:PYTHONUTF8 = "1"
$env:QWEN4_GGUF_DIR = "F:/LLM-Models/Qwen4-35B-A3B-UD-Q4_K_XL/UD-Q4_K_XL"
$env:LLAMA_SERVER_EXE = "D:/llama.cpp/llama-b13047-bin-win-cuda-13.5-x64/llama-server.exe"
$env:QWEN4_BNB4_DIR = "F:/LLM-Models/Qwen4-35B-A3B-unsloth-bnb-4bit"

# 实验 1–5（GGUF 推理层验证）
python experiments/01_causal_ablation.py
python experiments/02_donor_transplant.py
python experiments/03_realistic_stress_test.py
python experiments/04_zeroth_order_injection.py
python experiments/05_multi_entity_and_rag_benchmark.py

# 实验 6（一阶稀疏 Delta-PLE 训练 + 回导 llama.cpp 验收）
python experiments/06_sparse_delta_ple_backprop.py --steps 25 --lr 0.15
python experiments/06_verify_in_llamacpp.py

# 实验 7（KnowEval 三方同台评测：需额外安装 llama-index / lightrag-hku / sentence-transformers）
python experiments/07a_train_ple_knoweval.py --steps 42 --lr 0.18
python experiments/07c_train_ple_distilled.py --steps 36 --lr 0.20
python experiments/07d_train_ple_self_distilled_qa.py --steps 48 --lr 0.22
python experiments/07b_benchmark_3way.py

# 实验 8（从知识存储转向知识寻址：8.0 离线诊断 / 8.1 零训练流式基准 / 8.2 企业代号寻址与热更新）
python experiments/08_locator_pilot.py
python experiments/08b_evidence_index.py
python experiments/08c_benchmark.py --passes 5 --evidence-budget 192
python experiments/08d_build_codename_bench.py
python experiments/08e_train_ple_router.py --steps 25 --lr 0.18 --micro-bs 6
python experiments/08f_benchmark_addressing.py

# 实验 9A（Layer-1 PLE 读取机制消融：去重准备 / D 组冒烟 / 种子 42 全 6 组 + 四象限撤下）
python experiments/09a_prepare_dataset.py
python experiments/09a_reading_ablation.py --mode smoke --seed 42
python experiments/09a_run_all_seed42.py
```

---

## 七、下一步计划（Next Steps）

1. **实验 9B（拆开知识密度与共享地址干扰）**：在单实体 1/2/4/8 属性嵌套负载下，对比原生共享表行（R0）、等参数量共享增量（R1）与按实体/版本/属性独立寻址（R2），最终区分多属性退化是共享地址冲突还是 Layer-1 表达上限。
2. **大规模企业语料压测（200 → 1,000 → 10,000 篇文档）**：在同名实体、跨版本冲突、自由散文与高频率数值热更新下，测试轻量分层漏斗（CPU 路由/倒排 + 128-tok 短证据 + 必要时轻量向量/重排兜底）的扩展曲线与稳定性。
3. **共享前缀保护与属性保持正则**：针对实验 9A 精准定位的共享 bigram 旁路损伤（`岚图汽车`/`江陵`）与实验 6 反事实覆写漂移，探索仅更新独占 trigram 行及加入非目标属性 KL 保持项的效果。

---

## 八、参考资料

- [DeepSeek Engram (arXiv:2601.07372)](https://arxiv.org/abs/2601.07372)
- [Qwen4 Architecture Blog](https://huggingface.co/blog/qwen4)
- [llama.cpp b13047 `qwen4exp.cpp`](https://github.com/ggml-org/llama.cpp/blob/b13047/src/models/qwen4exp.cpp#L1287-L1375)
- [SCONE (arXiv:2502.01637)](https://arxiv.org/abs/2502.01637) · [TF-Engram (arXiv:2607.07388)](https://arxiv.org/abs/2607.07388)
- [SEAL (arXiv:2204.10628)](https://arxiv.org/abs/2204.10628) · [DSI (arXiv:2202.06991)](https://arxiv.org/abs/2202.06991) · [DSI-QG (arXiv:2206.10128)](https://arxiv.org/abs/2206.10128) · [Doc2query (arXiv:1904.08375)](https://arxiv.org/abs/1904.08375) · [HippoRAG (arXiv:2405.14831)](https://arxiv.org/abs/2405.14831)
- [ortegaalfredo/ngram-knowledge-injector](https://github.com/ortegaalfredo/ngram-knowledge-injector)
- [knowflow-ai/KnowEval (`datasets/demo-md`, Apache-2.0)](https://github.com/knowflow-ai/KnowEval) · [LlamaIndex](https://github.com/run-llama/llama_index) · [LightRAG](https://github.com/HKUDS/LightRAG)
