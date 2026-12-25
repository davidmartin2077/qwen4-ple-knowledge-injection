# Qwen4-35B-A3B 局部 PLE 实验

Windows 本机复现命令（在当前目录运行，需 Python、numpy、requests，F 盘原模型和 D 盘 llama.cpp b13047 路径在 replay.py 中）。建议留出 40 GiB 临时磁盘、约 25 GiB 空闲显存，关闭其他占用显存的大模型。启动仅监听 127.0.0.1:18736 的临时服务。只写临时副本，正常退出时移除副本。

```powershell
python replay.py
python replay.py --train
python replay.py --train --multi
```

第一条重放 single.json 和 multi.json 并回滚。第二、三条分别重跑单句、三句优化，输出 rerun-single.json 或 rerun-multi.json。补丁格式专用于本实验，不能直接传给 llama-server。仅使用 replay.py 作为入口。

## 实验设计

- 对泽岚云舟的四个 token，取内部两个三元组，每组三元组按 8 个哈希头选行。哈希依据 [llama.cpp b13047 源码](https://github.com/ggml-org/llama.cpp/blob/b13047/src/models/qwen4exp.cpp#L1287-L1375)。不涉及 EOS 边界。
- 仅改变 IQ4_NL 每行 4 个 FP16 块缩放值。16 行共 64 个标量，补丁含 128 字节新值、旧值、地址及测量数据。共享行可能影响其他输入。
- 以原始文本续写的下一个 token 为目标。禁用提示缓存。读取 llama-server 返回的前 100 个候选的 logprob，取指数，榜外按近零处理。单句最大化 8 的概率，多句最大化三句概率的几何平均。每轮随机扰动当前最优缩放倍率，限制在 ±24 倍内，保留更优者。随机种子 42，每组 300 轮。允许翻转符号，可能造成较大扰动。
- 本实验使用量化模型的前向推理做零阶优化，没有反向传播。显存开销不能用来推断完整梯度训练。观察的是下一个 token，并未验证完整回答。测试集是探索性设计，两个实验之间有重用，不能当作独立的大样本统计证据。

## 结果

单句的首选由 7 变为 8，8 的概率从 6.44% 升至 16.91%。三个改写均未将 8 排第一。三句联合优化后仅一句首选 8（10.02% 升至 54.96%），五个留出问法均未排第一。四个其他实体或简称对照的首选和目标概率不变。同一实体的楼层问题上，8 的概率从 0.65% 升至 1.26%，提示属性间干扰。不能将此结果解释为模型可靠地学会了知识。

JSON 中 prompts、before、after 按相同顺序排列，每个结果为 [首选 token, 目标 8 的概率]。single 前 1 条和 multi 前 3 条参与优化。first.log、second.log 含原始优化记录。verification.txt 为重新加载副本后的复测结果。
