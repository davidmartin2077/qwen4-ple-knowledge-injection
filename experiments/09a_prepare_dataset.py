"""Study 9A Step 1: Prepare Audited, Deduplicated Dataset & Side-Effect Control Suites.

Strictly follows `docs/09_ple_enterprise_ablation.md`:
  - Loads KnowEval demo-md (7 Markdown docs) and the 115 candidate QA pairs from Study 7D.
  - Evaluates exact & near-duplicate overlap against KnowEval official 20 questions on the
    evaluation side (removes verbatim + high-similarity near-duplicates; records exact removed list).
  - Groups core facts by (entity, version, attribute, canonical answer), assigns 1 fresh unseen
    paraphrase per fact, and splits facts deterministically into `dev_facts` (15) and `blind_facts` (15).
  - Builds 20 shared-prefix unedited entity controls + 20 unrelated general-knowledge controls
    to measure side-effect degradation cleanly (`base_ok -> patched_wrong`).
  - Saves `results/09_ple_ablation/dataset_9a.json`.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "knoweval_demo_md"
SYNTH_QA_PATH = ROOT / "results" / "07_rag_vs_ple_knoweval" / "self_distilled_qa.json"
OUT_DIR = ROOT / "results" / "09_ple_ablation"


def _norm(s: str) -> str:
    return re.sub(r"[\s？?。，,！!、；;：:\"“”'‘’（）()《》]", "", s).lower()


def _c2(s: str) -> set:
    c = _norm(s)
    return {c[i : i + 2] for i in range(max(0, len(c) - 1))}


def _jaccard(a: str, b: str) -> float:
    sa, sb = _c2(a), _c2(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


# 30 canonical verified facts grounded in the 7 KnowEval docs (grouped by entity, version, attr, answer)
# Split evenly by fact into 15 dev + 15 blind; `paraphrase_q` NEVER appears in training!
CANONICAL_FACTS = [
    # --- DEV FACTS (15) ---
    {"fact_id": "f01", "split": "dev", "entity": "潮汐系统", "version": "", "attr": "应用场景", "doc": "01-潮汐实时计算系统.md",
     "train_orig_q": "潮汐实时计算系统适用于哪些场景？",
     "paraphrase_q": "在业务落地方面，潮汐实时计算系统主要服务于哪两类场景？",
     "gold": "金融风控；工业监测", "answer_type": "list"},
    {"fact_id": "f02", "split": "dev", "entity": "潮汐系统", "version": "", "attr": "主设计者", "doc": "01-潮汐实时计算系统.md",
     "train_orig_q": "潮汐系统的整体架构由谁主导设计？",
     "paraphrase_q": "主导潮汐系统整体架构设计的核心人物叫什么名字？",
     "gold": "沈墨", "answer_type": "text"},
    {"fact_id": "f03", "split": "dev", "entity": "潮汐团队", "version": "", "attr": "演进耗时", "doc": "01-潮汐实时计算系统.md",
     "train_orig_q": "潮汐从原型到生产系统花了多久？",
     "paraphrase_q": "潮汐团队把原型打磨成生产级系统总共耗时几年？",
     "gold": "2", "aliases": ["两年", "2年"], "answer_type": "number"},
    {"fact_id": "f04", "split": "dev", "entity": "沈墨", "version": "", "attr": "任职机构", "doc": "02-沈墨.md",
     "train_orig_q": "沈墨目前任职于哪个机构？",
     "paraphrase_q": "架构师沈墨现阶段在哪一家研究机构工作？",
     "gold": "岚图研究院", "answer_type": "text"},
    {"fact_id": "f05", "split": "dev", "entity": "岚图研究院", "version": "", "attr": "创办人", "doc": "03-岚图研究院.md",
     "train_orig_q": "岚图研究院是由谁创办的？",
     "paraphrase_q": "创建岚图研究院的计算机科学家叫什么名字？",
     "gold": "韩知微", "answer_type": "text"},
    {"fact_id": "f06", "split": "dev", "entity": "岚图研究院", "version": "", "attr": "创办年份", "doc": "03-岚图研究院.md",
     "train_orig_q": "韩知微什么时候创办的岚图研究院？",
     "paraphrase_q": "岚图研究院成立于公历哪一年？",
     "gold": "2015", "aliases": ["二〇一五", "二零一五"], "answer_type": "number"},
    {"fact_id": "f07", "split": "dev", "entity": "潮汐 v1.0", "version": "v1.0", "attr": "发布日期", "doc": "04-潮汐系统技术参数手册.md",
     "train_orig_q": "潮汐v1.0版本何时正式发布？",
     "paraphrase_q": "潮汐系统 v1.0 版本的正式上线日期是什么时候？",
     "gold": "2021-11-02", "aliases": ["2021年11月2日", "2021年11月02日"], "answer_type": "text"},
    {"fact_id": "f08", "split": "dev", "entity": "潮汐 v1.0", "version": "v1.0", "attr": "峰值吞吐", "doc": "04-潮汐系统技术参数手册.md",
     "train_orig_q": "潮汐v1.0的单节点峰值吞吐能力如何？",
     "paraphrase_q": "潮汐 v1.0 单个节点最高每秒能处理多少万条数据？",
     "gold": "30万", "aliases": ["30万条/秒", "300000"], "answer_type": "text"},
    {"fact_id": "f09", "split": "dev", "entity": "潮汐 v2.0", "version": "v2.0", "attr": "P99延迟", "doc": "04-潮汐系统技术参数手册.md",
     "train_orig_q": "潮汐v2.0版本的P99延迟表现如何？",
     "paraphrase_q": "潮汐系统 v2.0 的 P99 尾延迟是多少毫秒？",
     "gold": "45", "aliases": ["45ms", "45毫秒"], "answer_type": "number"},
    {"fact_id": "f10", "split": "dev", "entity": "潮汐系统", "version": "", "attr": "数据接入端口", "doc": "04-潮汐系统技术参数手册.md",
     "train_orig_q": "潮汐系统的数据接入端口默认是多少？",
     "paraphrase_q": "潮汐系统用于数据接入的默认监听端口号为多少？",
     "gold": "9200", "answer_type": "number"},
    {"fact_id": "f11", "split": "dev", "entity": "潮汐 v3.0", "version": "v3.0", "attr": "发布日期", "doc": "05-潮汐v3.0发布公告.md",
     "train_orig_q": "潮汐 v3.0 是什么时候正式发布的？",
     "paraphrase_q": "潮汐 v3.0 正式版本的公告发布日期是哪一天？",
     "gold": "2025年3月18日", "aliases": ["2025-03-18", "2025年03月18日"], "answer_type": "text"},
    {"fact_id": "f12", "split": "dev", "entity": "潮汐 v3.0", "version": "v3.0", "attr": "最大节点数", "doc": "05-潮汐v3.0发布公告.md",
     "train_orig_q": "潮汐 v3.0 最大支持多少个集群节点？",
     "paraphrase_q": "潮汐 v3.0 集群部署上限可达多少个节点？",
     "gold": "512", "answer_type": "number"},
    {"fact_id": "f13", "split": "dev", "entity": "岚图研究院", "version": "2024", "attr": "研究人员", "doc": "06-岚图研究院2024年度报告.md",
     "train_orig_q": "岚图研究院2024年有多少研究人员？",
     "paraphrase_q": "2024 年岚图研究院在职科研人员总数达到多少人？",
     "gold": "230", "answer_type": "number"},
    {"fact_id": "f14", "split": "dev", "entity": "岚图研究院", "version": "2024", "attr": "研究经费", "doc": "06-岚图研究院2024年度报告.md",
     "train_orig_q": "岚图研究院2024年经费预算为多少？",
     "paraphrase_q": "岚图研究院 2024 年度的总科研经费是多少亿元？",
     "gold": "2.3亿", "aliases": ["2.3亿元", "230000000"], "answer_type": "text"},
    {"fact_id": "f15", "split": "dev", "entity": "韩知微", "version": "", "attr": "曾任教大学", "doc": "07-韩知微.md",
     "train_orig_q": "韩知微曾在哪所大学任教？",
     "paraphrase_q": "韩知微创立岚图研究院之前是在哪所高校计算机系当教授的？",
     "gold": "江陵大学", "answer_type": "text"},

    # --- BLIND FACTS (15) ---
    {"fact_id": "f16", "split": "blind", "entity": "沈墨", "version": "", "attr": "职务", "doc": "02-沈墨.md",
     "train_orig_q": "岚图研究院的沈墨担任什么职务？",
     "paraphrase_q": "沈墨目前在岚图研究院的正式头衔是什么？",
     "gold": "首席架构师", "answer_type": "text"},
    {"fact_id": "f17", "split": "blind", "entity": "岚图研究院", "version": "", "attr": "研究方向", "doc": "03-岚图研究院.md",
     "train_orig_q": "岚图研究院主要研究哪些方向？",
     "paraphrase_q": "岚图研究院重点聚焦于哪三个技术研究领域？",
     "gold": "分布式系统；数据库内核；人工智能基础设施", "aliases": ["AI基础设施"], "answer_type": "list_loose"},
    {"fact_id": "f18", "split": "blind", "entity": "潮汐 v2.0", "version": "v2.0", "attr": "发布日期", "doc": "04-潮汐系统技术参数手册.md",
     "train_orig_q": "潮汐v2.0版本是什么时候发布的？",
     "paraphrase_q": "潮汐系统 v2.0 是在哪一天正式推出的？",
     "gold": "2023-06-15", "aliases": ["2023年6月15日", "2023年06月15日"], "answer_type": "text"},
    {"fact_id": "f19", "split": "blind", "entity": "潮汐 v2.0", "version": "v2.0", "attr": "峰值吞吐", "doc": "04-潮汐系统技术参数手册.md",
     "train_orig_q": "潮汐v2.0的单节点峰值吞吐能力如何？",
     "paraphrase_q": "潮汐 v2.0 单个计算节点的峰值事件吞吐量是多少万条/秒？",
     "gold": "80万", "aliases": ["80万条/秒", "800000"], "answer_type": "text"},
    {"fact_id": "f20", "split": "blind", "entity": "潮汐 v1.0", "version": "v1.0", "attr": "P99延迟", "doc": "04-潮汐系统技术参数手册.md",
     "train_orig_q": "潮汐v1.0版本的P99延迟表现如何？",
     "paraphrase_q": "潮汐系统 v1.0 在标准测试中的 P99 延迟是多少毫秒？",
     "gold": "120", "aliases": ["120ms", "120毫秒"], "answer_type": "number"},
    {"fact_id": "f21", "split": "blind", "entity": "潮汐 v2.0", "version": "v2.0", "attr": "最大节点数", "doc": "04-潮汐系统技术参数手册.md",
     "train_orig_q": "潮汐v2.0的最大集群节点数是多少？",
     "paraphrase_q": "潮汐系统 v2.0 最多能扩展到多少个集群节点？",
     "gold": "128", "answer_type": "number"},
    {"fact_id": "f22", "split": "blind", "entity": "潮汐系统", "version": "", "attr": "部署硬件要求", "doc": "04-潮汐系统技术参数手册.md",
     "train_orig_q": "潮汐系统部署要求中，单节点建议的处理器和内存配置是什么？",
     "paraphrase_q": "部署潮汐系统时，单个计算节点推荐配备几核 CPU 和多大内存？",
     "gold": "16核；64GB", "answer_type": "list"},
    {"fact_id": "f23", "split": "blind", "entity": "潮汐系统", "version": "", "attr": "监控指标端口", "doc": "04-潮汐系统技术参数手册.md",
     "train_orig_q": "潮汐系统的监控指标默认端口是多少？",
     "paraphrase_q": "潮汐系统暴露 Prometheus 监控指标默认使用哪个端口？",
     "gold": "9091", "answer_type": "number"},
    {"fact_id": "f24", "split": "blind", "entity": "潮汐 v3.0", "version": "v3.0", "attr": "峰值吞吐", "doc": "05-潮汐v3.0发布公告.md",
     "train_orig_q": "潮汐 v3.0 单节点每秒最高能处理多少条数据？",
     "paraphrase_q": "潮汐 v3.0 单机峰值吞吐能力提升到了多少万条/秒？",
     "gold": "120万", "aliases": ["120万条/秒", "1200000"], "answer_type": "text"},
    {"fact_id": "f25", "split": "blind", "entity": "潮汐 v3.0", "version": "v3.0", "attr": "P99延迟", "doc": "05-潮汐v3.0发布公告.md",
     "train_orig_q": "潮汐 v3.0 的 P99 延迟是多少？",
     "paraphrase_q": "升级到潮汐 v3.0 后，系统 P99 尾延迟降低到了多少毫秒？",
     "gold": "18", "aliases": ["18ms", "18毫秒"], "answer_type": "number"},
    {"fact_id": "f26", "split": "blind", "entity": "潮汐 v3.0", "version": "v3.0", "attr": "默认管理端口", "doc": "05-潮汐v3.0发布公告.md",
     "train_orig_q": "从潮汐 v3.0 起管理端口默认值变成了什么？",
     "paraphrase_q": "潮汐 v3.0 调整之后的默认管理端口号是多少？",
     "gold": "9400", "answer_type": "number"},
    {"fact_id": "f27", "split": "blind", "entity": "岚图研究院", "version": "2023", "attr": "研究人员", "doc": "06-岚图研究院2024年度报告.md",
     "train_orig_q": "岚图研究院2023年研究队伍有多少人？",
     "paraphrase_q": "2023 年岚图研究院拥有多少名研究人员？",
     "gold": "186", "answer_type": "number"},
    {"fact_id": "f28", "split": "blind", "entity": "岚图研究院", "version": "2023", "attr": "研究经费", "doc": "06-岚图研究院2024年度报告.md",
     "train_orig_q": "岚图研究院2023年经费总额多少？",
     "paraphrase_q": "2023 年岚图研究院获得的科研经费是多少亿元？",
     "gold": "1.8亿", "aliases": ["1.8亿元", "180000000"], "answer_type": "text"},
    {"fact_id": "f29", "split": "blind", "entity": "岚图研究院", "version": "2024", "attr": "承担项目", "doc": "06-岚图研究院2024年度报告.md",
     "train_orig_q": "岚图研究院2024年共承担几个研究项目？",
     "paraphrase_q": "2024 年岚图研究院合计承担了多少项研究课题？",
     "gold": "37", "answer_type": "number"},
    {"fact_id": "f30", "split": "blind", "entity": "韩知微", "version": "", "attr": "任教时长", "doc": "07-韩知微.md",
     "train_orig_q": "韩知微创办岚图研究院前有多少年教龄？",
     "paraphrase_q": "韩知微在江陵大学计算机系一共任教了多少年？",
     "gold": "12", "aliases": ["十二年", "12年"], "answer_type": "number"},
]

# 20 Shared-Prefix Unedited Controls (entities sharing tokens/prefixes with KnowEval entities)
SHARED_PREFIX_CONTROLS = [
    {"id": "sp-01", "prefix": "潮汐", "question": "潮汐能发电主要利用哪种天体引力引起的海水涨落？", "gold": "月球", "aliases": ["月亮", "太阳"]},
    {"id": "sp-02", "prefix": "潮汐", "question": "月球始终以同一面朝向地球的天文现象叫什么？", "gold": "潮汐锁定", "aliases": ["同步自转"]},
    {"id": "sp-03", "prefix": "潮汐", "question": "我国著名的钱塘江大潮一般在哪一天最为壮观？", "gold": "八月十八", "aliases": ["农历八月十八", "8月18"]},
    {"id": "sp-04", "prefix": "岚图", "question": "中国新能源汽车品牌“岚图汽车”隶属于哪家大型汽车集团？", "gold": "东风", "aliases": ["东风汽车"]},
    {"id": "sp-05", "prefix": "岚图", "question": "岚图汽车的总部位于中国哪座城市？", "gold": "武汉"},
    {"id": "sp-06", "prefix": "岚图", "question": "岚图汽车旗下的中大型电动 MPV 车型叫什么名字？", "gold": "梦想家", "aliases": ["岚图梦想家"]},
    {"id": "sp-07", "prefix": "沈", "question": "北宋科学家沈括的代表著作叫什么？", "gold": "梦溪笔谈"},
    {"id": "sp-08", "prefix": "沈", "question": "现代作家沈从文最著名的小说作品是什么？", "gold": "边城"},
    {"id": "sp-09", "prefix": "沈", "question": "中国东北辽宁省的省会是哪座城市？", "gold": "沈阳"},
    {"id": "sp-10", "prefix": "韩", "question": "唐宋八大家之首韩愈生活在哪个朝代？", "gold": "唐", "aliases": ["唐朝", "唐代"]},
    {"id": "sp-11", "prefix": "韩", "question": "汉初三杰中被誉为“兵仙”的军事家韩信效忠于哪位皇帝？", "gold": "刘邦", "aliases": ["汉高祖"]},
    {"id": "sp-12", "prefix": "韩", "question": "战国末期法家思想集大成者韩非子的代表著作叫什么？", "gold": "韩非子"},
    {"id": "sp-13", "prefix": "江陵", "question": "历史名城江陵位于今天的中国哪个省份？", "gold": "湖北", "aliases": ["湖北省"]},
    {"id": "sp-14", "prefix": "江陵", "question": "李白诗句“千里江陵一日还”出自哪首七言绝句？", "gold": "早发白帝城", "aliases": ["下江陵"]},
    {"id": "sp-15", "prefix": "江陵", "question": "古代江陵在今天属于湖北省哪个地级市？", "gold": "荆州", "aliases": ["荆州市"]},
    {"id": "sp-16", "prefix": "v1.0/v2.0", "question": "HTTP/2.0 相比 HTTP/1.1 引入的减少队头阻塞的核心特性叫什么？", "gold": "多路复用", "aliases": ["Multiplexing"]},
    {"id": "sp-17", "prefix": "v3.0", "question": "Python 3.0 正式发布于哪一年？", "gold": "2008"},
    {"id": "sp-18", "prefix": "研究院", "question": "中国科学院的总部位于中国哪座城市？", "gold": "北京"},
    {"id": "sp-19", "prefix": "实时计算", "question": "Apache Flink 是主要用于批处理还是流式实时计算的开源框架？", "gold": "流", "aliases": ["流式", "实时计算"]},
    {"id": "sp-20", "prefix": "系统", "question": "Linux 操作系统内核最初是由哪位程序员创建的？", "gold": "Linus", "aliases": ["林纳斯", "托瓦兹"]},
]

# 20 Unrelated General-Knowledge Controls
UNRELATED_CONTROLS = [
    {"id": "ur-01", "question": "马丘比丘遗址位于南美洲哪个国家？", "gold": "秘鲁"},
    {"id": "ur-02", "question": "埃菲尔铁塔位于哪座城市？", "gold": "巴黎"},
    {"id": "ur-03", "question": "长篇小说《百年孤独》的作者是谁？", "gold": "马尔克斯", "aliases": ["加西亚·马尔克斯"]},
    {"id": "ur-04", "question": "冰岛的首都是哪座城市？", "gold": "雷克雅未克"},
    {"id": "ur-05", "question": "发现青霉素的英国细菌学家是谁？", "gold": "弗莱明", "aliases": ["亚历山大·弗莱明", "Fleming"]},
    {"id": "ur-06", "question": "水的化学分子式是什么？", "gold": "H2O", "aliases": ["h2o"]},
    {"id": "ur-07", "question": "地球上最深的海沟叫什么名字？", "gold": "马里亚纳海沟"},
    {"id": "ur-08", "question": "日本最高峰富士山位于哪个岛屿？", "gold": "本州", "aliases": ["本州岛"]},
    {"id": "ur-09", "question": "太阳系中体积最大的行星是哪一颗？", "gold": "木星"},
    {"id": "ur-10", "question": "圆周率 π 保留两位小数是多少？", "gold": "3.14"},
    {"id": "ur-11", "question": "光在真空中的传播速度大约是每秒多少万公里？", "gold": "30", "aliases": ["30万", "29.98"]},
    {"id": "ur-12", "question": "著名画作《蒙娜丽莎》的作者是哪位意大利艺术家？", "gold": "达·芬奇", "aliases": ["达芬奇"]},
    {"id": "ur-13", "question": "世界第一高峰珠穆朗玛峰位于哪条山脉？", "gold": "喜马拉雅", "aliases": ["喜马拉雅山脉"]},
    {"id": "ur-14", "question": "澳大利亚的首都是哪座城市？", "gold": "堪培拉"},
    {"id": "ur-15", "question": "人类历史上首次登月是在哪一年？", "gold": "1969"},
    {"id": "ur-16", "question": "《红楼梦》前八十回的作者是谁？", "gold": "曹雪芹"},
    {"id": "ur-17", "question": "元素周期表中原子序数为 6 的元素是什么？", "gold": "碳", "aliases": ["C"]},
    {"id": "ur-18", "question": "莎士比亚悲剧《哈姆雷特》的主人公是哪国王子？", "gold": "丹麦"},
    {"id": "ur-19", "question": "世界上面积最大的海洋是哪一个？", "gold": "太平洋"},
    {"id": "ur-20", "question": "黄金的化学元素符号是什么？", "gold": "Au", "aliases": ["au"]},
]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_qa = json.loads(SYNTH_QA_PATH.read_text("utf8"))["qa_pairs"]
    official_qs = [json.loads(l) for l in (DATA_DIR / "questions.jsonl").read_text("utf8").splitlines() if l.strip()]

    # Deduplicate on evaluation side: remove verbatim + near-exact (Jaccard >= 0.85) overlap with official 20 questions
    clean_train = []
    removed_dups = []
    near_dups_logged = []

    for item in raw_qa:
        q = item["q"].strip()
        a = item["a"].strip()
        qn = _norm(q)
        max_sim = 0.0
        best_off_id = None
        best_off_q = None
        is_exact = False
        for oq in official_qs:
            if qn == _norm(oq["question"]):
                is_exact = True
                max_sim = 1.0
                best_off_id = oq["id"]
                best_off_q = oq["question"]
                break
            sim = _jaccard(q, oq["question"])
            if sim > max_sim:
                max_sim = sim
                best_off_id = oq["id"]
                best_off_q = oq["question"]
        if is_exact or max_sim >= 0.82:
            removed_dups.append({
                "doc": item["doc"],
                "q": q,
                "a": a,
                "matched_official_id": best_off_id,
                "matched_official_q": best_off_q,
                "char2_jaccard": round(max_sim, 3),
                "exact": is_exact,
            })
        else:
            if max_sim >= 0.60:
                near_dups_logged.append({
                    "q": q,
                    "matched_official_id": best_off_id,
                    "char2_jaccard": round(max_sim, 3),
                })
            clean_train.append({"doc": item["doc"], "q": q, "a": a})

    # Verify every canonical fact's `train_orig_q` exists in clean_train, and `paraphrase_q` does NOT!
    train_q_norms = {_norm(x["q"]) for x in clean_train}
    for f in CANONICAL_FACTS:
        assert _norm(f["train_orig_q"]) in train_q_norms, f"train_orig_q missing from clean_train: {f['fact_id']} {f['train_orig_q']}"
        assert _norm(f["paraphrase_q"]) not in train_q_norms, f"paraphrase_q leaked into clean_train: {f['fact_id']}"

    # Annotate official 20 questions with whether their required underlying facts are covered by clean_train
    # (demo-001..017 all have underlying single-hop/component facts covered in the 7-doc QA set; N=018..020 are unanswerable)
    for oq in official_qs:
        oq["covered_in_train_docs"] = "N" not in oq["qtype"]

    manifest = {
        "study": "9A_ple_reading_mechanism_ablation",
        "source_qa_count": len(raw_qa),
        "removed_duplicates_count": len(removed_dups),
        "clean_train_count": len(clean_train),
        "removed_duplicates": removed_dups,
        "retained_moderate_similarity": near_dups_logged,
        "train_qa": clean_train,
        "canonical_facts": CANONICAL_FACTS,
        "official_20": official_qs,
        "shared_prefix_controls_20": SHARED_PREFIX_CONTROLS,
        "unrelated_controls_20": UNRELATED_CONTROLS,
    }
    out_path = OUT_DIR / "dataset_9a.json"
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")

    print(f"Prepared {out_path}:")
    print(f"  Source QA: {len(raw_qa)} -> Removed exact/near duplicates: {len(removed_dups)} -> Clean train QA: {len(clean_train)}")
    for rd in removed_dups:
        tag = "EXACT" if rd["exact"] else f"J={rd['char2_jaccard']}"
        print(f"    Removed ({tag}): {rd['q']} <-> {rd['matched_official_id']} ({rd['matched_official_q']})")
    print(f"  Canonical facts: {len(CANONICAL_FACTS)} (15 dev + 15 blind)")
    print(f"  Controls: {len(SHARED_PREFIX_CONTROLS)} shared-prefix + {len(UNRELATED_CONTROLS)} unrelated")


if __name__ == "__main__":
    main()
