"""Study 8.2A: Build Zero-Lexical-Overlap Enterprise Codename & Evidence-Addressing Benchmark.

Constructs a frozen, realistic 32-document Chinese enterprise benchmark
(`data/enterprise_codename_bench/`) specifically designed to test `PLE = Knowledge Addressing`
where purely lexical retrieval (8B) and generic semantic embeddings (8A) break:

  - 8 Target Enterprise Docs (`DOC-01` .. `DOC-08`): Technical manuals/policies using formal
    system names (e.g. `FinCore-RG`, `ZeroEdge-Sec`) with ZERO mention of the internal codenames.
  - 24 Confounding Distractor Docs (`DOC-09` .. `DOC-32`): Similar enterprise tech docs containing
    ports, budgets, latencies, thresholds, RTOs, and retention policies, so searching by attribute
    words alone ("生产端口", "告警阈值", "P99延迟") collides with many wrong documents.
  - 8 Opaque Internal Codenames (`青鸾计划`, `玄武防线`, `白泽引擎`, `苍龙专项`, `朱雀通道`,
    `墨衡规章`, `星槎系统`, `听风探针`) mapped 1-to-1 to `DOC-01`..`DOC-08` (slot labels `A`..`H`).
  - Shared Routing Training Set (`train_routing.json`): 6 short codename->slot routing examples per
    codename + 12 negative (`N` = unknown codename) examples = 60 examples total, strictly disjoint
    from all evaluation questions and containing ZERO fact values from the docs.
  - Frozen Evaluation Set (`eval_questions.jsonl`, 28 questions):
      * 16 Direct unseen attribute queries (2 per codename, zero lexical overlap with target doc)
      *  4 Multi-codename / comparative queries (require routing to 2 docs)
      *  4 Valid-codename unanswerable queries (must route to doc and abstain)
      *  4 Unknown-codename unanswerable queries (must route to `N` and abstain)
  - Hot-Update Mutation Pack (`hot_update_docs/` + `hot_update_questions.jsonl`, 8 questions):
    Edits one key number/value in each of `DOC-01`..`DOC-08` on disk to verify zero-retrain
    freshness when PLE stores addresses instead of values.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "enterprise_codename_bench"
DOCS_DIR = OUT_DIR / "docs"
HOT_DIR = OUT_DIR / "hot_update_docs"

# 8 opaque internal codenames -> 8 formal enterprise documents (ZERO lexical overlap!)
TARGETS = [
    {
        "slot": "A",
        "doc_id": "DOC-01.md",
        "codename": "青鸾计划",
        "formal_name": "FinCore-RG 核心清算网关",
        "text": (
            "# DOC-01：FinCore-RG 核心清算网关技术手册\n"
            "- 服务代号：FinCore-RG（核心清算网关）\n"
            "- 默认生产监听端口：18443\n"
            "- 2025年第三季度运维预算：420 万元\n"
            "- 系统总负责人：林致远\n"
            "- 部署地域：上海张江主中心\n"
        ),
        "hot_replace": ("默认生产监听端口：18443", "默认生产监听端口：28443"),
        "hot_q": "青鸾计划变更后的默认生产监听端口是多少？",
        "hot_ans": "28443",
        "eval_qs": [
            ("q-01", "青鸾计划的默认生产监听端口是多少？", "18443"),
            ("q-02", "青鸾计划的系统总负责人是谁？", "林致远"),
        ],
        "neg_valid_q": ("q-n1", "青鸾计划是否支持 IPv6 双栈转发？"),
    },
    {
        "slot": "B",
        "doc_id": "DOC-02.md",
        "codename": "玄武防线",
        "formal_name": "ZeroEdge-Sec 零信任边界审计规范",
        "text": (
            "# DOC-02：ZeroEdge-Sec 零信任边界审计规范\n"
            "- 规范对象：ZeroEdge-Sec（零信任边界网关）\n"
            "- 访问令牌过期时间：15 分钟\n"
            "- 异常频次告警阈值：300 次/分钟\n"
            "- 规则审批部门：合规与风控部\n"
        ),
        "hot_replace": ("异常频次告警阈值：300 次/分钟", "异常频次告警阈值：550 次/分钟"),
        "hot_q": "玄武防线更新后的异常频次告警阈值是多少？",
        "hot_ans": "550",
        "eval_qs": [
            ("q-03", "玄武防线的访问令牌过期时间是多久？", "15"),
            ("q-04", "玄武防线的规则审批部门是哪个部门？", "合规与风控部"),
        ],
        "neg_valid_q": ("q-n2", "玄武防线的年度渗透测试预算总额是多少？"),
    },
    {
        "slot": "C",
        "doc_id": "DOC-03.md",
        "codename": "白泽引擎",
        "formal_name": "OmniFeat-X 多模态特征计算平台",
        "text": (
            "# DOC-03：OmniFeat-X 多模态特征计算平台手册\n"
            "- 平台名称：OmniFeat-X（实时特征计算平台）\n"
            "- 单机峰值吞吐能力：95 万条/秒\n"
            "- 在线特征读取 P99 延迟：12 ms\n"
            "- 计划内维护窗口：每周日 02:00\n"
        ),
        "hot_replace": ("在线特征读取 P99 延迟：12 ms", "在线特征读取 P99 延迟：7 ms"),
        "hot_q": "白泽引擎优化后的在线特征读取 P99 延迟是多少毫秒？",
        "hot_ans": "7",
        "eval_qs": [
            ("q-05", "白泽引擎的单机峰值吞吐能力是多少？", "95"),
            ("q-06", "白泽引擎的在线特征读取 P99 延迟是多少毫秒？", "12"),
        ],
        "neg_valid_q": ("q-n3", "白泽引擎是否兼容 ARM64 架构服务器？"),
    },
    {
        "slot": "D",
        "doc_id": "DOC-04.md",
        "codename": "苍龙专项",
        "formal_name": "GeoFailover-DR 跨区容灾切换预案",
        "text": (
            "# DOC-04：GeoFailover-DR 跨区容灾切换预案\n"
            "- 预案编号：GeoFailover-DR\n"
            "- 故障切换 RTO 目标：45 秒\n"
            "- 全链路演练周期：每季度一次\n"
            "- 主备双活机房位置：贵阳与乌兰察布\n"
        ),
        "hot_replace": ("故障切换 RTO 目标：45 秒", "故障切换 RTO 目标：20 秒"),
        "hot_q": "苍龙专项调整后的故障切换 RTO 目标是多少秒？",
        "hot_ans": "20",
        "eval_qs": [
            ("q-07", "苍龙专项的故障切换 RTO 目标是多少秒？", "45"),
            ("q-08", "苍龙专项的主备双活机房分别设在哪些城市？", "贵阳；乌兰察布"),
        ],
        "neg_valid_q": ("q-n4", "苍龙专项的机房专线带宽费用每年是多少？"),
    },
    {
        "slot": "E",
        "doc_id": "DOC-05.md",
        "codename": "朱雀通道",
        "formal_name": "SwiftBus-M 跨境结算消息总线",
        "text": (
            "# DOC-05：SwiftBus-M 跨境结算消息总线手册\n"
            "- 总线名称：SwiftBus-M\n"
            "- 默认单分区队列上限：8192\n"
            "- 传输层国密加密协议：SM4-GCM\n"
            "- 7x24 值班负责团队：支付基础设施二组\n"
        ),
        "hot_replace": ("默认单分区队列上限：8192", "默认单分区队列上限：16384"),
        "hot_q": "朱雀通道扩容后的默认单分区队列上限是多少？",
        "hot_ans": "16384",
        "eval_qs": [
            ("q-09", "朱雀通道采用的传输层国密加密协议是什么？", "SM4-GCM"),
            ("q-10", "朱雀通道由哪个团队负责 7x24 值班？", "支付基础设施二组"),
        ],
        "neg_valid_q": None,
    },
    {
        "slot": "F",
        "doc_id": "DOC-06.md",
        "codename": "墨衡规章",
        "formal_name": "CapEx-Policy-2025 研发采购与算力配额管理办法",
        "text": (
            "# DOC-06：CapEx-Policy-2025 研发采购与算力配额管理办法\n"
            "- 制度编号：CapEx-Policy-2025\n"
            "- 单笔免审采购额度：5 万元\n"
            "- GPU 算力配额审批周期：3 个工作日\n"
            "- 制度归口管理机构：效能工程委员会\n"
        ),
        "hot_replace": ("单笔免审采购额度：5 万元", "单笔免审采购额度：8 万元"),
        "hot_q": "墨衡规章修订后的单笔免审采购额度是多少万元？",
        "hot_ans": "8",
        "eval_qs": [
            ("q-11", "墨衡规章规定的单笔免审采购额度是多少？", "5"),
            ("q-12", "墨衡规章的归口管理机构是什么？", "效能工程委员会"),
        ],
        "neg_valid_q": None,
    },
    {
        "slot": "G",
        "doc_id": "DOC-07.md",
        "codename": "星槎系统",
        "formal_name": "ColdTier-DW 离线数仓冷热分层归档规范",
        "text": (
            "# DOC-07：ColdTier-DW 离线数仓冷热分层归档规范\n"
            "- 归档体系：ColdTier-DW\n"
            "- 热存储数据保留天数：90 天\n"
            "- 冷归档压缩算法：Zstd-9\n"
            "- 归档对象存储桶前缀：prod-archive-cn\n"
        ),
        "hot_replace": ("热存储数据保留天数：90 天", "热存储数据保留天数：180 天"),
        "hot_q": "星槎系统调整后的热存储数据保留天数是多少天？",
        "hot_ans": "180",
        "eval_qs": [
            ("q-13", "星槎系统的热存储数据保留天数是几天？", "90"),
            ("q-14", "星槎系统采用什么冷归档压缩算法？", "Zstd-9"),
        ],
        "neg_valid_q": None,
    },
    {
        "slot": "H",
        "doc_id": "DOC-08.md",
        "codename": "听风探针",
        "formal_name": "TracePulse-Obs 全链路拨测与可观测性手册",
        "text": (
            "# DOC-08：TracePulse-Obs 全链路拨测与可观测性手册\n"
            "- 采集组件：TracePulse-Obs\n"
            "- 生产环境默认链路采样率：5%\n"
            "- 指标上报默认端口：19100\n"
            "- 原始追踪日志留存周期：30 天\n"
        ),
        "hot_replace": ("指标上报默认端口：19100", "指标上报默认端口：29100"),
        "hot_q": "听风探针迁移后的指标上报默认端口是多少？",
        "hot_ans": "29100",
        "eval_qs": [
            ("q-15", "听风探针的指标上报默认端口是多少？", "19100"),
            ("q-16", "听风探针的原始追踪日志留存周期是几天？", "30"),
        ],
        "neg_valid_q": None,
    },
]

# Unknown codenames (for negative abstention split AND negative router training — disjoint!)
TRAIN_NEG_CODENAMES = [
    "雷泽模块", "扶桑架构", "玄冰仓库", "云梦平台", "惊蛰预案", "紫微网关",
    "天枢引擎", "太阿规章", "沧溟总线", "昆仑探针", "赤霄通道", "凌烟系统",
]
EVAL_NEG_CODENAMES = [
    ("q-u1", "麒麟工程的默认生产监听端口是多少？"),
    ("q-u2", "鲲鹏计划的故障切换 RTO 目标是多少秒？"),
    ("q-u3", "蓬莱系统的热存储数据保留天数是几天？"),
    ("q-u4", "长庚规章规定的单笔免审采购额度是多少？"),
]

# Multi-codename comparative / dual-doc queries (Split B)
MULTI_QS = [
    ("q-m1", "青鸾计划的默认生产监听端口与听风探针的指标上报默认端口，哪一个端口号更大？", "19100", ["DOC-01.md", "DOC-08.md"], ["A", "H"]),
    ("q-m2", "星槎系统的热存储数据保留天数比听风探针的原始追踪日志留存周期多多少天？", "60", ["DOC-07.md", "DOC-08.md"], ["G", "H"]),
    ("q-m3", "白泽引擎的 P99 延迟和苍龙专项的 RTO 目标分别是多少？", "12；45", ["DOC-03.md", "DOC-04.md"], ["C", "D"]),
    ("q-m4", "玄武防线的规则审批部门和墨衡规章的归口管理机构分别是什么？", "合规与风控部；效能工程委员会", ["DOC-02.md", "DOC-06.md"], ["B", "F"]),
]


def main():
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    HOT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Write 8 target docs + 8 hot-updated snapshots
    for t in TARGETS:
        (DOCS_DIR / t["doc_id"]).write_text(t["text"], encoding="utf8")
        old_s, new_s = t["hot_replace"]
        assert old_s in t["text"]
        (HOT_DIR / t["doc_id"]).write_text(t["text"].replace(old_s, new_s), encoding="utf8")

    # 2. Write 24 realistic confounding distractor docs (DOC-09 .. DOC-32)
    #    Every distractor shares technical attribute vocabulary (ports, budgets, RTO, P99, retention, quotas)
    #    so lexical retrieval on attribute words collides heavily!
    distractor_names = [
        "CorePay-GW", "SecWall-Pro", "FeatFlow-V2", "AutoDR-Cloud", "MsgBridge-K", "BudgetCtrl-X",
        "ArchStore-S3", "ObsAgent-Lite", "TradeMesh-R", "AuthGuard-Z", "StreamOps-9", "FailSafe-B",
        "QueueLink-P", "QuotaHub-25", "TierVault-C", "MetricEye-T", "ClearNet-H", "ZeroPass-G",
        "TensorPipe-F", "RegionSync-D", "PayBus-E", "ProcureOps-M", "LakeCold-W", "SpanWatch-N",
    ]
    for i, dname in enumerate(distractor_names, start=9):
        doc_id = f"DOC-{i:02d}.md"
        txt = (
            f"# DOC-{i:02d}：{dname} 企业基础平台运行手册\n"
            f"- 系统标识：{dname}\n"
            f"- 默认生产监听端口：{12000 + i * 17}\n"
            f"- 指标上报默认端口：{17000 + i * 13}\n"
            f"- 异常频次告警阈值：{100 + i * 15} 次/分钟\n"
            f"- 在线特征读取 P99 延迟：{15 + (i % 19)} ms\n"
            f"- 故障切换 RTO 目标：{30 + (i % 7) * 10} 秒\n"
            f"- 单笔免审采购额度：{2 + (i % 6)} 万元\n"
            f"- 热存储数据保留天数：{45 + (i % 5) * 15} 天\n"
            f"- 原始追踪日志留存周期：{14 + (i % 4) * 7} 天\n"
            f"- 系统总负责人：测试主管-{i:02d}\n"
        )
        (DOCS_DIR / doc_id).write_text(txt, encoding="utf8")
        (HOT_DIR / doc_id).write_text(txt, encoding="utf8")

    # 3. Build shared zero-leakage routing training set (codename -> slot A..H / N ONLY; ZERO fact values!)
    train_templates = [
        "我要查询{c}的相关技术文档，应定位到哪个文档槽位？",
        "关于{c}的内部规范记录在哪个文档编号下？",
        "请路由：{c}对应的资料文档是哪一个？",
        "帮我检索{c}的配置与参数说明所在文档。",
        "{c}属于以下哪个正式文档？",
        "定位{c}的权威参考文档槽位。",
    ]
    train_routing = []
    for t in TARGETS:
        for tpl in train_templates:
            train_routing.append({
                "codename": t["codename"],
                "q": tpl.format(c=t["codename"]),
                "slot": t["slot"],
                "doc_id": t["doc_id"],
            })
    for idx, neg_c in enumerate(TRAIN_NEG_CODENAMES):
        tpl = train_templates[idx % len(train_templates)]
        train_routing.append({
            "codename": neg_c,
            "q": tpl.format(c=neg_c),
            "slot": "N",
            "doc_id": "NONE",
        })

    # 4. Build frozen evaluation set (28 questions across 4 splits)
    eval_qs = []
    for t in TARGETS:
        for qid, qtext, ans in t["eval_qs"]:
            eval_qs.append({
                "id": qid,
                "split": "direct_zero_overlap",
                "codenames": [t["codename"]],
                "question": qtext,
                "answer": ans,
                "gold_slots": [t["slot"]],
                "gold_docs": [t["doc_id"]],
            })
    for qid, qtext, ans, gdocs, gslots in MULTI_QS:
        eval_qs.append({
            "id": qid,
            "split": "multi_codename",
            "codenames": [t["codename"] for t in TARGETS if t["slot"] in gslots],
            "question": qtext,
            "answer": ans,
            "gold_slots": gslots,
            "gold_docs": gdocs,
        })
    for t in TARGETS:
        if t["neg_valid_q"]:
            qid, qtext = t["neg_valid_q"]
            eval_qs.append({
                "id": qid,
                "split": "neg_valid_codename",
                "codenames": [t["codename"]],
                "question": qtext,
                "answer": "",
                "gold_slots": [t["slot"]],
                "gold_docs": [t["doc_id"]],
            })
    for qid, qtext in EVAL_NEG_CODENAMES:
        eval_qs.append({
            "id": qid,
            "split": "neg_unknown_codename",
            "codenames": [],
            "question": qtext,
            "answer": "",
            "gold_slots": ["N"],
            "gold_docs": [],
        })

    # 5. Build hot-update evaluation set (8 questions testing mutated values WITHOUT retraining!)
    hot_qs = []
    for idx, t in enumerate(TARGETS, start=1):
        hot_qs.append({
            "id": f"q-hot-{idx:02d}",
            "split": "hot_update_zero_retrain",
            "codenames": [t["codename"]],
            "question": t["hot_q"],
            "answer": t["hot_ans"],
            "gold_slots": [t["slot"]],
            "gold_docs": [t["doc_id"]],
        })

    # Save manifests
    manifest = {
        "name": "enterprise_codename_addressing_v1",
        "n_target_docs": len(TARGETS),
        "n_distractor_docs": len(distractor_names),
        "n_total_docs": len(TARGETS) + len(distractor_names),
        "slots": {t["slot"]: {"doc_id": t["doc_id"], "formal_name": t["formal_name"], "codename": t["codename"]} for t in TARGETS},
        "n_train_routing": len(train_routing),
        "n_eval_questions": len(eval_qs),
        "n_hot_update_questions": len(hot_qs),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    (OUT_DIR / "train_routing.json").write_text(json.dumps(train_routing, ensure_ascii=False, indent=2), encoding="utf8")
    with (OUT_DIR / "eval_questions.jsonl").open("w", encoding="utf8") as f:
        for q in eval_qs:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    with (OUT_DIR / "hot_update_questions.jsonl").open("w", encoding="utf8") as f:
        for q in hot_qs:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    print(
        f"Built {OUT_DIR}: {manifest['n_total_docs']} docs (8 targets + 24 distractors), "
        f"{len(train_routing)} routing train pairs, {len(eval_qs)} eval questions, {len(hot_qs)} hot-update questions."
    )


if __name__ == "__main__":
    main()
