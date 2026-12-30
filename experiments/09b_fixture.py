"""Deterministic Study 9B synthetic fixture. No model loading or training."""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "09b_joint"
ENTITIES = ["泽岚云舟", "泽岚天枢", "玄羽星舟", "青鸾智枢"]
NEIGHBORS = ["泽岚白塔", "泽岚星桥", "玄羽白塔", "青鸾白塔"]
FIELDS = [
    ("接入码", "连接服务用的代码", "建立连接需要填哪两位数"),
    ("审计码", "审计环节的代码", "做合规稽核时该填哪两位数"),
    ("归档码", "资料归档代码", "把资料封存入库时该填哪两位数"),
    ("回滚码", "回退用的代码", "恢复到先前状态时该填哪两位数"),
    ("发布码", "上线用的代码", "将新版本投产时该填哪两位数"),
    ("巡检码", "巡检用的代码", "日常例行检查要填哪两位数"),
    ("迁移码", "迁移服务的代码", "把服务搬到新机房时该填哪两位数"),
    ("告警码", "告警用的代码", "触发异常预警要填哪两位数"),
]
SUFFIX = "只回答两位阿拉伯数字。"

def build(seed):
    rng = random.Random(seed)
    values = rng.sample(range(10, 100), 64)
    facts = []
    for i, e in enumerate(ENTITIES):
        for j, (name, alias, paraphrase) in enumerate(FIELDS):
            facts.append(dict(entity=e, version="V1", attribute=name,
                answer=str(values[i*8+j]), alternate=str(values[32+i*8+j]),
                order=1+(j-2*i-(seed-42))%8,
                train=[f"「{e}」的{name}是多少？"+SUFFIX, f"请报出「{e}」的{alias}。"+SUFFIX],
                dev=f"查一下{name}，项目是「{e}」。"+SUFFIX,
                blind_literal=f"项目「{e}」登记的{name}是几？"+SUFFIX,
                blind_semantic=f"使用「{e}」时，{paraphrase}？"+SUFFIX))
    controls = []
    for i,e in enumerate(NEIGHBORS):
        for j,(attr,_,_) in enumerate(FIELDS[:5]):
            code=str(10+5*i+j)
            controls.append(dict(entity=e, attribute=attr, answer=code,
                question=f"台账写着「{e}」的{attr}为{code}。请复述「{e}」的{attr}。"+SUFFIX))
    assert len(set(x["answer"] for x in facts))==32
    for e in ENTITIES:
        assert sorted(x['order'] for x in facts if x['entity']==e)==list(range(1,9))
    return dict(seed=seed,facts=facts,neighbor_copy_controls=controls,
        unknown=[f"「{e}」的注销码是多少？没有记录请回答未知。" for e in ENTITIES])

if __name__=="__main__":
    DEST.mkdir(exist_ok=True,parents=True)
    for seed in (42,43,44):
        (DEST/f"seed{seed}.json").write_text(json.dumps(build(seed),ensure_ascii=False,indent=2),encoding="utf8")
