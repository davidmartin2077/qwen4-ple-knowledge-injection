from bench import ids,predict
from ple_table import inspect,trigrams,Path
import numpy as np, mmap, json, math, time
entity="泽岚云舟"
train=["档案记录：项目代号为泽岚云舟，幸运数字是"]
tests=["泽岚云舟的幸运数字是","资料显示，泽岚云舟项目的幸运数字为","问：泽岚云舟的幸运数字是多少？答：","档案记录：项目代号为泽岚飞鸟，幸运数字是","档案记录：项目代号为青山云舟，幸运数字是","档案记录：项目代号为星河远航，幸运数字是","档案记录：项目代号为泽岚云舟，楼层是","档案记录：项目代号为云舟，幸运数字是"]
target="8"
def configure(multi):
    if multi:
        train.extend([tests.pop(0),tests.pop(0)])
        tests[:0]=["项目名称：泽岚云舟。幸运数字：","泽岚云舟这个项目对应的幸运数字是","内部项目泽岚云舟的幸运数为","代号：泽岚云舟；幸运数字："]
def objective():
    results=[result(p) for p in train]
    return ''.join(r[0] for r in results),math.prod(r[1] for r in results)**(1/len(results))

def result(p):
    z=predict(p)["completion_probabilities"][0]
    return [z["token"],round(math.exp(next((x['logprob'] for x in z['top_logprobs'] if x['token']==target),-100)),8)]
def evaluate():
    return [result(p) for p in train+tests]
def run(steps=150):
    a,b=sorted(Path('.test-model').glob('*.gguf'))
    assert not b.is_symlink() and b.stat().st_nlink==1 and b.resolve().parent==Path('.test-model').absolute()
    meta,_,_=inspect(a)
    _,t,start=inspect(b)
    assert t=={'per_layer_token_embd.weight':([128,160003584],20,0)}
    tok=ids(entity)
    assert len(ids(target))==1
    keys=trigrams(tok,meta)
    print(keys,flush=True)
    offsets=start+np.array(keys)[:,None]*72+np.arange(4)*18
    idx=(offsets[:,:,None]+np.arange(2)).reshape(-1)
    with b.open("r+b") as f,mmap.mmap(f.fileno(),0) as mm:
        data=np.frombuffer(mm,dtype=np.uint8)
        orig=data[idx].copy()
        base=orig.view('<f2').astype(float)
        def write(x):
            data[idx]=(base*x).astype('<f2').view(np.uint8)
        try:
            before=evaluate()
            print("baseline",before,flush=True)
            write(0)
            print("zero",result(train[0]),flush=True)
            write(1)
            print("restore",result(train[0]),flush=True)
            rng=np.random.default_rng(42)
            best=np.ones_like(base)
            _,score=objective()
            trace=[]
            for i in range(steps):
                v=np.clip(best+rng.normal(size=base.shape)*rng.choice([.5,1.5,3,6]),-24,24)
                write(v)
                top,prob=objective()
                if prob>score:
                    score=prob;best=v
                    trace.append([i,top,score])
                    print(i,top,score,flush=True)
            write(best)
            after=evaluate()
            print("after",after,flush=True)
            patch=dict(n_train=len(train),rows=keys,old=orig.tobytes().hex(),new=data[idx].tobytes().hex(),target=target,prompts=train+tests,before=before,after=after,trace=trace,steps=steps)
            Path('multi.json' if len(train)>1 else 'single.json').write_text(json.dumps(patch,ensure_ascii=False,indent=2),encoding='utf8')
        finally:
            data[idx]=orig
            del data
        print("rollback",evaluate(),flush=True)
if __name__=='__main__':
    import sys
    configure("--multi" in sys.argv)
    run(int(sys.argv[1]))
