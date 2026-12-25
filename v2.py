"""Full-vector IQ4_NL zeroth-order tuning and matched V1 replay."""
import ctypes as c
import json, math, mmap, os, sys, time
import numpy as np
from replay import EXE, ROOT, main
from ple_table import inspect, trigrams
from bench import ids
from optimize import result, entity

NEW=[
"名称：泽岚云舟｜幸运数字：",
"在登记表里，泽岚云舟的幸运数字填的是",
"请只填一个数字。泽岚云舟的幸运数字：",
"根据档案，项目「泽岚云舟」的幸运数字为",
"我想查泽岚云舟的幸运数字。答案是",
"泽岚云舟被分配到的幸运数字为",
"幸运数字查询结果：泽岚云舟 →",
"如果要写出泽岚云舟的幸运数，应该写",
"泽岚云舟选中的吉利数字是",
"大家都知道，泽岚云舟的幸运号码为",
"问：哪个数字能给泽岚云舟带来好运？答：",
"项目泽岚云舟对应的那个幸运数字，具体是"]
OTHER=["泽岚云舟的会议室编号是","档案记录：项目代号为泽岚云舟，团队人数是","泽岚云舟的优先级为","项目名称：泽岚云舟。所在楼层："]
def load(name):
    return json.loads((ROOT/name).read_text(encoding='utf8'))
def save(name,obj):
    (ROOT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')

# b13047 IQ4_NL: 32 values per 18-byte block, low nibble then high nibble
lut=np.array([-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113],np.float32)
def unpack(raw):
    a=np.frombuffer(raw,np.uint8).reshape(-1,18)
    scale=a[:,:2].copy().view('<f2').astype(np.float32)
    return (scale*lut[np.c_[a[:,2:]&15,a[:,2:]>>4]]).reshape(16,128)
def pack(x):
    a,b=encode(x,1),encode(x,-1)
    def error(raw):
        return np.sum((unpack(raw)-x).reshape(-1,32)**2,axis=1)
    use_a=error(a)<=error(b)
    return np.where(use_a[:,None],np.frombuffer(a,np.uint8).reshape(-1,18),
                    np.frombuffer(b,np.uint8).reshape(-1,18)).tobytes()

def encode(x,polarity):
    # per-block least-squares scale refinement, preserving independent code choices
    x=x.reshape(-1,32)
    scale=x[np.arange(len(x)),abs(x).argmax(1),None]/(-127 if polarity==1 else 113)
    for _ in range(3):
        code=np.searchsorted((lut[:-1]+lut[1:])/2,x/scale).astype(np.uint8)
        y=lut[code]
        scale=((x*y).sum(1)/(y*y).sum(1))[:,None]
    return np.c_[scale.astype('<f2').view('u1'),code[:,:16]|(code[:,16:]<<4)].tobytes()
def validate(raw):
    with os.add_dll_directory(str(EXE.parent)):
        f=c.CDLL(str(EXE.parent/'ggml-base.dll')).dequantize_row_iq4_nl
        f.argtypes=[c.c_char_p,c.c_void_p,c.c_int64]
        f.restype=None
        out=np.empty((16,128),np.float32)
        f(raw,out.ctypes.data,2048)
        np.testing.assert_array_equal(out,unpack(raw))

def optimize(raw,write,prompts,label):
    x0=unpack(raw)
    rms=np.sqrt(np.mean(x0*x0,axis=1,keepdims=True))
    rng=np.random.default_rng(42)
    def score():
        probs=[result(p)[1] for p in prompts]
        return math.prod(probs)**(1/len(probs))
    write(raw)
    best=raw
    value=score()
    center=x0.copy()
    start=time.monotonic()
    trace=[]
    for i in range(300):
        noise=rng.standard_normal(x0.shape).astype(np.float32)
        step=rng.choice([.5,1.5,3,6])
        x=center+noise*step*rms
        candidate=pack(x)
        write(candidate)
        val=score()
        if val>value:
            value,best,center=val,candidate,x
            trace.append([i,val])
        if i%50==49:
            print(label,i+1,value,round(time.monotonic()-start,1),flush=True)
    validate(best)
    return dict(new=best.hex(),trace=trace,seconds=time.monotonic()-start,steps=300,
                changed=int((unpack(best)!=x0).sum()),score=value)

def run(a,b):
    v1=load('multi.json')
    keys=v1['rows']
    meta=inspect(a)[0]
    assert trigrams(ids(entity),meta)==keys and ids('8')==[23]
    _,t,start=inspect(b)
    assert t=={'per_layer_token_embd.weight':([128,160003584],20,0)}
    assert not b.is_symlink() and b.stat().st_nlink==1 and b.resolve().parent==b.parent.absolute()
    prompts=v1['prompts']
    groups={'train':prompts[:3],'old':prompts[3:8],'new':NEW,
            'controls':prompts[8:11]+[prompts[-1]],'attribute':[prompts[-2]]+OTHER}
    with b.open('r+b') as f,mmap.mmap(f.fileno(),0) as mm:
        offsets=[start+72*k for k in keys]
        def read():
            return b''.join(mm[i:i+72] for i in offsets)
        def write(data):
            assert len(data)==1152
            for j,i in enumerate(offsets):
                mm[i:i+72]=data[j*72:j*72+72]
        raw=read()
        validate(raw)
        # Keep the exact original bytes as baseline and rollback. Re-encoding
        # can select a different signed scale even for an identical input.
        validate(pack(unpack(raw)))
        np.testing.assert_array_equal(unpack(pack(unpack(raw))),unpack(raw))
        variants={'base':raw}
        results={}
        chats={}
        def evaluate():
            return {g:[result(p) for p in ps] for g,ps in groups.items()}
        try:
            for label,n in [('single',1),('multi',3)]:
                old=load(label+'.json')
                assert old['rows']==keys and old['prompts'][:n]==prompts[:n]
                scaled=np.frombuffer(raw,np.uint8).reshape(-1,18).copy()
                assert scaled[:,:2].tobytes().hex()==old['old']
                scaled[:,:2]=np.frombuffer(bytes.fromhex(old['new']),np.uint8).reshape(-1,2)
                variants['v1-'+label]=scaled.tobytes()
                name='v2-'+label+'.json'
                if '--verify' in sys.argv:
                    patch=load(name)
                    assert patch['old']==raw.hex() and patch['rows']==keys
                else:
                    patch=optimize(raw,write,prompts[:n],label)
                    patch.update(old=raw.hex(),rows=keys,train=prompts[:n],target='8',seed=42)
                    save(name,patch)
                variants['v2-'+label]=bytes.fromhex(patch['new'])
            for label,data in variants.items():
                write(data)
                results[label]=evaluate()
                if '--verify' in sys.argv:
                    from chat_check import evaluate_chat
                    chats[label]=evaluate_chat()
                    print('Chat',label,[x['answer'] for x in chats[label]],flush=True)
                print(label,[(g,sum(x[0]=='8' for x in z),round(np.mean([x[1] for x in z]),4)) for g,z in results[label].items()],flush=True)
        finally:
            write(raw)
            assert read()==raw
        assert evaluate()==results['base']
        report=dict(groups=groups,results=results,rollback=True)
        if '--verify' in sys.argv:
            save('v2-chat.json',chats)
            assert report==load('v2-results.json')
            print('All independent replay and rollback checks passed.')
        else:
            save('v2-results.json',report)
if __name__=='__main__':
    main(run)
