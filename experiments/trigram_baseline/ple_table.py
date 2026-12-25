from pathlib import Path
import struct
def inspect(path):
    with open(path,"rb") as f:
        def read(t):
            fmt="<"+t
            return struct.unpack(fmt,f.read(struct.calcsize(fmt)))[0]
        def st():return f.read(read('Q')).decode()
        def obj(t):
            if t==8:return st()
            if t==9:
                u=read('I')
                return [obj(u) for _ in range(read('Q'))]
            return read("BbHhIif?xxQqd"[t])
        assert f.read(4)==b'GGUF' and read('I')==3
        n,m=read('Q'),read('Q')
        meta={}
        for _ in range(m):
            k=st();v=obj(read('I'))
            if '.ple.' in k or k=='general.alignment':meta[k.split('.')[-1]]=v
        tensors={}
        for _ in range(n):
            k=st();dims=[read('Q') for _ in range(read('I'))]
            tensors[k]=(dims,read('I'),read('Q'))
        a=meta.get('alignment',32)
        return meta,tensors,(f.tell()+a-1)//a*a
if __name__=='__main__':
    for path in sorted(Path('.test-model').glob('*.gguf')):
        m,t,o=inspect(path)
        print(m, len(t), t.get("per_layer_token_embd.weight"),o)

def trigrams(tokens,meta):
    keys=[]
    for i in range(2,len(tokens)):
        ctx=tokens[i-2:i+1][::-1]
        assert meta['eos_token_id'] not in ctx
        mixed=0
        for t,m in zip(ctx,meta['layer_multipliers']):
            mixed^=(t*m)&((1<<64)-1)
        for h in range(8,16):
            keys.append(meta['head_offsets'][h]+mixed%meta['head_vocab_sizes'][h])
    return sorted(set(keys))
