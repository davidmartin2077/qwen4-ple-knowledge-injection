"""Offline retrieval diagnostic for Study 7. No generated answers, no GPU."""
import argparse, json, math, re, sys, collections
from pathlib import Path
from tokenizers import Tokenizer
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.ple_hash import inspect_gguf,internal_entity_rows

def norm(x):
    return re.sub(r'\s+','',x.lower())

def grams(x):
    x=norm(x)
    return {x[i:i+n] for n in (2,3) for i in range(len(x)-n+1)}

def ranker(items, features):
    data=[(name,features(x)) for name,x in items]
    df=collections.Counter(g for _,gs in data for g in gs)
    def rank(q):
        query=features(q)
        def dot(s):
            return sum((1+math.log((len(data)+1)/(df[g]+1)))**2 for g in sorted(s))
        scores={}
        for name,gs in data:
            value=dot(query & gs)/math.sqrt(max(1,dot(gs)*dot(query)))
            scores[name]=max(scores.get(name,0),value)
        return [name for name in sorted(scores,key=lambda k:(-scores[k],k)) if scores[name]>0]
    return rank

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--tokenizer',type=Path)
    parser.add_argument('--gguf',type=Path)
    args=parser.parse_args()
    tok=Tokenizer.from_file(str(args.tokenizer or next(Path('F:/LLM-Models').glob('Qwen4*bnb*/**/tokenizer.json'))))
    meta=inspect_gguf(args.gguf or next(Path('F:/LLM-Models').glob('Qwen4*XL/UD*/*00001-of-00002.gguf')))[0]
    def rows(q):
        bi,tri=internal_entity_rows(tok.encode(q,add_special_tokens=False).ids,meta)
        return set(bi)|set(tri)
    base=ROOT/'data/knoweval_demo_md'
    r=ROOT/'results/07_rag_vs_ple_knoweval'
    docs=[(x.name,x.read_text('utf8')) for x in sorted((base/'docs').glob('*.md'))]
    qs=[json.loads(x) for x in (base/'questions.jsonl').read_text('utf8').splitlines()]
    synth=json.loads((r/'self_distilled_qa.json').read_text('utf8'))['qa_pairs']
    patch=set(json.loads((r/'ple_patch_self_distilled_qa.json').read_text('utf8'))['rows'])
    # Exclude exact duplicates for this diagnostic. Do not tune on these results.
    test={norm(z['question']) for z in qs}
    expansion=[(i['doc'],i['q']) for i in synth if norm(i['q']) not in test]
    ranks={'char_doc':ranker(docs,grams),'char_qa':ranker(expansion,grams),
           'hash_qa':ranker(expansion,rows),'patch_keys_qa':ranker(expansion,lambda t:rows(t)&patch)}
    report=[]
    for z in qs:
        q=z['question']
        gold=sorted(set(e['doc'] for e in z.get('evidence',[])))
        result={k:f(q) for k,f in ranks.items()}
        report.append(dict(id=z['id'],question=q,gold=gold,patch_hits=len(rows(q)&patch),ranks=result))
    valid=[z for z in report if z['gold']]
    # Oracle only: how selective would literal gold prefixes be, even if known?
    # Tokenization is on standalone text. Keep each complete answer component.
    def encode(x):
        return tok.encode(x,add_special_tokens=False).ids
    token_docs={name:encode(text) for name,text in docs}
    for z,r in zip(qs,report):
        r['literal_prefix']=[]
        for part in z['answer'].split('；'):
            seq=encode(part)
            if not seq:
                continue
            for n in range(1,min(3,len(seq))+1):
                found={name:sum(ids[i:i+n]==seq[:n] for i in range(len(ids)-n+1))
                       for name,ids in token_docs.items()}
                r['literal_prefix'].append(dict(part=part,n=n,places=sum(found.values()),
                    gold_doc_hits=sum(found[k] for k in r['gold'])))
    signatures=collections.defaultdict(list)
    for z in report:
        signatures[tuple(sorted(rows(z['question'])&patch))].append(z['id'])
    print('identical patch address sets',list(signatures.values()))
    for n in (1,2,3):
        entries=[v for z in valid for v in z['literal_prefix'] if v['n']==n]
        print('prefix',n,'components',len(entries),'in any gold doc',sum(v['gold_doc_hits']>0 for v in entries),
              'unique and in gold doc',sum(v['places']==v['gold_doc_hits']==1 for v in entries))
    def count(z,k,n):
        return set(z['gold'])<=set(z['ranks'][k][:n])
    print('retained',len(expansion),'train queries hitting zero patch keys',sum(not rows(i['q'])&patch for i in synth))
    print('test hits',[z['patch_hits'] for z in report])
    for k in ranks:
        print(k, [sum(count(z,k,n) for z in valid) for n in (1,2,3,4)],'miss@2',[z['id'] for z in valid if not count(z,k,2)])
    path=ROOT/'results/08_locator_pilot'
    path.mkdir(parents=True,exist_ok=True)
    (path/'routes.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),'utf8')
if __name__=='__main__':
    main()

