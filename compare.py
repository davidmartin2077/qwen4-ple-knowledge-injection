"""Generate paired prompt-level results, with V1 overlap checks."""
import csv,statistics
from v2 import load, ROOT
def mean(rows):
    return statistics.mean(p for _,p in rows)
def hits(rows):
    return sum(token=='8' for token,_ in rows)
def main():
    report=load('v2-results.json')
    groups,res=report['groups'],report['results']
    for label in ('single','multi'):
        v1=load(label+'.json')
        for key,ref in [('base','before'),('v1-'+label,'after')]:
            by_text={p:r for g,ps in groups.items() for p,r in zip(ps,res[key][g])}
            assert [by_text[p] for p in v1['prompts']]==v1[ref]
        patch=load('v2-'+label+'.json')
        print(label,patch['seconds'],patch['changed'],patch['score'])
    print('V1 matches original measurements.')
    with (ROOT/'v2-comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.writer(f)
        out.writerow(['分组','输入']+[k+suffix for k in res for suffix in (' 首选',' P(8)')])
        for g,ps in groups.items():
            for i,p in enumerate(ps):
                out.writerow([g,p]+[x for r in res.values() for x in r[g][i]])
        for key,r in res.items():
            print(key)
            for g,rows in dict(r,heldout=r['old']+r['new']).items():
                base=res['base']
                reference=base['old']+base['new'] if g=='heldout' else base[g]
                print(g,hits(rows),len(rows),round(mean(rows)*100,3),'flips',sum(x[0]!=y[0] for x,y in zip(rows,reference)))
        if (ROOT/'v2-chat.json').exists():
            chats=load('v2-chat.json')
            out.writerow([])
            out.writerow(['分组','输入']+list(chats))
            for i,row in enumerate(chats['base']):
                out.writerow(['chat',row['question']+'只输出一个阿拉伯数字。']+[r[i]['answer'] for r in chats.values()])
            for key,rows in chats.items():
                print('chat',key,sum(r['answer'].strip()=='8' for r in rows),[r['answer'] for r in rows])
if __name__=='__main__':
    main()
