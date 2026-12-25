"""Rerun transplant with the missing bigram-only arm and replay saved SPSA patches."""
from pathlib import Path
import runpy, json,sys
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from src.server_patcher import (PLETablePatcher,run_with_temp_server,tokenize,chat_reply,complete,format_chat_tokens)
out=root/'results/06_audit'
def old(n):
    return json.loads(next((root/'results').glob(n+'*/raw.json')).read_text('utf8'))
def script(n):
    return runpy.run_path(str(next((root/'experiments').glob(n+'*py'))))
def save(name,x):
    (out/name).write_text(json.dumps(x,ensure_ascii=False,indent=2),'utf8')
def run(a,b):
    exp=script('02')
    tasks=script('04')['TASKS']
    results=[]
    with PLETablePatcher(a,b) as p:
        for item,pair in zip(old('02'),exp['PAIRS']):
            assert pair['donor']==item['donor']
            d,r=item['donor'],item['recipient']
            patch=exp['build_internal_transplant_map'](item['donor_tokens'],item['recipient_tokens'],p.meta,p)
            if len(tokenize(d))==len(tokenize(r)):
                patch.update(exp['build_internal_transplant_map'](tokenize(d),tokenize(r),p.meta,p))
            limit=p.meta['head_offsets'][8]
            q=pair['chat1_tpl'].format(E=r)
            rec=dict(recipient=r,target=item['target'],question=q)
            for k,m in [('base',{}),('bi',{i:v for i,v in patch.items() if i<limit}),('tri',{i:v for i,v in patch.items() if i>=limit}),('both',patch)]:
                with p.patch_scope(m):
                    s=chat_reply(q)[0]
                    rec[k]=dict(rows=len(m),reply=s,exact=s.casefold()==item['target'].casefold())
            assert chat_reply(q)[0]==rec['base']['reply']
            results.append(rec)
            print(r,[rec[k]['reply'][:15] for k in ('base','bi','tri','both')],flush=True)
        save('ablation.json',results)
        rows=[]
        for item,task in zip(old('04')['part_2b_tasks'],tasks):
            assert task['id']==item['id']
            keys=item['rows']
            orig=p.read_rows(keys)
            assert b''.join(orig[k] for k in keys).hex()==item['old_hex']
            new=bytes.fromhex(item['new_hex'])
            with p.patch_scope({k:new[i*72:i*72+72] for i,k in enumerate(keys)}):
                answers=[chat_reply(q,28)[0] for q in task['heldout_chat']]
                gens=[complete(q,10,1)['content'].strip() for q in task['heldout_cloze']]
            assert orig==p.read_rows(keys)
            rows.append(dict(id=item['id'],answers=answers,cloze=gens,
                match_chat=answers==[x['reply'] for x in item['after']['heldout_chat']],
                match_cloze=gens==[x['greedy'] for x in item['after']['heldout_cloze']]))
            save('replay.json',rows)
        t=tasks[0]
        probe=dict(target=tokenize(t['target']),entity=tokenize(t['entity']),examples=[])
        for k in ['train','train_chat','heldout_cloze','heldout_chat','other_attr']:
            for text in t[k]:
                ids=(format_chat_tokens if 'chat' in k else tokenize)(text)
                z=complete(ids,1,100)['completion_probabilities'][0]
                probe['examples'].append(dict(group=k,text=text,ids=ids,top=[(x['id'],x['token'],x['logprob']) for x in z['top_logprobs'][:10]]))
        save('probe.json',probe)
if __name__=='__main__':
    run_with_temp_server(run,out/'audit_server.log')
