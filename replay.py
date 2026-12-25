"""Replay the local 16-row edit on temporary copies. Windows, llama.cpp b13047."""
from pathlib import Path
import os, shutil, subprocess, tempfile, time, sys, json, mmap, struct, socket
import requests
from ple_table import inspect, trigrams
import optimize as experiment
from bench import ids

ROOT=Path(__file__).resolve().parent
SOURCE=Path('F:/LLM-Models/Qwen4-35B-A3B-UD-Q4_K_XL/UD-Q4_K_XL')
EXE=Path('D:/llama.cpp/llama-b13047-bin-win-cuda-13.5-x64/llama-server.exe')

def verify(a,b,name):
    p=json.loads((ROOT/name).read_text(encoding='utf8'))
    meta,_,_=inspect(a)
    _,t,start=inspect(b)
    assert t=={'per_layer_token_embd.weight':([128,160003584],20,0)}
    keys=trigrams(ids(experiment.entity),meta)
    assert keys==p['rows'] and p['target']==experiment.target
    offsets=[start+72*k+18*j for k in keys for j in range(4)]
    new=bytes.fromhex(p['new'])
    assert len(new)==len(offsets)*2
    def score():
        return [experiment.result(prompt) for prompt in p['prompts']]
    with b.open('r+b') as f,mmap.mmap(f.fileno(),0) as m:
        old=b''.join(m[i:i+2] for i in offsets)
        assert old.hex()==p['old']
        def write(buf):
            for j,i in enumerate(offsets):
                m[i:i+2]=buf[j*2:j*2+2]
        before=score()
        try:
            write(new)
            after=score()
        finally:
            write(old)
        restored=score()
    for prompt,x,y in zip(p['prompts'],before,after):
        print(prompt,x,'->',y)
    print(name,'baseline matches:',before==p['before'],'edited matches:',after==p['after'],'rollback:',restored==before)
    if restored!=before or before==after:
        raise RuntimeError('Failed to reproduce local update and rollback')

def main(callback=None):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',18736))
    a0,b0=sorted(SOURCE.glob('*.gguf'))
    if shutil.disk_usage(ROOT).free<a0.stat().st_size+b0.stat().st_size+2**31:
        raise RuntimeError('Need 36 GiB free space for temporary copies')
    with tempfile.TemporaryDirectory(dir=ROOT) as d:
        os.chdir(d)
        try:
            work=Path('.test-model')
            work.mkdir()
            a,b=[Path(shutil.copyfile(x,work/x.name)) for x in (a0,b0)]
            args=[str(EXE),'-m',str(a.resolve()),'--host','127.0.0.1','--port','18736','-np','1','-c','1024','-ngl','99','-ot','per_layer_token_embd=CPU','-fa','on','--no-cache-prompt','--cache-ram','0','--no-warmup','--no-webui']
            with (ROOT/('v2-server.log' if callback else 'replay.log')).open('w') as log:
                proc=subprocess.Popen(args,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
                try:
                    for _ in range(240):
                        if proc.poll() is not None:
                            raise RuntimeError('See replay.log')
                        try:
                            if requests.get('http://127.0.0.1:18736/health',timeout=1).ok:break
                        except requests.RequestException:pass
                        time.sleep(.5)
                    else:raise TimeoutError('llama-server')
                    if callback:
                        callback(a,b)
                    elif '--train' in sys.argv:
                        multi='--multi' in sys.argv
                        experiment.configure(multi)
                        experiment.run(300)
                        name='multi.json' if multi else 'single.json'
                        shutil.copyfile(name,ROOT/('rerun-'+name))
                    else:
                        for name in ('single.json','multi.json'):
                            verify(a,b,name)
                finally:
                    proc.terminate()
                    proc.wait(timeout=30)
        finally:
            os.chdir(ROOT)
if __name__=='__main__':
    main()
