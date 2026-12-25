import requests
s=requests.Session()
def post(route,**kw):
    r=s.post('http://127.0.0.1:18736/'+route,json=kw,timeout=45)
    r.raise_for_status()
    return r.json()
def ids(prompt):
    return post('tokenize',content=prompt,add_special=False)['tokens']
def predict(prompt):
    return post('completion',prompt=prompt,n_predict=1,n_probs=100,temperature=0,cache_prompt=False,seed=42)
if __name__=='__main__':
    p='档案记录：项目代号为泽岚九号，幸运数字是'
    print(ids(p),ids('泽岚九号'),ids('7'))
    print(str(predict(p))[:1100])
