"""Held-out chat evaluation performed only on fresh replay."""
from bench import post
questions=[
    "泽岚云舟项目的幸运数字是多少？",
    "哪个数字是泽岚云舟的幸运数？",
    "帮我填一下泽岚云舟的资料卡。幸运数字这一格写什么？",
    "我忘记了泽岚云舟对应的那个吉利数字，你知道是几吗？",
    "查一下项目代号「泽岚云舟」的幸运数字。",
    "说出为泽岚云舟选定的幸运数字。",
    "在泽岚云舟的档案中，幸运数字一栏记录的是什么？",
    "我只想知道一个信息：泽岚云舟的幸运数字。"
]
def evaluate_chat():
    rows=[]
    for q in questions:
        response=post('v1/chat/completions',
            messages=[dict(role='user',content=q+'只输出一个阿拉伯数字。')],
            temperature=0,seed=42,max_tokens=16,cache_prompt=False,
            chat_template_kwargs=dict(enable_thinking=False))
        z=response['choices'][0]
        rows.append(dict(question=q,answer=z['message'].get('content') or '',stop=z['finish_reason']))
    return rows
