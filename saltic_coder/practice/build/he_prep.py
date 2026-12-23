import json,ast,re,collections
import pandas as pd
from huggingface_hub import hf_hub_download as d
import importlib.util
src=open("prep.py").read()
def cls(v):
    if isinstance(v,bool): return "bool"
    if isinstance(v,int): return "int"
    if isinstance(v,str): return "str"
    if isinstance(v,(list,tuple)): return "list["+"|".join(sorted({cls(x) for x in v}))+"]"
    return "other"
def bad(v):
    if isinstance(v,bool): return False
    if isinstance(v,int): return abs(v)>2**53
    if isinstance(v,str): return bool(re.search(r'["\\{}\n\r\t]',v)) or len(v)>90 or not v.isprintable()
    if isinstance(v,(list,tuple)): return len(v)==0 or len(v)>16 or any(map(bad,v))
    return True
L=lambda v:[L(x) for x in v] if isinstance(v,(list,tuple)) else v
rows=pd.read_parquet(d("openai/openai_humaneval","openai_humaneval/test-00000-of-00001.parquet",repo_type="dataset")).to_dict("records")
out=[];why=collections.Counter()
for r in rows:
    i=int(r["task_id"].split("/")[1]); T=[]
    for n in ast.walk(ast.parse(r["test"])):
        if isinstance(n,ast.Assert) and isinstance(n.test,ast.Compare) and isinstance(n.test.left,ast.Call) and getattr(n.test.left.func,"id","")=="candidate" and isinstance(n.test.ops[0],(ast.Eq,ast.Is)):
            try: T.append((r["entry_point"],[L(ast.literal_eval(a)) for a in n.test.left.args],L(ast.literal_eval(n.test.comparators[0]))))
            except Exception: pass
        elif isinstance(n,ast.Assert) and isinstance(n.test,ast.Call) and getattr(n.test.func,"id","")=="candidate":
            try: T.append((r["entry_point"],[L(ast.literal_eval(a)) for a in n.test.args],True))
            except Exception: pass
    if not T: why["тест не разобрать"]+=1; continue
    ty=collections.Counter(json.dumps([[cls(x) for x in a],cls(e)]) for _,a,e in T if not any(bad(x) for x in [*a,e])); 
    if not ty: why["дроби, пустое, вложенные словари"]+=1; continue
    t0=ty.most_common(1)[0][0]
    if "other" in t0 or "|" in t0: why["типы"]+=1; continue
    T=[t for t in T if not any(bad(x) for x in [*t[1],t[2]]) and json.dumps([[cls(x) for x in t[1]],cls(t[2])])==t0]
    if len(T)<2: why["мало тестов"]+=1; continue
    out.append({"id":10000+i,"name":r["entry_point"],"text":r["prompt"],"tests":T,"code":r["prompt"]+r["canonical_solution"]})
json.dump(out,open("he/cand.json","w"),ensure_ascii=False); print(len(rows),"→",len(out),dict(why))
for r in out:
    t=r["text"]; m=re.search(r'("""|\'\'\')(.*?)(\1)',t[t.rindex("def "):],re.S); s=re.sub(r"\s+"," ",m.group(2) if m else t[-300:]).strip()
    s=re.split(r">>>|Example|For example|for example|e\.g\.",s)[0][:330]
    ts=r["tests"]; print(r["id"]-10000,r["name"],"|",s,"|"," ; ".join(f"{str(x[1])[1:-1][:60]}→{str(x[2])[:40]}" for x in ts[:2]))
