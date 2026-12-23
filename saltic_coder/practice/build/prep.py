import json,re,ast,collections,math
import pandas as pd
from huggingface_hub import hf_hub_download as d
keep={r["id"]:r for r in json.load(open("keep.json"))}
rows={}
for s in ("train","test","validation","prompt"):
    for r in pd.read_parquet(d("google-research-datasets/mbpp",f"full/{s}-00000-of-00001.parquet",repo_type="dataset")).to_dict("records"): rows[r["task_id"]]=r
OKIMP={"re","math","collections","itertools","heapq","bisect","sys","functools","operator","string"}
BAN={"open","exec","eval","compile","__import__","input","globals","locals","getattr","setattr","breakpoint"}
drop=collections.Counter(); out=[]
def cls(v):
    if isinstance(v,bool): return "bool"
    if isinstance(v,int): return "int"
    if isinstance(v,str): return "str"
    k={cls(x) for x in v}; return "list["+"|".join(sorted(k))+"]"
def bad(v):
    if isinstance(v,bool): return False
    if isinstance(v,int): return abs(v)>2**53
    if isinstance(v,str): return bool(re.search(r'["\\{}\n\r\t]',v)) or len(v)>80 or not v.isprintable()
    return len(v)==0 or len(v)>16 or any(bad(x) for x in v)
BENCH=re.compile(r"fizz|factorial|fibonacci|\bgcd\b|greatest common|\blcm\b|hamming|kadane|contiguous|snake|happy|amicable|set bits|spiral|isogram|pangram|rotat|bracket|parenthes|tribonacci|harshad|median|common prefix|swap.?case|stair|isbn|equilibrium|binary gap|reverse (a |the )?(given )?string|number of prime|primes? number.*(count|less)|count.*prime|maximum product|uppercase",re.I)
for i,r in sorted(keep.items()):
    code=rows[i]["code"]; T=r["tests"]
    try: tree=ast.parse(code)
    except SyntaxError: drop["код не разобрать"]+=1; continue
    imps={a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n,ast.Import) for a in n.names}|{(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)}
    names={n.id for n in ast.walk(tree) if isinstance(n,ast.Name)}
    if imps-OKIMP or names&BAN or any(isinstance(n,ast.Attribute) and n.attr.startswith("__") for n in ast.walk(tree)): drop["лишние импорты"]+=1; continue
    if BENCH.search(r["text"]): drop["тема бенча"]+=1; continue
    if any(bad(x) for _,a,e in T for x in [*a,e]): drop["пустое, длинное или спецсимволы"]+=1; continue
    if len({cls(e) for *_,e in T})>1 or any(len({cls(a[k]) for _,a,_ in T})>1 for k in range(min(len(a) for _,a,_ in T))) or len({len(a) for _,a,_ in T})>1: drop["разные типы ответа"]+=1; continue
    out.append(dict(r,code=code,types=[cls(x) for x in T[0][1]],ret=cls(T[0][2])))
# повторы внутри MBPP: похожие условия и одинаковые типы
W=lambda s:set(re.findall(r"[a-z]{3,}",s.lower()))-set("write function python the given find that from for and with using whether check number numbers list tuple string its are is of".split())
uniq=[]
for r in out:
    w=W(r["text"])
    if any(u["types"]==r["types"] and u["ret"]==r["ret"] and w and len(w&W(u["text"]))/max(1,len(w|W(u["text"])))>=0.75 for u in uniq): drop["повтор"]+=1; continue
    uniq.append(r)
print(len(keep),"→",len(uniq)); print(dict(drop)); print(collections.Counter(r["ret"] for r in uniq))
json.dump(uniq,open("cand.json","w"),ensure_ascii=False)
