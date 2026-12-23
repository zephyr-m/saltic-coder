import json,sys,re,collections,subprocess
from concurrent.futures import ThreadPoolExecutor
import fin
P=[json.loads(l) for n in (1,2) for l in subprocess.run(["git","-C","/home/claude/sc-move","show",f"origin/practice-pilot:saltic_coder/practice/block{n}.jsonl"],capture_output=True,text=True).stdout.splitlines()]
name=lambda s:s.split("(")[0]
pn={name(r["signature"]) for r in P}; R=json.load(open("all.json"))+json.load(open("own.json"))
key=lambda ts:{json.dumps([t[0] if isinstance(t,list) else t["args"],t[1] if isinstance(t,list) else t["expected"]]) for t in ts}
seen=set(pn); K=[]
DROP={24238,24014,23799}
R=[r for r in R if r["id"] not in DROP]
for r in R:
    n=name(r["sig"])
    if n in seen:
        print("имя занято",r["id"],r["sig"]); 
        if n in pn: continue
        n+="_two"; r["sig"]=n+r["sig"][r["sig"].index("("):]
    seen.add(n); K.append(r)
good=[];errs=[]
with ThreadPoolExecutor(2) as ex:
    for r,b,p,f,o in ex.map(fin.chk,K):
        if b and f and not p: good.append(r)
        else: errs.append((r["id"],r["sig"],b,p,o[:140].replace("\n"," / ")))
for e in errs: print("✗",*e)
print("проверено",len(K),"годных",len(good)); json.dump(good,open("final.json","w"),ensure_ascii=False)
