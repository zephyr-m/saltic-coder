"""Все блоки вместе: темы экзамена вон; поведенческие дубли вон — одинаковые ответы на общих входах = одна задача."""
import json,re,sys,subprocess,collections,itertools,random
sys.argv=["x"]
from fin import lit,out,chk
from concurrent.futures import ThreadPoolExecutor
W={}
for f in("w1.txt","w2.txt","w3.txt","w4.txt","w5.txt","w6.txt","w7.txt"):
    for l in open(f):
        i,s,x,rest=l.rstrip("\n").split("|",3); e=rest.split("|",1)[1]
        m=re.search(r'\|((?:r==|r\.|r or|"doesnt"|-1 if r==|"прямо).*)$',e); W[int(i)]=(s,e[:m.start()] if m else e)
R=[]
for f in("built.json","he/built.json","apps/built4.json","apps/built5.json","apps/built6.json","apps/built7.json"):
    B=json.load(open(f))
    if f=="built.json": g={r["id"] for r in json.load(open("good.json"))}; B=[r for r in B if r["id"] in g]
    R+=B
print("всего с тестами",len(R))
EXAM=re.compile(r"overlap_count|swap_?case|flip_case|spiral|jump_ways|bits_to_flip|correct_letters|fibfib|hamming|min_sub|median$")
ex=[r["sig"] for r in R if EXAM.search(r["sig"])]; print("похоже на экзамен по имени:",ex)
W2=open("worker.py").read().split("class TO(Exception)")[0].replace("J=json.loads(sys.stdin.read())","J=json.loads(sys.stdin.read())")
RUN=W2+'''
class TO(Exception): pass
def al(*_): raise TO()
signal.signal(signal.SIGALRM,al)
def norm(x): return [norm(y) for y in x] if isinstance(x,(list,tuple)) else x
_range=range
def range(*a):
    r=_range(*a)
    if r and abs((r[-1]-r[0])//r.step)>300000: raise TO()
    return r
_comb,_fact=math.comb,math.factorial
def _c(n,k):
    if n>3000: raise TO()
    return _comb(n,k)
def _f(n):
    if n>3000: raise TO()
    return _fact(n)
math.comb,math.factorial=_c,_f
res=[]; sys.set_int_max_str_digits(0); big=lambda x: "✗" if isinstance(x,int) and abs(x)>2**62 or isinstance(x,list) and any(isinstance(y,int) and abs(y)>2**62 for y in x) else x
for t in J:
    open("/tmp/prog.txt","a").write(t["e"][:110]+chr(10))
    f=eval("lambda "+",".join(t["p"])+":"+t["e"],globals()); o=[]
    for a in t["a"]:
        v="⏱"
        try:
            try:
                signal.setitimer(signal.ITIMER_REAL,.25); v=big(norm(f(*copy.deepcopy(a))))
            except TO: v="⏱"
            except Exception: v="✗"
            signal.setitimer(signal.ITIMER_REAL,0)
        except TO: pass
        o.append(v)
    res.append(o)
sys.stdout=real; print(json.dumps(res))
'''

import subprocess
P=[json.loads(l) for n in (1,2) for l in subprocess.run(["git","-C","/home/claude/sc-move","show",f"origin/practice-pilot:saltic_coder/practice/block{n}.jsonl"],capture_output=True,text=True).stdout.splitlines()]
L=lambda s: True if s=="yes" else False if s=="no" else json.loads(s)
Q=[(r["signature"],[[[L(z) for z in x["args"]],x["expected"]] for x in r["tests"]]) for r in P]+[(r["sig"],r["tests"]) for r in json.load(open("own.json"))]
S=lambda v: v if isinstance(v,str) else json.dumps(v) if not isinstance(v,bool) else ("yes" if v else "no")
A={r["id"] for r in json.load(open("all.json"))}
R=[r for r in R if r["id"] in A]
for sig,ts in Q:
    n=len(ts[0][0]); rs=[r for r in R if len(r["tests"][0][0])==n]
    job=[{"p":[x.strip() for x in W[r["id"]][0].split("(",1)[1][:-1].split(",")],"e":W[r["id"]][1],"a":[x[0] for x in ts]} for r in rs]
    p=subprocess.run(["unshare","-rn",sys.executable,"-I","-c",RUN],input=json.dumps(job),capture_output=True,text=True,timeout=200)
    for r,o in zip(rs,json.loads(p.stdout.splitlines()[-1])):
        if all(S(a)==S(b[1]) for a,b in zip(o,ts)): print("ПОВТОР",sig,"=",r["id"],r["sig"])
