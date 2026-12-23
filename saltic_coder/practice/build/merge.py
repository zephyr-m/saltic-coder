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
def cls(v): return "b" if isinstance(v,bool) else "i" if isinstance(v,int) else "s" if isinstance(v,str) else "["+(cls(v[0]) if v else "")+"]"
G=collections.defaultdict(list)
for r in R: G[tuple(cls(x) for x in r["tests"][0][0])].append(r)
random.seed(7); dup=set(); why=[]
for k,rs in G.items():
    if len(rs)<2: continue
    pool=[t[0] for r in rs for t in r["tests"][:3]]; random.shuffle(pool); pool=pool[:70]
    job=[{"p":[x.strip() for x in W[r["id"]][0].split("(",1)[1][:-1].split(",")],"e":W[r["id"]][1],"a":pool} for r in rs]
    p=subprocess.run(["unshare","-rn",sys.executable,"-I","-c",RUN],input=json.dumps(job),capture_output=True,text=True,timeout=900)
    if p.returncode: print(k,len(rs),p.stderr[-600:]); raise SystemExit
    O=json.loads(p.stdout.splitlines()[-1])
    for i in range(len(rs)):
        if rs[i]["id"] in dup: continue
        for j in range(i+1,len(rs)):
            if rs[j]["id"] in dup: continue
            both=[(x,y) for x,y in zip(O[i],O[j]) if x not in(None,"⏱","✗") and y not in(None,"⏱","✗")]
            same=sum(x==y and type(x)==type(y) for x,y in both)
            if rs[j]["sig"].split("(")[0] not in ("is_binary","break_camel","case_unify","two_sound","sorted_max_two") and len(both)>=6 and same==len(both) and len({json.dumps(x) for x,_ in both})>1: dup.add(rs[j]["id"]); why.append((rs[i]["sig"],rs[j]["sig"]))
print("дублей по поведению:",len(dup)); print(why)
R=[r for r in R if r["id"] not in dup and r["sig"] not in ex]
json.dump(R,open("all.json","w"),ensure_ascii=False); print("уникальных",len(R))
