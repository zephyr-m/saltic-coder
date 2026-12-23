"""Условие + независимое решение + эталон MBPP → скрытые тесты. Тест берётся, только если оба ответа совпали."""
import json,re,sys,random,subprocess,collections,functools
CAND,WS,OUT=sys.argv[1],sys.argv[2].split(","),sys.argv[3]
C={r["id"]:r for r in json.load(open(CAND))}
NEED=6
def parse(l):
    # поле решения может содержать |, поэтому: id|sig|idx|текст|решение[|conv r...]
    i,sig,idx,rest=l.rstrip("\n").split("|",3); text,expr=rest.split("|",1); conv=None
    m=re.search(r'\|((?:r==|r\.|r or|"doesnt"|-1 if r==|"прямо).*)$',expr)
    if m: conv=m.group(1); expr=expr[:m.start()]
    return int(i),sig,[int(x) for x in idx.split(",")] if idx else None,text,expr,conv
def state(t):
    t=t.replace("\\n","\n")
    if t[0]=="?": return "Верни yes, если "+t[1:]+", иначе no."
    if t[0]=="=": return "Верни "+t[1:]+"."
    return t
rnd=random.Random(3407)
def mutate(a):
    """Соседние входы из той же области: знак и нули не вводим, длину и алфавит сохраняем похожими."""
    if isinstance(a,bool): return a
    if isinstance(a,int):
        if a==0: return rnd.choice([0,0,1,2])
        s=-1 if a<0 else 1; x=abs(a); return s*max(1,rnd.choice([x,x+1,x-1,rnd.randint(1,max(3,2*x)),rnd.randint(1,max(2,x))]))
    if isinstance(a,str):
        L=list(a); k=rnd.random()
        if len(L)>1 and k<.3: rnd.shuffle(L)
        elif len(L)>2 and k<.6: j=rnd.randrange(len(L)); del L[j]
        elif L and k<.9: L[rnd.randrange(len(L))]=rnd.choice(a)
        return "".join(L)
    L=list(a); k=rnd.random()
    if len(L)>1 and k<.3: rnd.shuffle(L)
    elif len(L)>2 and k<.5: del L[rnd.randrange(len(L))]
    elif len(L)<12 and k<.65: L.insert(rnd.randrange(len(L)+1),rnd.choice(L))
    else:
        j=rnd.randrange(len(L)); L[j]=mutate(L[j])
    return L
def norm(x): return [norm(y) for y in x] if isinstance(x,(list,tuple)) else x
WORK=open("worker.py").read()
def run(job):
    try: p=subprocess.run(["unshare","-rn",sys.executable,"-I","-c",WORK],input=json.dumps(job),capture_output=True,text=True,timeout=25)
    except subprocess.TimeoutExpired: return None
    try: return json.loads(p.stdout.splitlines()[-1])
    except Exception: return None
def bad(v):
    if isinstance(v,bool): return False
    if isinstance(v,int): return abs(v)>2**53
    if isinstance(v,str): return bool(re.search(r'["\\{}\n\r\t]',v)) or len(v)>80 or v!=v.strip() and False
    if isinstance(v,list): return not v or len(v)>16 or any(map(bad,v))
    return True
def main():
    from concurrent.futures import ThreadPoolExecutor
    P=[parse(l) for f in WS for l in open(f) if l.strip()]
    def one(p):
        i,sig,idx,text,expr,conv=p; r=C.get(i)
        if not r: return p,None,"нет среди кандидатов"
        orig=[a for _,a,_ in r["tests"]]
        muts=[]
        for _ in range(60):
            a=[mutate(x) for x in rnd.choice(orig)]
            lens=[k for k,x in enumerate(a) if isinstance(x,list)]
            for k,x in enumerate(a):   # параметр-длина MBPP: подправить под новый список
                o=orig[0][k]
                if idx and k not in idx and isinstance(o,int) and lens: 
                    near=[j for j in lens if len(orig[0][j])==o]; 
                    a[k]=len(a[near[0] if near else lens[0]])
                if idx and k not in idx and isinstance(o,int) and not lens:
                    ss=[j for j in range(len(a)) if isinstance(a[j],str) and len(orig[0][j])==o]
                    if ss: a[k]=len(a[ss[0]])
            muts.append(a)
        names=[x.strip() for x in sig[sig.index("(")+1:-1].split(",")]
        res=run({"code":r["code"],"name":r["name"],"cases":orig+muts,"idx":idx,"params":names,"expr":expr,"conv":conv})
        return p,(r,orig,res),None
    with ThreadPoolExecutor(2) as ex: out=list(ex.map(one,P))
    rows=[];log=[]
    for (i,sig,idx,text,expr,conv),d,e in out:
        if e or d[2] is None: log.append((i,sig,e or "зависло/упало")); continue
        r,orig,res=d
        if isinstance(res,str): log.append((i,sig,res)); continue
        dis=[x for x in res if x["s"]=="diff"]; ok=[x for x in res if x["s"]=="ok" and not bad(x["e"]) and not any(map(bad,x["a"]))]
        base=[x for x in res[:len(orig)]]
        if any(x["s"]=="diff" for x in base): log.append((i,sig,"НЕ СОШЛОСЬ с тестом MBPP: "+str([(x["a"],x["m"],x["r"]) for x in base if x["s"]=="diff"][:1])[:170])); continue
        seen={};
        for x in ok: seen.setdefault(json.dumps(x["a"]),x)
        ok=list(seen.values()); n0=sum(x["s"]=="ok" for x in base)
        # разнообразие: сначала разные ответы
        byans=collections.OrderedDict()
        for x in ok: byans.setdefault(json.dumps(x["e"]),[]).append(x)
        pick=[]
        while len(pick)<NEED and any(byans.values()):
            for v in list(byans.values()):
                if v and len(pick)<NEED: pick.append(v.pop(0))
        if len(pick)<5: log.append((i,sig,f"мало тестов: {len(pick)}, расхождений {len(dis)}")); continue
        if len({json.dumps(x["e"]) for x in pick})<2: log.append((i,sig,"ответ всегда один")); continue
        if len({type(x["e"]).__name__ for x in pick})>1: log.append((i,sig,"разные типы")); continue
        rows.append({"id":i,"sig":sig,"text":state(text),"tests":[[x["a"],x["e"]] for x in pick],"dis":len(dis),"n":len(ok)})
        if dis: log.append((i,sig,f"ок, но {len(dis)} расхождений из {len(ok)+len(dis)}: "+str((dis[0]["a"],dis[0]["m"],dis[0]["r"]))[:150]))
    json.dump(rows,open(OUT,"w"),ensure_ascii=False)
    print(len(P),"написано →",len(rows),"с тестами")
    for l in log:
        if "ок, но" not in str(l[2]) or "-v" in sys.argv: print(*l)
main()
