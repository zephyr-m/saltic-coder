import sys,json,copy,math,re,itertools,collections,functools,io,signal,resource
resource.setrlimit(resource.RLIMIT_AS,(1<<30,1<<30)); sys.setrecursionlimit(5000)
J=json.loads(sys.stdin.read()); real=sys.stdout; sys.stdout=io.StringIO()
def LCS(a,b):
    d=[[0]*(len(b)+1) for _ in range(len(a)+1)]
    for i in range(len(a)):
        for j in range(len(b)): d[i+1][j+1]=d[i][j]+1 if a[i]==b[j] else max(d[i][j+1],d[i+1][j])
    return d[-1][-1]
def subs(L): return (c for k in range(1,len(L)+1) for c in itertools.combinations(L,k)) if len(L)<14 else None
def best(L,ok,f): 
    s=subs(L); return None if s is None else max(f(c) for c in s if ok(c))
inc=lambda c:all(a<b for a,b in zip(c,c[1:]))
mount=lambda c:any(inc(c[:k+1]) and inc(c[k:][::-1]) for k in range(len(c)))
def BIT(L): return best(L,mount,sum)
def BITL(L): return best(L,mount,len)
def INCS(L): return best(L,inc,sum)
def INCL(L): return best(L,inc,len)
def FENCE(p,c):
    if c**p>200000: return None
    return sum(all(not(s[i]==s[i+1]==s[i+2]) for i in range(p-2)) for s in itertools.product(range(c),repeat=p))
def SQ(n):
    d=[0]+[min(0+99,99)]*n
    for k in range(1,n+1): d[k]=1+min(d[k-q*q] for q in range(1,math.isqrt(k)+1))
    return d[n]
@functools.lru_cache(None)
def BRK(n): return n if n<2 else max(n,BRK(n//2)+BRK(n//3)+BRK(n//4))
def TRADE(p,k):
    @functools.lru_cache(None)
    def f(i,h,k): 
        if i==len(p): return 0
        r=f(i+1,h,k)
        if h: r=max(r,p[i]+f(i+1,0,k-1))
        elif k: r=max(r,-p[i]+f(i+1,1,k))
        return r
    return f(0,0,k)
def SUB(L,t): 
    s={0}
    for x in L: s|={x+y for y in s}
    return t in s if t>0 else None
def PF(n):
    s,d=0,2
    if n<2: return None
    while n>1:
        while n%d==0: s+=d; n//=d
        d+=1
    return s
def COINS(c,t):
    if min(c)<1 or t<1: return None
    d=[0]+[10**9]*t
    for k in range(1,t+1): d[k]=min([d[k-x]+1 for x in c if x<=k],default=10**9)
    return d[t] if d[t]<10**9 else None
def WAYS(c,t):
    if min(c)<1 or len(set(c))<len(c) or t<1: return None
    d=[1]+[0]*t
    for x in c:
        for k in range(x,t+1): d[k]+=d[k-x]
    return d[t]
def PAIRK(L,k):
    if len(L)>10: return None
    def f(r):
        if len(r)<2: return 0
        return max([f(r[1:])]+[r[0]+r[j]+f(r[1:j]+r[j+1:]) for j in range(1,len(r)) if abs(r[0]-r[j])<k])
    return f(tuple(L))
def LUDIC(n):
    r,L=[1],list(range(2,n+1))
    while L: r.append(L[0]); k=L[0]; L=[x for i,x in enumerate(L) if i%k]
    return r
def BELL(n):
    @functools.lru_cache(None)
    def S(n,k): return 1 if n==k==0 else 0 if n==0 or k==0 else k*S(n-1,k)+S(n-1,k-1)
    return sum(S(n,k) for k in range(n+1)) if n<20 else None
def DIVG(L): return best(L,lambda c:all(a%b==0 or b%a==0 for a,b in itertools.combinations(c,2)),len) if min(L)>0 else None
def NO3(L): 
    if len(L)>14: return None
    return max(sum(x for i,x in enumerate(L) if m>>i&1) for m in range(1<<len(L)) if not m&(m>>1)&(m>>2))
def NO2(L): 
    if len(L)>14: return None
    return max(sum(x for i,x in enumerate(L) if m>>i&1) for m in range(1<<len(L)) if not m&(m>>1))
def JUMPS(L):
    d=[0]+[99]*(len(L)-1)
    for i in range(len(L)):
        for j in range(i+1,min(len(L),i+L[i]+1)): d[j]=min(d[j],d[i]+1)
    return d[-1] if d[-1]<99 and len(L)>1 else None
def REN(n,k): return sum(sum(a==i for i,a in enumerate(p))==k for p in itertools.permutations(range(n)))
def DEL(a,b): return 1 if a==0 or b==0 else sum(math.comb(a,k)*math.comb(b,k)*2**k for k in range(min(a,b)+1))
def FIBT(n):
    a,b=1,1
    if n<1: return None
    for _ in range(n-1): a,b=b,a+b
    return a
def ROM(t):
    if not re.fullmatch("M{0,4}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})",t) or not t: return None
    v=dict(I=1,V=5,X=10,L=50,C=100,D=500,M=1000); s=[v[c] for c in t]
    return sum(-a if a<b else a for a,b in zip(s,s[1:]+[0]))
class TO(Exception): pass
def al(*_): raise TO()
signal.signal(signal.SIGALRM,al)
def norm(x): return [norm(y) for y in x] if isinstance(x,(list,tuple)) else x
ref={}
try:
    exec(J["code"],ref); mine=eval("lambda "+",".join(J["params"])+":"+J["expr"],globals()); conv=eval("lambda r:"+J["conv"],globals()) if J["conv"] else (lambda r:r)
except Exception as e: out="ошибка в тексте: "+repr(e)[:120]
else:
    out=[]
    # MBPP ждёт кортежи там, где в тестах кортежи: пробуем список, при ошибке — кортеж
    tup=lambda x:tuple(x) if isinstance(x,list) else x
    for a in J["cases"]:
        m=[a[k] for k in J["idx"]] if J["idx"] else a
        rec={"a":m,"s":"skip"}
        try:
            signal.setitimer(signal.ITIMER_REAL,.6)
            y=norm(mine(*copy.deepcopy(m)))
            if y is not None:
                R=[]
                for f in (lambda x:x,tup):
                    try: R.append(norm(conv(ref[J["name"]](*[f(z) for z in copy.deepcopy(a)]))))
                    except TO: raise
                    except Exception: pass
                rs=[int(r) if isinstance(r,float) and r==int(r) else r for r in R]
                if rs:
                    hit=[r for r in rs if r==y and isinstance(r,bool)==isinstance(y,bool) or (isinstance(y,bool) and r==y)]
                    rec.update(s="ok",e=y) if hit else rec.update(s="diff",m=y,r=str(rs[0])[:80])
        except TO: pass
        except Exception as e: rec["x"]=repr(e)[:60]
        finally: signal.setitimer(signal.ITIMER_REAL,0)
        out.append(rec)
sys.stdout=real; print(json.dumps(out,ensure_ascii=False))
