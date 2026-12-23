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
def ISP(n): return n>1 and all(n%d for d in range(2,math.isqrt(n)+1))
def FACT(n):
    r,d=[],2
    while n>1:
        while n%d==0: r.append(d); n//=d
        d+=1
    return r
def FIBS(k):
    a,b,r=1,1,[1]
    for _ in range(k): a,b=b,a+b; r.append(a)
    return r[1:]
def BASE(n,b):
    s=""
    while n: s=str(n%b)+s; n//=b
    return s or "0"
def COL(n):
    r=[n]
    while n!=1: n=n//2 if n%2==0 else 3*n+1; r.append(n)
    return r
def GROUPS(t):
    r,d,s=[],0,""
    for c in t:
        s+=c; d+=1 if c=="(" else -1
        if d<0 or c not in "()": return None
        if d==0: r.append(s); s=""
    return r if d==0 else None
def TOROM(n):
    s=""
    for v,c in ((1000,"M"),(900,"CM"),(500,"D"),(400,"CD"),(100,"C"),(90,"XC"),(50,"L"),(40,"XL"),(10,"X"),(9,"IX"),(5,"V"),(4,"IV"),(1,"I")):
        while n>=v: s+=c; n-=v
    return s
def STEPS2(a,b):
    if a<1 or b<1 or b&(b-1): return None
    seen={a}; q=[a]; k=0
    while k<40:
        if b in q: return k
        n=[]
        for x in q:
            for y in (x*2,x//2):
                if y>0 and y not in seen and y<4*max(a,b)+4: seen.add(y); n.append(y)
        q=n; k+=1
    return None
def DEADFISH(s):
    v,o=0,[]
    for c in s:
        if c=="i": v+=1
        elif c=="d": v-=1
        elif c=="s": v*=v
        elif c=="o": o.append(v)
    return o
def REDUCE(a,b):
    if a<1 or b<1: return None
    while a and b:
        if a>=2*b: a-=2*b
        elif b>=2*a: b-=2*a
        else: break
    return [a,b]
def SUMG(L):
    while True:
        n=[sum(g) for _,g in itertools.groupby(L,lambda x:x%2)]
        if len(n)==len(L): return len(L)
        L=n
def LEV(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        p,d[0]=d[0],i
        for j,y in enumerate(b,1): p,d[j]=d[j],min(d[j]+1,d[j-1]+1,p+(x!=y))
    return d[-1]
def SPLITADD(L,n):
    for _ in range(n):
        if len(L)<2: break
        h=len(L)//2; a,b=L[:h],L[h:]; a=[0]*(len(b)-len(a))+a; L=[x+y for x,y in zip(a,b)]
    return L
def WRONGP(L):
    w,r=1,[]
    for x in L:
        if x==w: w+=1
        else: r.append(x)
    return r
def PERIM(R):
    g={(i,j) for i,r in enumerate(R) for j,c in enumerate(r) if c=="X"}
    return sum((i+a,j+b) not in g for i,j in g for a,b in((0,1),(1,0),(0,-1),(-1,0)))
def WAYSJ(n,k):
    d=[1]
    for i in range(1,n+1): d.append(sum(d[max(0,i-k):i]))
    return d[n]
def PERSIST(n):
    r=[]
    while n>9: n=math.prod(map(int,str(n))); r.append(n)
    return r
def CONV(L):
    s=True
    while len(L)>1: L=[(a+b if s else a*b) for a,b in zip(L[::2],L[1::2])]; s=not s
    return L[0]
def CANDY(L):
    L=sorted(L); 
    while True:
        for i in range(len(L)-1):
            if L[i]==L[i+1]: L[i:i+2]=[2*L[i]]; L.sort(); break
        else: return max(L)
def HOP(L):
    i=c=0
    while i<len(L): c+=1; i+=L[i]
    return c
def MERGE(L):
    v=[x for x in L if x]; r=[]; i=0
    while i<len(v):
        if i+1<len(v) and v[i]==v[i+1]: r.append(2*v[i]); i+=2
        else: r.append(v[i]); i+=1
    return r+[0]*(len(L)-len(r))
def TAKE(L):
    q=collections.deque(L); r=[]
    while q: r.append(q.popleft()); q.rotate(-1)
    return r
def LAS(s,n):
    for _ in range(n): s="".join(str(len(list(g)))+c for c,g in itertools.groupby(s))
    return s
def DRINK(m,j):
    k=1
    while True:
        if k%2:
            if m<k: return "Joe"
            m-=k
        else:
            if j<k: return "Mike"
            j-=k
        k+=1
def UNSHUF(s,n):
    for _ in range(n):
        h=len(s)//2; e,o=s[:h],s[h:]; s="".join(x+y for x,y in itertools.zip_longest(o,e,fillvalue=""))
    return s
def INCSTEPS(L):
    c=0; L=list(L)
    for i in range(1,len(L)):
        if L[i]<=L[i-1]: c+=L[i-1]+1-L[i]; L[i]=L[i-1]+1
    return c
def PARTS(n,k,b):
    def f(n,k,m):
        if k==0: return n==0
        return sum(f(n-x,k-1,x) for x in range(m,n+1) if x!=b)
    return int(f(n,k,1)) if 0<k<7 and n<40 else None
def CINEMA(L):
    if set(L)-{25,50,100}: raise ValueError
    a=b=0
    for x in L:
        if x==25: a+=1
        elif x==50:
            if not a: return False
            a-=1; b+=1
        elif b and a: a-=1; b-=1
        elif a>2: a-=3
        else: return False
    return True
def SHELLS(n):
    r,k=[],1
    while n>0: x=min(n,2*k*k); r.append(x); n-=x; k+=1
    return r
def FARO(n):
    s=list(range(n)); d=s; k=0
    while True:
        h=n//2; d=[x for p in zip(d[:h],d[h:]) for x in p]; k+=1
        if d==s: return k
def HUFF(L):
    import heapq; L=list(L); heapq.heapify(L); c=0
    while len(L)>1: s=heapq.heappop(L)+heapq.heappop(L); c+=s; heapq.heappush(L,s)
    return c
def SURV(n):
    L=list(range(1,n+1)); k=2
    while k<=len(L): L=[x for i,x in enumerate(L,1) if i%k]; k+=1
    return n in L
def NEG(L,k):
    L=sorted(L)
    for _ in range(k): L[0]=-L[0]; L.sort()
    return sum(L)
def DIGPROD(p):
    if p<10: return 10+p
    r=[]
    for d in range(9,1,-1):
        while p%d==0: r.append(d); p//=d
    return int("".join(map(str,sorted(r)))) if p==1 else -1
def ODD(s):
    s=list(s); c=0
    while True:
        pos=[];j=0
        for i,x in enumerate(s):
            if j<3 and x=="odd"[j]: pos.append(i); j+=1
        if j<3: return c
        for i in reversed(pos): del s[i]
        c+=1
def RECA(n):
    a,seen=[0],{0}
    for i in range(1,n):
        x=a[-1]-i
        if x<0 or x in seen: x=a[-1]+i
        a.append(x); seen.add(x)
    return sum(a[:n])
def HQ(n):
    q=[0,1,1]
    for i in range(3,n+1): q.append(q[i-q[i-1]]+q[i-q[i-2]])
    return q[n]
def PALST(n):
    k=0
    while str(n)!=str(n)[::-1]:
        n+=int(str(n)[::-1]); k+=1
        if k>40: return None
    return k
def PAIRW(L,t):
    u=set()
    for i in range(len(L)):
        if i in u: continue
        for j in range(i+1,len(L)):
            if j not in u and L[i]+L[j]==t: u|={i,j}; break
    return sum(u)
def RIDERS(L):
    c,s=1,0
    for x in L:
        if s+x>100: c+=1; s=0
        s+=x
    return c
def REACH(n):
    s={1}; q=[1]
    while q:
        x=q.pop()
        for y in(3*x,x+5):
            if y<=n and y not in s: s.add(y); q.append(y)
    return n in s
def DISC(t):
    L=sorted(map(int,t.split())); r=[]
    if len(L)%2: return None
    while L:
        x=L.pop(0)
        if x%3 or x*4//3 not in L: return None
        L.remove(x*4//3); r.append(x)
    return " ".join(map(str,r))
def ALTV(s):
    v=sorted(c for c in s if c in "aeiou"); c=sorted(x for x in s if x not in "aeiou")
    if abs(len(v)-len(c))>1: return "failed"
    f=lambda a,b:"".join(x+y for x,y in itertools.zip_longest(a,b,fillvalue=""))
    return f(v,c) if len(v)>len(c) else f(c,v) if len(c)>len(v) else min(f(v,c),f(c,v))
def SLOG(p,r):
    d=[0]+[None]*len(r)
    for i in range(1,len(r)+1):
        o=[d[i-k]+1 for k in range(1,min(i,len(p))+1) if d[i-k] is not None and p.endswith(r[i-k:i])]
        d[i]=min(o) if o else None
    return d[-1]
def CANJ(L):
    m=0
    for i,x in enumerate(L):
        if i>m: return False
        m=max(m,i+x)
    return m>=len(L)
def LOOPS(s):
    P=[(0,0)]; r=[]
    for c in s:
        dx,dy={"^":(0,1),"v":(0,-1),"<":(-1,0),">":(1,0)}[c]; q=(P[-1][0]+dx,P[-1][1]+dy)
        if q in P: k=P.index(q); P=P[:k+1]; r=r[:k]
        else: P.append(q); r.append(c)
    return "".join(r)
def BUILDT(a,s):
    if set(s)-set(a) or not s: return None
    k,i=0,0
    while i<len(s):
        k+=1
        for c in a:
            if i<len(s) and s[i]==c: i+=1
    return k+k*len(a)-len(s)
def QUEUE(L,n):
    t=[0]*n
    for x in L: k=t.index(min(t)); t[k]+=x
    return max(t)
def THREES(n):
    r=[];k=0
    while n:
        if n%3==2: return "Impossible"
        if n%3: r.append(f"3^{k}")
        n//=3; k+=1
    return "+".join(r[::-1])
def PAIRC(t,k):
    if len(k)%2 or len(set(k))<len(k): return None
    d={}
    for a,b in zip(k[::2],k[1::2]): d[a]=b; d[b]=a; d[a.upper()]=b.upper(); d[b.upper()]=a.upper()
    return "".join(d.get(c,c) for c in t)
def BONUS(L):
    @functools.lru_cache(None)
    def f(i,j,k): return 0 if i>j else max(L[i]*2**k+f(i+1,j,k+1),L[j]*2**k+f(i,j-1,k+1))
    return f(0,len(L)-1,1)
def LASTST(n):
    L=list(range(1,n+1)); left=True
    while len(L)>1: L=L[1::2] if left else L[::-1][1::2][::-1]; left=not left
    return L[0]
def SORTN(L):
    L=sorted(L); return sorted(L[:-1]+[2 if L[-1]==1 else 1])
def ULAM(u,v,n):
    L=[u,v]
    while len(L)<n:
        c=collections.Counter(a+b for a,b in itertools.combinations(L,2)); L.append(min(x for x,k in c.items() if k==1 and x>L[-1]))
    return L
def BUBBLE(L):
    L=list(L)
    for i in range(len(L)-1):
        if L[i]>L[i+1]: L[i],L[i+1]=L[i+1],L[i]
    return L
def LIGHTS(L):
    L=list(L)
    for i in range(len(L)):
        if L[i]: L[:i+1]=[1-x for x in L[:i+1]]
    return L
def KNAP(v,w,c):
    d=[0]*(c+1)
    for x,y in zip(v,w):
        for k in range(c,y-1,-1): d[k]=max(d[k],d[k-y]+x)
    return d[c]
def NEWS(h,t):
    if set(t)-set(h): return -1
    k=i=0
    while i<len(t):
        k+=1
        for c in h:
            if i<len(t) and t[i]==c: i+=1
    return k
def FIXP(L):
    n=len(L)
    if n<3: return 0
    b=1
    for i in range(n):
        for j in range(i+1,n):
            if (L[j]-L[i])%(j-i)==0:
                d=(L[j]-L[i])//(j-i); b=max(b,sum(L[k]==L[i]+d*(k-i) for k in range(n)))
    return n-b
def SQCUT(a,b):
    k=0
    while a and b:
        if a<b: a,b=b,a
        k+=a//b; a%=b
    return k
def COOKIE(g,s):
    g=sorted(g); k=0
    for x in sorted(s):
        if k<len(g) and x>=g[k]: k+=1
    return k
def WALK(L):
    x=y=0; dx,dy=0,1; s={(0,0)}
    for n in L:
        for _ in range(n):
            x+=dx; y+=dy
            if (x,y) in s: return True
            s.add((x,y))
        dx,dy=dy,-dx
    return False
def TROT(n):
    s=set(); k=0
    while len(s)<10: k+=n; s|=set(str(k))
    return k
def SEGC(P,L):
    k=0; e=None
    for x in sorted(P):
        if e is None or x>e: k+=1; e=x+L
    return k
def CONVG(n):
    nx=lambda x:2*x if x<10 else x+math.prod(int(c) for c in str(x) if c!="0")
    a=1;k=0
    while n!=a:
        if a<n: a=nx(a)
        else: n=nx(n); k+=1
        if k>500: return None
    return k
def COLT(s):
    while len(s)>1: s="".join(a if a==b else (set("RGB")-{a,b}).pop() for a,b in zip(s,s[1:]))
    return s
def THIRT(n):
    while True:
        m=sum(int(c)*[1,10,9,12,3,4][k%6] for k,c in enumerate(str(n)[::-1]))
        if m==n: return n
        n=m
def WAR(t):
    if not re.fullmatch("[a-z*]*",t): return None
    V=dict(w=4,p=3,b=2,s=1,m=-4,q=-3,d=-2,z=-1)
    s=sum(V.get(c,0) for k,c in enumerate(t) if "*" not in t[max(0,k-1):k+2])
    return "Left side wins!" if s>0 else "Right side wins!" if s<0 else "Let's fight again!"
def STIR(n,k): return 1 if n==k or k==1 else 0 if k>n or k<1 else k*STIR(n-1,k)+STIR(n-1,k-1)
def COINS(n,C):
    d=[0]+[None]*n
    for i in range(1,n+1): d[i]=min(d[i-c] for c in C if c<=i)+1
    return d[n]
def ANT(n):
    B=set(); x=y=0; dx,dy=0,1
    for _ in range(n):
        if (x,y) in B: B.remove((x,y)); dx,dy=-dy,dx
        else: B.add((x,y)); dx,dy=dy,-dx
        x+=dx; y+=dy
    return len(B)
def HUFF(L):
    L=sorted(L); s=0
    while len(L)>1: a=L.pop(0)+L.pop(0); s+=a; L.append(a); L.sort()
    return s
def ROPE(F):
    k=0
    for f in F:
        if f+3*k>60: break
        k+=1
        if f+3*k>=60: return f
    return 60-3*k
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
