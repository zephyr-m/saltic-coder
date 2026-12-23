"""APPS introductory с вызовом функции → кандидаты: простые типы, свой код, без тем бенча и повторов уже взятого."""
import json,ast,re,collections,glob
exec(open("he_prep.py").read().split("rows=pd")[0])
src=open("prep.py").read(); exec(src[src.index("OKIMP="):src.index("drop=")]); exec("import re\n"+src[src.index("BENCH="):src.index("for i,r in sorted")])
why=collections.Counter(); out=[]; n=0
have=[json.loads(l)["task"] for f in glob.glob("block*.jsonl") for l in open(f)]
for f in ("train","test"):
    for l in open(d("codeparrot/apps",f+".jsonl",repo_type="dataset")):
        r=json.loads(l); 
        if r["difficulty"]!="introductory": continue
        n+=1
        try: io=json.loads(r["input_output"]); fn=io["fn_name"]; sols=json.loads(r["solutions"])
        except Exception: why["нет вызова функции"]+=1; continue
        T=[]
        for a,e in zip(io["inputs"],io["outputs"]):
            e=e[0] if isinstance(e,list) and len(e)==1 else e
            if isinstance(a,list) and not any(bad(x) for x in a) and not bad(e): T.append((fn,a,e))
        ty=collections.Counter(json.dumps([[cls(x) for x in a],cls(e)]) for _,a,e in T)
        if not ty: why["типы и спецсимволы"]+=1; continue
        t0=ty.most_common(1)[0][0]
        if "other" in t0 or "|" in t0 or t0.count("list[list")>1: why["смешанные типы"]+=1; continue
        T=[t for t in T if json.dumps([[cls(x) for x in t[1]],cls(t[2])])==t0]
        if len(T)<3 or len({json.dumps(t[2]) for t in T})<2: why["мало тестов"]+=1; continue
        code=None
        for s in sorted(sols,key=len):
            try: tr=ast.parse(s)
            except Exception: continue
            imps={a.name.split(".")[0] for x in ast.walk(tr) if isinstance(x,ast.Import) for a in x.names}|{(x.module or "").split(".")[0] for x in ast.walk(tr) if isinstance(x,ast.ImportFrom)}
            nm={x.id for x in ast.walk(tr) if isinstance(x,ast.Name)}
            if imps-OKIMP or nm&BAN or any(isinstance(x,ast.Attribute) and x.attr.startswith("__") for x in ast.walk(tr)): continue
            if fn in {x.name for x in ast.walk(tr) if isinstance(x,ast.FunctionDef)}|{t.id for x in tr.body if isinstance(x,ast.Assign) for t in x.targets if isinstance(t,ast.Name)} : code=s; break
        if not code: why["нет чистого решения"]+=1; continue
        if BENCH.search(fn+" "+r["question"][:400]): why["тема бенча"]+=1; continue
        q=re.sub(r"\s+"," ",re.sub(r"```.*?```"," ",r["question"],flags=re.S)); q=re.sub(r"[#*`_]+","",q)
        out.append({"id":20000+(r["id"] if f=="train" else 5000+r["id"]),"name":fn,"text":q,"tests":T[:12],"code":code,"len":len(q)})
print(n,"→",len(out),dict(why))
out.sort(key=lambda r:r["len"]); json.dump(out,open("apps/cand.json","w"),ensure_ascii=False)
print([sum(r["len"]<k for r in out) for k in (200,300,400,500,700,1000,2000)])
