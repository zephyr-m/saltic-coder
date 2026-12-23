import json,tempfile,sys,re,collections
from concurrent.futures import ThreadPoolExecutor
sys.argv=["x"]
from block2 import bench,C,HOME
def lit(v): return ("yes" if v else "no") if isinstance(v,bool) else str(v) if isinstance(v,int) else f'"{v}"' if isinstance(v,str) else "["+", ".join(map(lit,v))+"]"
def out(v): return v if isinstance(v,str) else lit(v)
EXAM={320,352,586,517,514,901,818,406,685,378,960,723}; DUP={302,576,271,549,634,655,770}
B=[r for r in json.load(open("built.json")) if r["id"] not in EXAM|DUP]
def harness(sig,tests):
    n=sig.split("(")[0]; L=["","program() {"]
    for i,(a,_) in enumerate(tests): L+=[f"    @r{i} = {n}({', '.join(map(lit,a))})",f'    io.show("{{r{i}}}")']
    return "\n".join(L+["    out none","}",""])
def chk(r):
    e0=r["tests"][0][1]; code=f"use io\n\nskill {r['sig']} {{\n    out {lit(e0)}\n}}\n"
    exp="\n".join(out(e) for _,e in r["tests"])
    with tempfile.TemporaryDirectory() as d: b,p,o=bench.judge(code+harness(r["sig"],r["tests"]),exp,C,d,saltic_home=HOME)
    first=o.split("\n")[0].strip() if b else ""
    return r,b,p,first==bench.normalize(out(e0)).split("\n")[0].strip(),o
if __name__=="__main__":
    print(len(B),"после чистки"); good=[]; errs=collections.Counter()
    with ThreadPoolExecutor(2) as ex:
        for r,b,p,f,o in ex.map(chk,B):
            if b and f and not p: good.append(r)
            else: print("✗",r["id"],r["sig"],"собралось",b,"заглушка прошла",p,"|",o[:170].replace("\n"," / "))
    print("прошли компилятор:",len(good)); json.dump(good,open("good.json","w"),ensure_ascii=False)
