import json,re,fin,inspect,collections
src=open("own.py").read(); W={}
for f in("w1","w2","w3","w4","w5","w6","w7"):
    for l in open(f+".txt"):
        i,s,x,rest=l.rstrip("\n").split("|",3); W[int(i)]=rest.split("|",1)[1]
helper={m[1]:len(m[0]) for m in re.finditer(r"^def (\w+)\(.*?(?=^def |^class |\Z)",open("worker.py").read(),re.S|re.M)}
def size(r):
    if r["id"]>=30001: i=src.index('t("'+r["sig"]); return len(src[i:src.index("\n",i)])-len(r["task"])
    e=W[r["id"]]; return len(e)+sum(helper.get(w,0) for w in set(re.findall(r"\b[A-Z]{3,}\w*",e)))
S={3:("mbpp","MBPP (Google Research, CC BY 4.0), условие переписано"),4:("humaneval","HumanEval (OpenAI, MIT), условие переписано"),5:("apps","APPS (Hendrycks и др., MIT), условие переписано"),6:("own","своя")}
R=json.load(open("final.json")); G=collections.defaultdict(list)
for r in R: G[3 if r["id"]<10000 else 4 if r["id"]<20000 else 5 if r["id"]<30000 else 6].append(r)
D="/home/claude/sc-move/saltic_coder/practice/"; n=0
for b,rs in sorted(G.items()):
    rs.sort(key=size)
    with open(f"{D}block{b}.jsonl","w") as f:
        for k,r in enumerate(rs):
            p,s=S[b]; num=r["id"]-{3:0,4:10000,5:20000,6:30000}[b]
            f.write(json.dumps({"id":f"{p}-{num}","source":s,"block":b,"step":k*4//len(rs)+1,"signature":r["sig"],"task":r.get("task") or r["text"],"tests":[{"args":[fin.lit(x) for x in a],"expected":fin.out(e)} for a,e in r["tests"]]},ensure_ascii=False)+"\n")
    print(b,len(rs)); n+=len(rs)
print("всего с пробными",n+40)
