# Judges both top 10s with a judge that errs at random, and counts gate's verdicts
import json,random,subprocess,sys,collections,tempfile,os
G,cand,reps=sys.argv[1],sys.argv[2],int(sys.argv[3])
def rd(p):
    r={}
    for l in open(p):
        a=l.split(); r.setdefault(a[0],{})[a[2]]=float(a[4])
    return r
truth={l.split()[0]:l.split()[2] for l in open("all-qrels.txt")}
b,c=rd("w/serving/all.run"),rd(f"w/{cand}/all.run")
top=lambda r,q:sorted(r.get(q,{}),key=lambda d:(r[q][d],d),reverse=True)[:10]
tb={q:top(b,q) for q in truth}; tc={q:top(c,q) for q in truth}
ids=sorted(truth); d=tempfile.mkdtemp()
n=0;tot=0
for sens,fp in ((1,0),(.8,.05),(.7,.15)):
    cnt=collections.Counter(); rng=random.Random(5)
    for _ in range(reps):
        qs=rng.sample(ids,100); qr={}
        for q in qs:
            pool=dict.fromkeys(tb[q]+tc[q]); tot+=len(pool)
            qr[q]={x:int(rng.random()<(sens if x==truth[q] else fp)) for x in pool}
        n+=1
        for name,o in (("q",qr),("b",{q:{x:10-i for i,x in enumerate(tb[q])} for q in qs}),("c",{q:{x:10-i for i,x in enumerate(tc[q])} for q in qs})): json.dump(o,open(f"{d}/{name}","w"))
        cnt[subprocess.run([G,"-qrels",d+"/q","-baseline",d+"/b","-candidate",d+"/c","-out",d+"/r"],capture_output=True).returncode]+=1
    print(f"{cand:7} finds right {sens}, calls wrong right {fp}: pass {cnt[0]/reps:.0%} cannot tell {cnt[3]/reps:.0%} fail {cnt[2]/reps:.0%} error {cnt[1]}",flush=True)
print(cand,"documents to judge for 100 queries:",round(tot/n))
