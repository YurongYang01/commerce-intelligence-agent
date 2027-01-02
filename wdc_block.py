"""Independent catalog blocking experiment (A -> B), no paid/model calls.
Only allow-listed offer attributes enter retrieval; labels stay in evaluator.
"""
import argparse, collections, csv, hashlib, json, math, pathlib, platform, re, time, unicodedata, zipfile
import numpy as np
K=(5,14,50)
DEPTH=100
SEED=20270102
FIELDS=("brand","title","description","price","pricecurrency")
def read_csv(z,name):
    files=[n for n in z.namelist() if pathlib.PurePosixPath(n).name==name]
    if len(files)!=1: raise ValueError(f"Expected one {name}")
    import io
    with z.open(files[0]) as f: return list(csv.DictReader(io.TextIOWrapper(f,encoding="utf-8-sig")))
def text_of(row):
    return " ".join(unicodedata.normalize("NFKC",row.get(k) or "").casefold() for k in FIELDS)
def tokenize(text,kind):
    if kind=="word": return text.split()
    if kind=="char":
        words=re.findall(r"[^\W_]+",text,flags=re.UNICODE)
        return [w[i:i+3] for word in words for w in ["^"+word+"$"] for i in range(len(w)-2)]
    raise ValueError(kind)
class BM25:
    def __init__(self,docs,kind):
        start=time.perf_counter()
        self.kind=kind; self.n=len(docs)
        counts=[collections.Counter(tokenize(t,kind)) for t in docs]
        lens=np.array([sum(c.values()) for c in counts],dtype=np.float32)
        avg=max(1.,float(lens.mean()))
        norm=1.2*(.25+.75*lens/avg)
        postings=collections.defaultdict(list)
        for i,c in enumerate(counts):
            for term,tf in c.items(): postings[term].append((i,tf))
        self.post={}
        for term,entries in postings.items():
            ix=np.fromiter((e[0] for e in entries),np.int32)
            tf=np.fromiter((e[1] for e in entries),np.float32)
            idf=math.log1p((self.n-len(ix)+.5)/(len(ix)+.5))
            self.post[term]=(ix,(idf*tf*2.2/(tf+norm[ix])).astype(np.float32))
        self.build_s=time.perf_counter()-start
    def tokens(self,text): return tuple(sorted(set(tokenize(text,self.kind))))
    def estimate(self,terms): return sum(len(self.post[t][0]) for t in terms if t in self.post)
    def rank(self,terms):
        scores=np.zeros(self.n,np.float32); touches=matched=0
        for term in terms:
            p=self.post.get(term)
            if p is not None:
                ix,w=p; scores[ix]+=w; touches+=len(ix); matched+=1
        # sort even zero scores; deterministic catalog order breaks ties
        order=np.argsort(-scores,kind="stable")[:min(DEPTH,self.n)]
        s=scores[order]
        margin=float((s[0]-s[1])/max(1e-8,s[0])) if len(s)>1 else 1.
        coverage=matched/max(1,len(terms))
        # low margin, low term coverage, sparse evidence are uncertainty cues
        return order, touches, (margin,coverage,float(s[0]),int(np.count_nonzero(s)))
def rrf(a,b):
    vals=collections.defaultdict(float)
    for arr in (a,b):
        for i,j in enumerate(arr): vals[int(j)]+=1/(60+i+1)
    return np.array(sorted(vals,key=lambda j:(-vals[j],j))[:DEPTH],dtype=np.int32)
def ids(rows):
    return {r["ltable_id"] for r in rows},{r["rtable_id"] for r in rows}
def pairs(rows,label):
    return {(r["ltable_id"],r["rtable_id"]) for r in rows if int(r["label"])==label}
def digest(s): return hashlib.sha256(s.encode()).hexdigest()
def choose_order(features,query_ids,method,kind):
    if method=="random": return sorted(range(len(query_ids)),key=lambda j:digest(str(SEED)+":"+query_ids[j]))
    if method=="margin": return sorted(range(len(query_ids)),key=lambda j:(features[j][0],query_ids[j]))
    if method=="manager":
        # rank-normalized margin, weak lexical evidence, absence of matching terms.
        # Heuristic manager is a bounded scheduler, not an LLM.
        return sorted(range(len(query_ids)),key=lambda j:(
            .55*features[j][0]+.30*features[j][1]+.15*min(features[j][2]/20,1),query_ids[j]))
    raise ValueError(method)
def retrieve(qids, qtext, indexes, base, method, fraction=.25, mode="calls"):
    begin=time.perf_counter()
    out=[]; features=[]; touches=0
    b=indexes[base]; alt="char" if base=="word" else "word"; a=indexes[alt]
    for s in qtext:
        ranked,w,feat=b.rank(b.tokens(s));out.append(ranked);touches+=w;features.append(feat)
    base_touches=touches; alt_calls=0; alt_touches=0; eligible_work=None
    if method=="fused":
        for j,s in enumerate(qtext):
            rr,w,_=a.rank(a.tokens(s));out[j]=rrf(out[j],rr);alt_calls+=1;alt_touches+=w
    elif method!="single":
        max_calls=math.floor(len(qids)*fraction)
        # For a work cap, tokenize every query and count postings without scoring;
        # this overhead is included in the measured runtime.
        terms=None; costs=None
        if mode=="work":
            terms=[a.tokens(t) for t in qtext]
            costs=[a.estimate(x) for x in terms];eligible_work=sum(costs)
            cap=math.floor(eligible_work*fraction)
        for j in choose_order(features,qids,method,base):
            if alt_calls>=max_calls: break
            if costs is not None and alt_touches+costs[j]>cap: continue
            rr,w,_=a.rank(terms[j] if terms is not None else a.tokens(qtext[j]))
            out[j]=rrf(out[j],rr);alt_calls+=1;alt_touches+=w
    return out,{"queries":len(qids),"ranking_calls":len(qids)+alt_calls,"alt_calls":alt_calls,
        "base_postings":base_touches,"alt_postings":alt_touches,"postings":base_touches+alt_touches,
        "score_slots":(len(qids)+alt_calls)*b.n,"ranking_wall_s":time.perf_counter()-begin,
        "possible_alt_postings":eligible_work,"index_build_s":b.build_s+(a.build_s if method!="single" else 0)}
def evaluate(qids, bids, ranked, rows, unseen, seed=SEED):
    pos=pairs(rows,1); neg=pairs(rows,0)
    qi={id:i for i,id in enumerate(qids)}; bi={id:i for i,id in enumerate(bids)}
    # Include missing positives in the denominator (not silently discarded).
    groups=collections.defaultdict(list)
    ranks={}
    for l,r in sorted(pos|neg):
        if l in qi and r in bi:
            arr=ranked[qi[l]]
            hit=np.flatnonzero(arr==bi[r]);ranks[l,r]=int(hit[0])+1 if len(hit) else DEPTH+1
        else:ranks[l,r]=DEPTH+1
    result={}
    for k in K:
        found={p for p in pos if ranks[p]<=k}; selected_neg=sum(ranks[p]<=k for p in neg)
        for l,r in sorted(pos): groups[l].append((l,r) in found)
        rng=np.random.default_rng(seed); vals=np.array([sum(v) for v in groups.values()]); sizes=np.array([len(v) for v in groups.values()])
        if len(vals):
            sample=rng.integers(0,len(vals),(1500,len(vals))); boots=vals[sample].sum(1)/sizes[sample].sum(1)
            ci=np.quantile(boots,[.025,.975]).tolist()
        else:ci=None
        groups.clear()
        us={p for p in pos if p[0] in unseen[0] and p[1] in unseen[1]}
        result[str(k)]={"positive_hits":len(found),"positive_total":len(pos),"recall":len(found)/len(pos) if pos else None,
            "missing_positive_offers":sum(l not in qi or r not in bi for l,r in pos),
            "unseen_hits":len(found&us),"unseen_total":len(us),
            "labeled_negative_hits":int(selected_neg),"labeled_pair_precision":len(found)/(len(found)+selected_neg) if len(found)+selected_neg else None,
            "candidates":sum(min(k,len(row)) for row in ranked),"cluster_bootstrap_ci":ci}
    return result
def price_admissible(a,b,identity):
    """Replay contract: same identity is not automatically a comparable price."""
    if identity!="same":return "identity_unverified"
    for k in ("spec","pack","currency","tax","observed_utc","price","stock"):
        if a.get(k) is None or b.get(k) is None:return "missing:"+k
    for k in ("spec","pack","currency","tax"):
        if a[k]!=b[k]:return "incomparable:"+k
    if abs(a["observed_utc"]-b["observed_utc"])>3600:return "stale"
    if min(a["price"],b["price"])<=0:return "invalid_price"
    if a["stock"]!="in_stock" or b["stock"]!="in_stock":return "stock_unavailable"
    return "comparable"
def price_replay():
    a=dict(spec="128GB",pack=1,currency="USD",tax="exclusive",observed_utc=10000,price=50,stock="in_stock")
    fixtures=[("equal",{}, "same","comparable"),("same identity wrong spec",{"spec":"256GB"},"same","incomparable:spec"),
      ("pack",{"pack":2},"same","incomparable:pack"),("currency",{"currency":"AUD"},"same","incomparable:currency"),
      ("tax",{"tax":"inclusive"},"same","incomparable:tax"),("stale",{"observed_utc":20000},"same","stale"),
      ("missing",{"price":None},"same","missing:price"),("unknown stock",{"stock":None},"same","missing:stock"),
      ("out of stock",{"stock":"out_of_stock"},"same","stock_unavailable"),("uncertain",{},"unknown","identity_unverified")]
    result=[{"case":s,"expected":want,"actual":price_admissible(a,a|delta,ident)} for s,delta,ident,want in fixtures]
    assert all(x["expected"]==x["actual"] for x in result)
    return result
def run(archive,outdir,stage):
    path=pathlib.Path(outdir);path.mkdir(parents=True,exist_ok=True)
    archive_sha=hashlib.sha256(pathlib.Path(archive).read_bytes()).hexdigest()
    with zipfile.ZipFile(archive) as z:
        A=read_csv(z,"tableA.csv");B=read_csv(z,"tableB.csv")
        # deterministic IDs only for order and keyed scoring, never retrieval features
        A.sort(key=lambda r:r["id"]);B.sort(key=lambda r:r["id"])
        assert len({r["id"] for r in A})==len(A) and len({r["id"] for r in B})==len(B)
        train=read_csv(z,"train.csv");valid=read_csv(z,"valid.csv")
        # Inspect only test offer IDs when filtering validation. No test labels used until frozen test.
        test=read_csv(z,"test.csv")
    tL,tR=ids(test);trL,trR=ids(train);vL,vR=ids(valid)
    # Exclude validation records if either side appears in test; also keep full overlap audit.
    filtered=[r for r in valid if r["ltable_id"] not in tL and r["rtable_id"] not in tR]
    devpos=pairs(filtered,1)
    assert devpos,"No disjoint validation positives; abort rather than tune on test."
    devL,devR=ids(train+valid)
    unseen=({r["id"] for r in A}-devL,{r["id"] for r in B}-devR)
    audit={"archive_sha256":archive_sha,"table_A":len(A),"table_B":len(B),"dev_pairs":len(valid),
       "filtered_validation_pairs":len(filtered),"filtered_validation_positives":len(devpos),
       "train_test_overlap_left":len(trL&tL),"train_test_overlap_right":len(trR&tR),
       "validation_test_overlap_left":len(vL&tL),"validation_test_overlap_right":len(vR&tR),
       "train_validation_overlap_left":len(trL&vL),"train_validation_overlap_right":len(trR&vR),
       "direction":"A to B","feature_allowlist":list(FIELDS),"benchmark_source":"https://webdatacommons.org/largescaleproductcorpus/wdc-block/",
       "python":platform.python_version(),"numpy":np.__version__,"machine":platform.machine()}
    b_ids=[r["id"] for r in B];b_text=[text_of(r) for r in B]
    indexes={k:BM25(b_text,k) for k in ("word","char")}
    def study(query,rows,configs):
        qids=[r["id"] for r in query];qt=[text_of(r) for r in query]
        results={}
        for name,base,method,mode in configs:
            rank,work=retrieve(qids,qt,indexes,base,method,mode=mode)
            results[name]={"base":base,"method":method,"mode":mode,"work":work,
                           "metrics":evaluate(qids,b_ids,rank,rows,unseen)}
            print(name,work["ranking_calls"],work["postings"],round(work["ranking_wall_s"],3),results[name]["metrics"]["14"]["positive_hits"],flush=True)
        return results
    if stage=="calibrate":
        dquery=[r for r in A if r["id"] in ids(filtered)[0]]
        # Compare all three strong static rankers; calibrate cheaper base only on disjoint validation.
        static=study(dquery,filtered,[("word","word","single","calls"),("char","char","single","calls"),("fused","word","fused","calls")])
        base=max(("word","char"),key=lambda k:(static[k]["metrics"]["14"]["positive_hits"],k=="word"))
        ctl=[("route_"+m,base,m,"calls") for m in ("random","margin","manager")]
        dynamic=study(dquery,filtered,ctl)
        # Predeclare confidence/manager configurations; no test-based method selection.
        frozen={"base":base,"k":list(K),"fraction":.25,"code_sha":hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),"archive_sha256":archive_sha}
        (path/"calibration.json").write_text(json.dumps({"audit":audit,"static":static,"routes":dynamic,"frozen":frozen},indent=2))
        print("Frozen",frozen,flush=True)
    else:
        c=json.loads((path/"calibration.json").read_text());frozen=c["frozen"]
        assert frozen["archive_sha256"]==archive_sha and frozen["code_sha"]==hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
        if (path/"test.json").exists():raise RuntimeError("Test already run; preserve the frozen result")
        base=frozen["base"]
        configs=[("word","word","single","calls"),("char","char","single","calls"),("fused","word","fused","calls")]
        configs += [(m+"_"+mode,base,m,mode) for mode in ("calls","work") for m in ("random","margin","manager")]
        result=study(A,test,configs)
        audit.update(test_pairs=len(test),test_positive_rows=sum(int(r["label"])==1 for r in test),
                     unique_positive_pairs=len(pairs(test,1)),unique_negative_pairs=len(pairs(test,0)))
        (path/"test.json").write_text(json.dumps({"audit":audit,"frozen":frozen,"results":result,"price_replay":price_replay()},indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("archive");p.add_argument("--out",required=True);p.add_argument("--stage",choices=("calibrate","test"),required=True)
    a=p.parse_args();run(a.archive,a.out,a.stage)
