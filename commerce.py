"""Read-only commerce intelligence worker tools with a persistent manager."""
from __future__ import annotations
import argparse, datetime as dt, hashlib, json, os, sqlite3, time, urllib.parse, urllib.request, urllib.error
from pathlib import Path
from decimal import Decimal, InvalidOperation
BASE="https://prices.openfoodfacts.org/api/v1/prices"
OFF="https://world.openfoodfacts.org/api/v2/product/"
UA="CommerceIntelligenceResearch/0.1 (read-only bounded prototype)"
def now(): return dt.datetime.now(dt.timezone.utc).isoformat()
def fetch(url, timeout=20):
    req=urllib.request.Request(url,headers={"User-Agent":UA,"Accept":"application/json"})
    with urllib.request.urlopen(req,timeout=timeout) as r:
        if urllib.parse.urlparse(r.url).hostname not in {"prices.openfoodfacts.org","world.openfoodfacts.org"}:
            raise ValueError("unexpected redirect")
        data=r.read(5_000_001)
        if len(data)>5_000_000: raise ValueError("response too large")
    return json.loads(data),hashlib.sha256(data).hexdigest()
def extract(x,source_url,source_sha):
    p=x.get("product") or {}; loc=x.get("location") or {}
    return {"id":x.get("id"),"gtin":x.get("product_code") or p.get("code"),
            "name":p.get("product_name") or x.get("product_name"),"brand":p.get("brands"),
            "quantity":p.get("quantity"),"shop":loc.get("website_url"),"location_type":loc.get("type"),
            "price":x.get("price"),"currency":x.get("currency"),"per":x.get("price_per"),"discounted":x.get("price_is_discounted"),
            "date":x.get("date"),"proof_id":x.get("proof_id"),"duplicate_of":x.get("duplicate_of"),
            "source":source_url,"source_sha256":source_sha,"collected_at":now()}
def validate(x):
    issues=[]
    if not x.get("id") or x.get("location_type")!="ONLINE" or not x.get("shop"): issues.append("missing online offer identity")
    if not x.get("gtin") or not str(x["gtin"]).isdigit(): issues.append("missing barcode")
    if not x.get("name"): issues.append("missing product name")
    try:
        p=Decimal(str(x.get("price")))
        if not p.is_finite() or p<=0: issues.append("invalid price")
    except (InvalidOperation,ValueError): issues.append("invalid price")
    if not x.get("currency") or len(x["currency"])!=3: issues.append("unknown currency")
    if x.get("gtin") and x.get("per"): issues.append("unexpected bulk pricing unit on barcoded product")
    if not x.get("gtin") and not x.get("per"): issues.append("unknown pricing unit")
    try: dt.date.fromisoformat(x.get("date") or "")
    except ValueError: issues.append("invalid observation date")
    if not x.get("proof_id"): issues.append("no source proof reference")
    if x.get("duplicate_of"): issues.append("source marked duplicate")
    return issues
def canonical_groups(rows):
    # Same GTIN + same currency + same price unit; dates remain separate.
    groups={}
    for x in rows:
        if validate(x): continue
        k=(x["gtin"],x["currency"],x.get("per") or "BARCODED_PACKAGE")
        groups.setdefault(k,[]).append(x)
    return [{"gtin":k[0],"currency":k[1],"per":k[2],"observations":sorted(v,key=lambda x:(x["date"],str(x["id"])))} for k,v in groups.items() if len(v)>1]
class Board:
    def __init__(self,path):
        self.db=sqlite3.connect(path)
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS tasks(key TEXT PRIMARY KEY, type TEXT, arg TEXT, status TEXT, attempts INTEGER DEFAULT 0, error TEXT);
        CREATE TABLE IF NOT EXISTS observations(id TEXT PRIMARY KEY,payload TEXT);
        CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY AUTOINCREMENT,at TEXT,kind TEXT,detail TEXT);
        CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT);
        """)
        # Inflight means previous process stopped before atomic commit; safe read-only retry.
        self.db.execute("UPDATE tasks SET status='pending' WHERE status='running'");self.db.commit()
    def event(self,kind,d):
        self.db.execute("INSERT INTO events(at,kind,detail) VALUES(?,?,?)",(now(),kind,json.dumps(d,ensure_ascii=False)))
    def add(self,key,kind,arg=None):
        self.db.execute("INSERT OR IGNORE INTO tasks(key,type,arg,status) VALUES(?,?,?,'pending')",(key,kind,json.dumps(arg)))
    def tasks(self):
        return [{"key":k,"kind":t,"arg":json.loads(a),"status":s,"attempts":n,"error":e} for k,t,a,s,n,e in self.db.execute("SELECT key,type,arg,status,attempts,error FROM tasks ORDER BY key")]
    def rows(self):return [json.loads(x[0]) for x in self.db.execute("SELECT payload FROM observations ORDER BY id")]
    def put(self,x):
        self.db.execute("INSERT INTO observations VALUES (?,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload",(str(x["id"]),json.dumps(x,ensure_ascii=False)))
    def complete(self,key): self.db.execute("UPDATE tasks SET status='done',error=NULL WHERE key=?",(key,))
    def start(self,key):
        self.db.execute("UPDATE tasks SET status='running',attempts=attempts+1 WHERE key=?",(key,));self.db.commit()
    def fail(self,key,error,retry):
        self.db.execute("UPDATE tasks SET status=?,error=? WHERE key=?",("pending" if retry else "failed",str(error)[:250],key))
    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.rows(),sort_keys=True,ensure_ascii=False).encode()).hexdigest()
class Manager:
    """Policy chooses only legal tools. Optional model receives actions, not page text."""
    def __init__(self,board,endpoint=None,model=None,token=None,pages=2,max_enrich=5):
        self.b=board;self.endpoint=endpoint;self.model=model;self.token=token;self.pages=pages;self.max_enrich=max_enrich
    def replan(self):
        b=self.b;ts=b.tasks()
        if not ts:b.add("discover:1","discover",1)
        ts=b.tasks()
        done_pages=[t for t in ts if t["kind"]=="discover" and t["status"]=="done"]
        pending=[t for t in ts if t["status"] in ("pending","running")]
        failed=[t for t in ts if t["status"]=="failed"]
        # Budgeted continuation: seek diversity and missing target records.
        if done_pages and len(done_pages)<self.pages and not any(t["kind"]=="discover" for t in pending+failed):
            rows=b.rows();shops={x.get("shop") for x in rows if x.get("shop")}
            if len(shops)<5 or len(rows)<90:b.add(f"discover:{len(done_pages)+1}","discover",len(done_pages)+1)
        ts=b.tasks()
        if any(t["kind"]=="discover" and t["status"]=="pending" for t in ts):b.db.commit();return
        existing={t["arg"] for t in ts if t["kind"]=="enrich"}
        missing=sorted({x["gtin"] for x in b.rows() if x.get("gtin") and str(x["gtin"]).isdigit() and not x.get("name")})
        for code in [x for x in missing if x not in existing][:max(0,self.max_enrich-len(existing))]:
            b.add("enrich:"+code,"enrich",code)
        ts=b.tasks()
        if any(t["kind"] in ("discover","enrich") and t["status"] in ("pending","running") for t in ts):b.db.commit();return
        if not any(t["kind"]=="verify" for t in ts):b.add("verify","verify")
        if any(t["kind"]=="verify" and t["status"]=="done" for t in b.tasks()):b.add("match","match")
        if any(t["kind"]=="match" and t["status"]=="done" for t in b.tasks()):b.add("report","report")
        b.db.commit()
    def select(self):
        self.replan()
        actions=[t for t in self.b.tasks() if t["status"]=="pending"]
        if not actions:return None
        # Enrichments for separate barcodes are independent. Explicit legal set prevents unsafe arbitrary calls.
        actions=sorted(actions,key=lambda t:({"discover":0,"enrich":1,"verify":2,"match":3,"report":4}[t["kind"]], t["attempts"], t["key"]))
        chosen=actions[0];mode="deterministic"
        if self.endpoint and len(actions)>1:
            # Endpoint is operator supplied; use no credentials unless operator set env var. Never send page content or user data.
            options=[{"index":i,"type":t["kind"],"attempts":t["attempts"],"rows_affected":sum(x.get("gtin")==t["arg"] and not x.get("name") for x in self.b.rows()) if t["kind"]=="enrich" else 0} for i,t in enumerate(actions)]
            payload={"model":self.model,"messages":[{"role":"system","content":"You are a commerce operations manager. Pick one eligible task index. Prioritize the largest rows_affected and prefer fresh work before retrying when tied. Reply only with an integer."},{"role":"user","content":json.dumps(options)}],"temperature":0,"max_tokens":8}
            try:
                headers={"Content-Type":"application/json"}
                if self.token:headers["Authorization"]="Bearer "+self.token
                req=urllib.request.Request(self.endpoint.rstrip("/")+"/chat/completions",data=json.dumps(payload).encode(),headers=headers)
                out=json.load(urllib.request.urlopen(req,timeout=30))
                idx=int(out["choices"][0]["message"]["content"].strip())
                if not 0<=idx<len(actions):raise ValueError("illegal index")
                chosen=actions[idx];mode="llm"
            except Exception as e:
                mode="fallback";self.b.event("planner_fallback",{"error":type(e).__name__})
        self.b.event("manager_decision",{"mode":mode,"eligible":[t["key"] for t in actions],"selected":chosen["key"],"remaining":len(actions)})
        self.b.db.commit();return chosen
class Workers:
    def __init__(self,board,out,offline=None,inject=False):self.b=board;self.out=Path(out);self.offline=offline;self.inject=inject
    def run(self,t):
        b=self.b;kind=t["kind"];arg=t["arg"]
        if self.inject and t["key"]=="discover:1" and t["attempts"]==0:raise TimeoutError("injected first-attempt timeout")
        if kind=="discover":
            url=BASE+"?"+urllib.parse.urlencode({"location__type":"ONLINE","order_by":"-date","size":50,"page":arg})
            if self.offline:
                raw=json.loads(Path(self.offline).read_text());data={"items":raw[str(arg)]};sha=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
                # Fixture is already sanitized, with original evidence metadata.
                rows=data["items"]
            else:
                data,sha=fetch(url);rows=[extract(x,url,sha) for x in data["items"]]
            for x in rows:
                if x.get("id") and x.get("location_type")=="ONLINE":b.put(x)
            b.event("collector",{"page":arg,"rows":len(rows),"source":url,"mode":"fixture" if self.offline else "live"})
        elif kind=="enrich":
            url=OFF+urllib.parse.quote(str(arg),safe="")+"?fields=code,product_name,brands,quantity"
            if self.offline:
                data={"status":0};sha="fixture-no-enrichment"
            else:data,sha=fetch(url)
            p=data.get("product") or {}
            if p.get("code")==arg and p.get("product_name"):
                for x in b.rows():
                    if x["gtin"]==arg and not x.get("name"):
                        x.update({"name":p["product_name"],"brand":p.get("brands"),"quantity":p.get("quantity"),"enrichment_source":url,"enrichment_sha256":sha,"enriched_at":now()});b.put(x)
                b.event("enricher",{"gtin":arg,"found":True})
            else:b.event("enricher",{"gtin":arg,"found":False})
        elif kind=="verify":
            rows=b.rows();bad=[{"id":x["id"],"issues":validate(x)} for x in rows if validate(x)]
            b.db.execute("INSERT OR REPLACE INTO meta VALUES ('verification',?)",(json.dumps({"fingerprint":b.fingerprint(),"rejected":bad,"accepted":len(rows)-len(bad)}),))
            b.event("verifier",{"accepted":len(rows)-len(bad),"rejected":len(bad)})
        elif kind=="match":
            raw=b.db.execute("SELECT value FROM meta WHERE key='verification'").fetchone()
            if not raw or json.loads(raw[0])["fingerprint"]!=b.fingerprint():raise ValueError("verification stale")
            groups=canonical_groups(b.rows())
            b.db.execute("INSERT OR REPLACE INTO meta VALUES ('matches',?)",(json.dumps({"fingerprint":b.fingerprint(),"groups":groups}),))
            b.event("matcher",{"groups":len(groups)})
        elif kind=="report":
            raw=b.db.execute("SELECT value FROM meta WHERE key='verification'").fetchone()
            if not raw:raise ValueError("no independent validation")
            v=json.loads(raw[0])
            if v["fingerprint"]!=b.fingerprint():raise ValueError("verification stale")
            raw_match=b.db.execute("SELECT value FROM meta WHERE key='matches'").fetchone()
            if not raw_match or json.loads(raw_match[0])["fingerprint"]!=b.fingerprint():raise ValueError("missing or stale matches")
            rows=b.rows();valid=[x for x in rows if not validate(x)]
            # Observations are historical reported prices, not current checkout quotes.
            result={"generated_at":now(),"data_source":"Open Prices (ODbL), public API" if not self.offline else "offline sanitized fixture","observations":len(rows),"accepted":len(valid),"rejected":v["rejected"],"unique_gtins":len({x["gtin"] for x in valid}),"shops":sorted({x["shop"] for x in valid}),"unique_shop_domains":sorted({urllib.parse.urlparse(x["shop"]).hostname.removeprefix("www.") for x in valid if urllib.parse.urlparse(x["shop"]).hostname}),"min_date":min((x["date"] for x in valid),default=None),"max_date":max((x["date"] for x in valid),default=None),"same_product_history":json.loads(raw_match[0])["groups"],"rows":valid,"limitations":"Reported observations at given dates; not a live retailer quote, not evidence of current availability. No proof images retrieved."}
            self.out.mkdir(parents=True,exist_ok=True);tmp=self.out/"report.json.tmp";tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2));tmp.replace(self.out/"report.json")
            b.event("reporter",{"rows":len(valid),"groups":len(result["same_product_history"])})
        else:raise ValueError("unknown tool")
def main():
    a=argparse.ArgumentParser();a.add_argument("--db",default="run.db");a.add_argument("--out",default="outputs");a.add_argument("--offline");a.add_argument("--max-steps",type=int,default=25);a.add_argument("--pages",type=int,choices=[1,2],default=2);a.add_argument("--max-enrich",type=int,choices=range(0,6),default=5);a.add_argument("--inject-timeout",action="store_true");a.add_argument("--manager-endpoint",default=os.getenv("MANAGER_ENDPOINT"));a.add_argument("--manager-model",default=os.getenv("MANAGER_MODEL","local-manager"));args=a.parse_args()
    b=Board(args.db);m=Manager(b,args.manager_endpoint,args.manager_model,os.getenv("MANAGER_API_KEY"),args.pages,args.max_enrich);w=Workers(b,args.out,args.offline,args.inject_timeout)
    for _ in range(args.max_steps):
        t=m.select()
        if t is None:break
        b.start(t["key"])
        try:
            w.run(t);b.complete(t["key"]);b.event("task_completed",{"task":t["key"]});b.db.commit()
        except Exception as e:
            b.db.rollback()
            transient=isinstance(e,(TimeoutError,urllib.error.URLError)) and (not isinstance(e,urllib.error.HTTPError) or e.code in (429,500,502,503,504))
            retry=transient and t["attempts"]<1
            err=type(e).__name__+(f" {e.code}" if isinstance(e,urllib.error.HTTPError) else "");b.fail(t["key"],err,retry);b.event("task_failed",{"task":t["key"],"error":err,"will_retry":retry});b.db.commit()
            if retry and not args.offline:time.sleep(3)
        if not args.offline and t["kind"] in ("discover","enrich"):time.sleep(1)
    result={"tasks":b.tasks(),"events":[{"seq":s,"kind":k,"detail":json.loads(d)} for s,k,d in b.db.execute("SELECT seq,kind,detail FROM events ORDER BY seq")]}
    Path(args.out).mkdir(parents=True,exist_ok=True);(Path(args.out)/"trace.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({"observations":len(b.rows()),"tasks":{s:sum(t["status"]==s for t in b.tasks()) for s in ("done","pending","failed")},"report":(Path(args.out)/"report.json").exists()},ensure_ascii=False))
if __name__=="__main__":main()
