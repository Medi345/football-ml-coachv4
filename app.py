import streamlit as st
import requests, json, re, base64, os, time
import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, log_loss

API="https://api.football-data.org/v4"
DATA_FILE="data/matches.json"

st.set_page_config(page_title="Football ML Coach V4.1",page_icon="⚽",layout="wide")
st.title("⚽ Football ML Coach V4.1")
st.caption("Persistent Knowledge Base • Continual ML • Elo • Form • Poisson • football-data.org v4")

def sec(k,d=""):
    try:return st.secrets.get(k,d)
    except:return os.getenv(k,d)

GT=sec("GITHUB_TOKEN"); GR=sec("GITHUB_REPO"); GB=sec("GITHUB_BRANCH","main")

def gh_headers():
    return {"Authorization":f"Bearer {GT}","Accept":"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28"}

def gh_get(path):
    if not GT or not GR:return None,None,"Persistent storage is not configured."
    try:
        r=requests.get(f"https://api.github.com/repos/{GR}/contents/{path}?ref={GB}",headers=gh_headers(),timeout=20)
        if r.status_code==404:return None,None,None
        if r.status_code in (401,403):return None,None,"GitHub token invalid or lacks Contents permission."
        r.raise_for_status();j=r.json()
        return json.loads(base64.b64decode(j["content"]).decode()),j.get("sha"),None
    except Exception as e:return None,None,f"GitHub read error: {e}"

def gh_put(path,obj,sha=None):
    if not GT or not GR:return False,"Persistent storage is not configured."
    p={"message":f"Update {path}","content":base64.b64encode(json.dumps(obj,ensure_ascii=False,indent=2).encode()).decode(),"branch":GB}
    if sha:p["sha"]=sha
    try:
        r=requests.put(f"https://api.github.com/repos/{GR}/contents/{path}",headers=gh_headers(),json=p,timeout=30)
        if r.status_code in (401,403):return False,"GitHub token invalid or lacks Contents write permission."
        r.raise_for_status();return True,None
    except Exception as e:return False,f"GitHub write error: {e}"

def load_rows():
    o,_,e=gh_get(DATA_FILE)
    if e:st.warning(e);return []
    return o if isinstance(o,list) else []

def save_rows(rows):
    _,sha,e=gh_get(DATA_FILE)
    if e:return False,e
    return gh_put(DATA_FILE,rows,sha)

def api(path,token,params=None):
    try:
        r=requests.get(API+path,headers={"X-Auth-Token":token},params=params,timeout=30)
        if r.status_code==429:return None,"HTTP 429: API rate limit reached."
        if r.status_code in (401,403):return None,f"HTTP {r.status_code}: token invalid or plan does not allow this resource."
        if r.status_code>=400:return None,f"HTTP {r.status_code}: {r.text[:300]}"
        return r.json(),None
    except Exception as e:return None,f"Network/API error: {e}"

def norm(s):
    s=str(s or "").lower().replace("saint-germain","saint germain")
    return re.sub(r"\s+"," ",re.sub(r"[^a-z0-9à-ÿ ]"," ",s)).strip()

ALIASES={"psg":{"paris saint germain","paris sg"},"paris saint germain":{"psg","paris sg"},
"inter":{"internazionale","inter milan"},"internazionale":{"inter","inter milan"},
"man united":{"manchester united"},"manchester united":{"man united"},
"man city":{"manchester city"}}

def wanted_names(q):
    n=norm(q);return {n}|{norm(x) for x in ALIASES.get(n,set())}

def score_team(t,w):
    vals=[norm(t.get("name")),norm(t.get("shortName")),norm(t.get("tla"))]
    s=0
    for v in vals:
        if v in w:s=max(s,100)
        elif any(v.startswith(a) or a.startswith(v) for a in w if len(a)>=5):s=max(s,70)
    return s

def resolve_team(q,token,comps):
    w=wanted_names(q);cand={}
    for c in comps:
        code=c.get("code") or c.get("id")
        d,_=api(f"/competitions/{code}/teams",token,{"limit":100})
        if d:
            for t in d.get("teams",[]):
                s=score_team(t,w)
                if s and (t["id"] not in cand or s>cand[t["id"]][0]):cand[t["id"]]=(s,t)
    if not cand:return None,"TEAM NOT FOUND IN DATA AVAILABLE TO THIS API ACCOUNT"
    b=max(x[0] for x in cand.values());best=[x[1] for x in cand.values() if x[0]==b]
    if len(best)!=1:return None,"AMBIGUOUS TEAM NAME"
    return best[0],None

def fixture(hid,aid,token,date=""):
    p={"status":"SCHEDULED","limit":100}
    if date:p.update({"dateFrom":date,"dateTo":date})
    d,e=api(f"/teams/{hid}/matches",token,p)
    if not d:return None,e
    for m in d.get("matches",[]):
        if m.get("homeTeam",{}).get("id")==hid and m.get("awayTeam",{}).get("id")==aid and (not date or m.get("utcDate","")[:10]==date):return m,None
    return None,"EXACT FIXTURE NOT AVAILABLE"

def nm(m):
    ft=(m.get("score") or {}).get("fullTime") or {};ht=(m.get("score") or {}).get("halfTime") or {}
    if ft.get("home") is None or ft.get("away") is None:return None
    return {"id":int(m["id"]),"utcDate":m.get("utcDate"),"competition":m.get("competition",{}).get("name"),
    "home_id":int(m["homeTeam"]["id"]),"home_name":m["homeTeam"].get("name"),
    "away_id":int(m["awayTeam"]["id"]),"away_name":m["awayTeam"].get("name"),
    "fh_home":ht.get("home"),"fh_away":ht.get("away"),"ft_home":ft.get("home"),"ft_away":ft.get("away")}

def merge(old,new):
    d={x["id"]:x for x in old if isinstance(x,dict) and "id" in x}
    for m in new:
        x=nm(m)
        if x:d[x["id"]]=x
    return sorted(d.values(),key=lambda x:x.get("utcDate",""))

def team_history(tid,token):
    d,e=api(f"/teams/{tid}/matches",token,{"status":"FINISHED","limit":100})
    return (d or {}).get("matches",[]),e

def hist(df,tid):
    out=[]
    for _,m in df[(df.home_id==tid)|(df.away_id==tid)].sort_values(["utcDate","id"]).iterrows():
        h=int(m.home_id)==int(tid);gf,ga=(m.ft_home,m.ft_away) if h else (m.ft_away,m.ft_home)
        fhf,fha=(m.fh_home,m.fh_away) if h else (m.fh_away,m.fh_home)
        out.append({"gf":gf,"ga":ga,"fhf":fhf,"fha":fha,"shf":gf-fhf,"sha":ga-fha,"venue":"home" if h else "away"})
    return pd.DataFrame(out)

def wm(s):
    s=pd.Series(s).dropna()
    return float(np.average(s,weights=np.arange(1,len(s)+1))) if len(s) else 0

def form(d,n=20,venue=None):
    if venue and not d.empty:d=d[d.venue==venue]
    d=d.tail(n)
    if d.empty:return {"n":0,"gf":0,"ga":0,"fhf":0,"fha":0,"shf":0,"sha":0}
    return {"n":len(d),"gf":wm(d.gf),"ga":wm(d.ga),"fhf":wm(d.fhf),"fha":wm(d.fha),"shf":wm(d.shf),"sha":wm(d.sha)}

def train(df):
    df=df.sort_values(["utcDate","id"]);histories={};elo={};X=[];y=[]
    for _,m in df.iterrows():
        h,a=int(m.home_id),int(m.away_id);H=pd.DataFrame(histories.get(h,[]));A=pd.DataFrame(histories.get(a,[]))
        if len(H)>=5 and len(A)>=5:
            hf,af=form(H),form(A);hh,aa=form(H,20,"home"),form(A,20,"away")
            rh,ra=elo.get(h,1500),elo.get(a,1500);z={"elo_diff":rh+60-ra,"elo_home":rh,"elo_away":ra}
            for k,v in hf.items():z["H_"+k]=v
            for k,v in af.items():z["A_"+k]=v
            for k,v in hh.items():z["HH_"+k]=v
            for k,v in aa.items():z["AA_"+k]=v
            X.append(z);y.append(1 if m.ft_home>m.ft_away else 0 if m.ft_home==m.ft_away else 2)
        for tid,homeflag in ((h,1),(a,0)):
            gf,ga=(m.ft_home,m.ft_away) if homeflag else (m.ft_away,m.ft_home);fhf,fha=(m.fh_home,m.fh_away) if homeflag else (m.fh_away,m.fh_home)
            histories.setdefault(tid,[]).append({"gf":gf,"ga":ga,"fhf":fhf,"fha":fha,"shf":gf-fhf,"sha":ga-fha,"venue":"home" if homeflag else "away"})
        rh,ra=elo.get(h,1500),elo.get(a,1500);ex=1/(1+10**((ra-(rh+60))/400));act=1 if m.ft_home>m.ft_away else .5 if m.ft_home==m.ft_away else 0
        delta=20*(1+min(abs(m.ft_home-m.ft_away),3)*.25)*(act-ex);elo[h]=rh+delta;elo[a]=ra-delta
    if len(X)<30:return None
    X=pd.DataFrame(X);y=np.array(y);cut=max(20,int(.8*len(X)))
    model=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),SGDClassifier(loss="log_loss",alpha=.0005,random_state=42))
    model.fit(X.iloc[:cut],y[:cut]);metrics={}
    if len(X)>cut:
        p=model.predict_proba(X.iloc[cut:]);metrics={"training_matches":cut,"test_matches":len(X)-cut,"accuracy":float(accuracy_score(y[cut:],model.classes_[p.argmax(1)])),"log_loss":float(log_loss(y[cut:],p,labels=[0,1,2]))}
    model.fit(X,y);return model,list(X.columns),elo,metrics

def pm(a,b):
    z=np.outer(poisson.pmf(np.arange(9),max(a,.001)),poisson.pmf(np.arange(9),max(b,.001)));return z/z.sum()

def out(m):return np.array([np.tril(m,-1).sum(),np.trace(m),np.triu(m,1).sum()])

def combine(x,y):
    z=np.zeros((9,9))
    for i in range(9):
     for j in range(9):
      for k in range(9):
       for l in range(9):
        if i+k<=8 and j+l<=8:z[i+k,j+l]+=x[i,j]*y[k,l]
    return z/z.sum()

with st.sidebar:
    st.header("MATCH");home=st.text_input("HOME_TEAM","Paris Saint-Germain");away=st.text_input("AWAY_TEAM","Lens")
    date=st.text_input("MATCH_DATE (optional)","");token=st.text_input("football-data.org X-Auth-Token",type="password")
    update=st.button("UPDATE KNOWLEDGE BASE");predict=st.button("PREDICT EXACT FIXTURE",type="primary")

if not token:st.info("Enter your football-data.org token in the sidebar.");st.stop()
comps,e=api("/competitions",token)
if e:st.error(e);st.stop()
comps=comps.get("competitions",[]);st.write(f"API competitions visible to your account: **{len(comps)}**")
if GT and GR:st.success(f"Persistent storage configured: {GR}")
else:st.warning("Persistent storage is NOT enabled. Add GITHUB_TOKEN and GITHUB_REPO to Streamlit Secrets.")

if update:
    with st.spinner("Resolving teams and collecting history..."):
        ht,e1=resolve_team(home,token,comps);at,e2=resolve_team(away,token,comps)
        if not ht or not at:st.error(e1 or e2);st.stop()
        hm,_=team_history(ht["id"],token);time.sleep(6.2);am,_=team_history(at["id"],token)
        rows=merge(load_rows(),hm+am);ok,msg=save_rows(rows)
        if ok:st.success(f"Knowledge base saved: {len(rows)} matches.")
        else:st.error(msg)

if predict:
    ht,e1=resolve_team(home,token,comps);at,e2=resolve_team(away,token,comps)
    if not ht or not at:st.error(e1 or e2);st.stop()
    fx,fe=fixture(ht["id"],at["id"],token,date)
    if not fx:st.error("EXACT FIXTURE NOT AVAILABLE");st.stop()
    st.success("EXACT FIXTURE: YES");st.header(f"{fx['homeTeam']['name']} vs {fx['awayTeam']['name']}")
    df=pd.DataFrame(load_rows())
    if df.empty:st.error("DATA NOT AVAILABLE — run UPDATE KNOWLEDGE BASE first.");st.stop()
    for c in ["home_id","away_id","fh_home","fh_away","ft_home","ft_away"]:df[c]=pd.to_numeric(df[c],errors="coerce")
    df=df.dropna(subset=["home_id","away_id","ft_home","ft_away"]);state=train(df)
    if not state:st.error(f"DATA NOT AVAILABLE — {len(df)} stored matches; at least 30 usable matches required.");st.stop()
    model,features,elo,metrics=state;H=hist(df,ht["id"]);A=hist(df,at["id"]);hf,af=form(H),form(A);hh,aa=form(H,20,"home"),form(A,20,"away")
    rh,ra=elo.get(ht["id"],1500),elo.get(at["id"],1500);z={"elo_diff":rh+60-ra,"elo_home":rh,"elo_away":ra}
    for k,v in hf.items():z["H_"+k]=v
    for k,v in af.items():z["A_"+k]=v
    for k,v in hh.items():z["HH_"+k]=v
    for k,v in aa.items():z["AA_"+k]=v
    ml=model.predict_proba(pd.DataFrame([z]).reindex(columns=features))[0]
    fh=pm((hh["fhf"]+aa["fha"])/2,(aa["fhf"]+hh["fha"])/2);sh=pm((hh["shf"]+aa["sha"])/2,(aa["shf"]+hh["sha"])/2);ft=combine(fh,sh);final=.65*ml+.35*out(ft);final/=final.sum()
    st.subheader("DATA COLLECTED");st.write(f"{ht['name']}: {len(H)} matches");st.write(f"{at['name']}: {len(A)} matches")
    for title,m in [("FIRST HALF",fh),("SECOND HALF",sh)]:
        p=out(m);st.subheader(title);st.write(f"1: {p[0]*100:.1f}% | X: {p[1]*100:.1f}% | 2: {p[2]*100:.1f}%")
    st.subheader("FULL TIME");st.write(f"1: **{final[0]*100:.1f}%** | X: **{final[1]*100:.1f}%** | 2: **{final[2]*100:.1f}%**")
    top=sorted([(i,j,float(ft[i,j])) for i in range(9) for j in range(9)],key=lambda x:x[2],reverse=True)[:10]
    st.dataframe(pd.DataFrame([{"Score":f"{i}-{j}","Probability":p*100,"Fair Odds":1/p} for i,j,p in top]),use_container_width=True)
    total=np.array([sum(ft[i,j] for i in range(9) for j in range(9) if i+j==g) for g in range(17)])
    markets={"1":final[0],"X":final[1],"2":final[2],"1X":final[0]+final[1],"X2":final[1]+final[2],"12":final[0]+final[2],"BTTS Yes":sum(ft[i,j] for i in range(1,9) for j in range(1,9))}
    markets["BTTS No"]=1-markets["BTTS Yes"]
    for line in [.5,1.5,2.5,3.5,4.5]:
        k=int(line+.5);markets[f"Over {line}"]=total[k:].sum();markets[f"Under {line}"]=total[:k].sum()
    md=pd.DataFrame([{"Market":k,"Probability":v,"Fair Odds":1/v if v else np.inf,"Bookmaker Odds":"NOT AVAILABLE"} for k,v in markets.items()])
    st.subheader("MARKETS");st.dataframe(md.sort_values("Probability",ascending=False),use_container_width=True)
    st.subheader("MODEL VALIDATION");st.json(metrics)
st.divider();st.caption("No unavailable fixture, bookmaker odds, or statistics are fabricated.")
