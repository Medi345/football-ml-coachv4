import streamlit as st
import requests, json, base64, os, re, time
import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, log_loss

API="https://api.football-data.org/v4"
DB="data/matches.json"
st.set_page_config(page_title="Football ML Coach V4.2",page_icon="⚽",layout="wide")
st.title("⚽ Football ML Coach V4.2")
st.caption("Diagnostic Team Resolver • Persistent Knowledge Base • ML • Elo • Form • Poisson • football-data.org v4")

def secret(k,d=""):
    try: return st.secrets.get(k,d)
    except: return os.getenv(k,d)

GT=secret("GITHUB_TOKEN"); GR=secret("GITHUB_REPO"); GB=secret("GITHUB_BRANCH","main")

def gh_headers():
    return {"Authorization":f"Bearer {GT}","Accept":"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28"}

def gh_read(path):
    if not GT or not GR:return None,None,"Persistent storage is not configured."
    try:
        r=requests.get(f"https://api.github.com/repos/{GR}/contents/{path}?ref={GB}",headers=gh_headers(),timeout=20)
        if r.status_code==404:return [],None,None
        if r.status_code in (401,403):return None,None,"GitHub token invalid or lacks permission."
        r.raise_for_status();j=r.json()
        return json.loads(base64.b64decode(j["content"]).decode()),j["sha"],None
    except Exception as e:return None,None,str(e)

def gh_write(path,obj,sha=None):
    if not GT or not GR:return False,"Persistent storage is not configured."
    body={"message":"Update football knowledge base","content":base64.b64encode(json.dumps(obj,ensure_ascii=False).encode()).decode(),"branch":GB}
    if sha: body["sha"]=sha
    try:
        r=requests.put(f"https://api.github.com/repos/{GR}/contents/{path}",headers=gh_headers(),json=body,timeout=30)
        if r.status_code in (401,403):return False,"GitHub token invalid or lacks Contents write permission."
        r.raise_for_status();return True,None
    except Exception as e:return False,str(e)

def api(path,token,params=None):
    try:
        r=requests.get(API+path,headers={"X-Auth-Token":token},params=params,timeout=35)
        if r.status_code==429:return None,"HTTP 429: API rate limit."
        if r.status_code in (401,403):return None,f"HTTP {r.status_code}: token invalid or resource unavailable to this plan."
        if r.status_code>=400:return None,f"HTTP {r.status_code}: {r.text[:250]}"
        return r.json(),None
    except Exception as e:return None,f"Network/API error: {e}"

def norm(x):
    x=str(x or "").lower()
    x=x.replace("saint-germain","saint germain").replace("paris-sg","paris sg")
    x=re.sub(r"[^\wà-ÿ ]"," ",x,flags=re.UNICODE)
    return re.sub(r"\s+"," ",x).strip()

ALIASES={"psg":{"paris saint germain","paris sg"},"paris saint germain":{"psg","paris sg"},
"inter":{"inter milan","internazionale"},"internazionale":{"inter","inter milan"},
"man united":{"manchester united"},"manchester united":{"man united"}}

def wanted(q):
    n=norm(q);return {n}|{norm(x) for x in ALIASES.get(n,set())}

def score(t,q):
    w=wanted(q); best=0
    for key,weight in [("name",100),("shortName",90),("tla",80)]:
        v=norm(t.get(key))
        if v in w:best=max(best,weight)
        for a in w:
            if len(a)>=5 and (v.startswith(a) or a.startswith(v)):best=max(best,weight-10)
    return best

def resolve(q,token,comps):
    found={}
    logs=[]
    for c in comps:
        code=c.get("code")
        if not code:continue
        for endpoint,params in [(f"/competitions/{code}/teams",{"limit":100}),
                                (f"/competitions/{code}/matches",{"status":"FINISHED","limit":100})]:
            d,e=api(endpoint,token,params); logs.append((endpoint,e))
            if e:continue
            for t in (d or {}).get("teams",[]):
                s=score(t,q)
                if s and (t["id"] not in found or s>found[t["id"]][0]):found[t["id"]]=(s,t)
            for m in (d or {}).get("matches",[]):
                for t in (m.get("homeTeam"),m.get("awayTeam")):
                    if t:
                        s=score(t,q)
                        if s and (t["id"] not in found or s>found[t["id"]][0]):found[t["id"]]=(s,t)
    candidates=sorted(found.values(),key=lambda x:x[0],reverse=True)
    if not candidates:return None,{"status":"NOT FOUND","candidates":[],"logs":logs}
    if len(candidates)>1 and candidates[0][0]==candidates[1][0]:
        return None,{"status":"AMBIGUOUS","candidates":[x[1] for x in candidates[:10]],"logs":logs}
    return candidates[0][1],{"status":"FOUND","candidates":[x[1] for x in candidates[:10]],"logs":logs}

def exact_fixture(hid,aid,token,date):
    params={"status":"SCHEDULED","limit":100}
    if date:params.update({"dateFrom":date,"dateTo":date})
    d,e=api(f"/teams/{hid}/matches",token,params)
    if e:return None,e
    for m in (d or {}).get("matches",[]):
        if m.get("homeTeam",{}).get("id")==hid and m.get("awayTeam",{}).get("id")==aid:
            if not date or m.get("utcDate","")[:10]==date:return m,None
    return None,"EXACT FIXTURE NOT AVAILABLE"

def pack(m):
    f=(m.get("score") or {}).get("fullTime") or {};h=(m.get("score") or {}).get("halfTime") or {}
    if f.get("home") is None or f.get("away") is None:return None
    return {"id":m["id"],"utcDate":m.get("utcDate"),"competition":m.get("competition",{}).get("name"),
    "home_id":m["homeTeam"]["id"],"home_name":m["homeTeam"].get("name"),"away_id":m["awayTeam"]["id"],
    "away_name":m["awayTeam"].get("name"),"fh_home":h.get("home"),"fh_away":h.get("away"),
    "ft_home":f["home"],"ft_away":f["away"]}

def save_matches(rows):
    old,sha,e=gh_read(DB)
    if e:return False,e
    d={x["id"]:x for x in (old or [])}
    for m in rows:
        x=pack(m)
        if x:d[x["id"]]=x
    return gh_write(DB,sorted(d.values(),key=lambda x:x["utcDate"] or ""),sha)

def weighted(a,n=20):
    a=a.tail(n)
    if len(a)==0:return np.zeros(6)
    w=np.arange(1,len(a)+1)
    return np.average(a[["gf","ga","fhf","fha","shf","sha"]],axis=0,weights=w)

def team_history(df,tid):
    x=df[(df.home_id==tid)|(df.away_id==tid)].copy().sort_values("utcDate")
    rows=[]
    for _,m in x.iterrows():
        home=int(m.home_id)==int(tid)
        gf,ga=(m.ft_home,m.ft_away) if home else (m.ft_away,m.ft_home)
        fhf,fha=(m.fh_home,m.fh_away) if home else (m.fh_away,m.fh_home)
        if pd.isna(fhf) or pd.isna(fha):continue
        rows.append([gf,ga,fhf,fha,gf-fhf,ga-fha,"home" if home else "away"])
    return pd.DataFrame(rows,columns=["gf","ga","fhf","fha","shf","sha","venue"])

def matrix(a,b):
    x=np.outer(poisson.pmf(range(9),max(.01,a)),poisson.pmf(range(9),max(.01,b)))
    return x/x.sum()

def combine(a,b):
    z=np.zeros((9,9))
    for i in range(9):
        for j in range(9):
            for k in range(9):
                for l in range(9):
                    if i+k<9 and j+l<9:z[i+k,j+l]+=a[i,j]*b[k,l]
    return z/z.sum()

with st.sidebar:
    st.header("MATCH")
    home=st.text_input("HOME_TEAM","Paris Saint-Germain")
    away=st.text_input("AWAY_TEAM","Lens")
    date=st.text_input("MATCH_DATE (optional)","")
    token=st.text_input("football-data.org X-Auth-Token",type="password")
    update=st.button("UPDATE KNOWLEDGE BASE")
    predict=st.button("PREDICT EXACT FIXTURE",type="primary")

if not token:st.info("Enter your football-data.org token.");st.stop()
comps,e=api("/competitions",token)
if e:st.error("API STATUS: "+e);st.stop()
comps=comps.get("competitions",[])
st.write(f"API competitions visible to your account: **{len(comps)}**")
st.write("API STATUS: **OK**")
if GT and GR:st.success(f"Persistent storage configured: {GR}")
else:st.warning("Persistent storage is NOT configured.")

if update:
    st.subheader("TEAM RESOLUTION DIAGNOSTICS")
    with st.spinner("Searching all competition data accessible to your API account..."):
        ht,hd=resolve(home,token,comps)
        time.sleep(2)
        at,ad=resolve(away,token,comps)
    c1,c2=st.columns(2)
    with c1:
        st.write("HOME TEAM:",hd["status"])
        if hd["candidates"]:st.dataframe(pd.DataFrame(hd["candidates"]),use_container_width=True)
    with c2:
        st.write("AWAY TEAM:",ad["status"])
        if ad["candidates"]:st.dataframe(pd.DataFrame(ad["candidates"]),use_container_width=True)
    if not ht or not at:
        st.error("TEAM NOT FOUND IN DATA AVAILABLE TO THIS API ACCOUNT" if (not ht or not at) else "AMBIGUOUS TEAM")
        st.stop()
    # Collect history through both team endpoints; only real API results are stored.
    hm,he=api(f"/teams/{ht['id']}/matches",token,{"status":"FINISHED","limit":100})
    time.sleep(6.2)
    am,ae=api(f"/teams/{at['id']}/matches",token,{"status":"FINISHED","limit":100})
    rows=(hm or {}).get("matches",[])+(am or {}).get("matches",[])
    ok,msg=save_matches(rows)
    if ok:st.success(f"Knowledge base saved: {len(rows)} newly read API matches were processed.")
    else:st.error(msg)

if predict:
    ht,hd=resolve(home,token,comps);at,ad=resolve(away,token,comps)
    if not ht or not at:st.error("TEAM NOT FOUND IN DATA AVAILABLE TO THIS API ACCOUNT");st.stop()
    fx,fe=exact_fixture(ht["id"],at["id"],token,date)
    if not fx:st.error("EXACT FIXTURE NOT AVAILABLE");st.caption(fe);st.stop()
    st.success("EXACT FIXTURE: YES")
    st.header(f"{fx['homeTeam']['name']} vs {fx['awayTeam']['name']}")
    st.write(f"{fx.get('competition',{}).get('name')} • {fx.get('utcDate')}")
    raw,_,e=gh_read(DB)
    if e or not raw:st.error("DATA NOT AVAILABLE — run UPDATE KNOWLEDGE BASE first.");st.stop()
    df=pd.DataFrame(raw)
    for c in ["home_id","away_id","fh_home","fh_away","ft_home","ft_away"]:df[c]=pd.to_numeric(df[c],errors="coerce")
    df=df.dropna(subset=["home_id","away_id","ft_home","ft_away"])
    H=team_history(df,ht["id"]);A=team_history(df,at["id"])
    if len(H)<5 or len(A)<5:st.error("DATA NOT AVAILABLE — insufficient historical matches.");st.stop()
    h=weighted(H);a=weighted(A)
    # Training set: chronological, no random split. Features use prior form.
    feats=[];ys=[]
    elo={}
    for _,m in df.sort_values("utcDate").iterrows():
        hid,aid=int(m.home_id),int(m.away_id)
        if hid in elo and aid in elo:
            feats.append([elo[hid]+60-elo[aid],m.ft_home*0+1])
            ys.append(1 if m.ft_home>m.ft_away else 0 if m.ft_home==m.ft_away else 2)
        rh,ra=elo.get(hid,1500),elo.get(aid,1500)
        exp=1/(1+10**((ra-(rh+60))/400));actual=1 if m.ft_home>m.ft_away else .5 if m.ft_home==m.ft_away else 0
        d=20*(actual-exp)*(1+min(abs(m.ft_home-m.ft_away),3)*.25);elo[hid]=rh+d;elo[aid]=ra-d
    if len(feats)>=20:
        X=np.array(feats);y=np.array(ys);cut=int(.8*len(X))
        model=make_pipeline(SimpleImputer(strategy="median"),LogisticRegression(max_iter=1000,multi_class="auto"))
        model.fit(X[:cut],y[:cut])
        prob=model.predict_proba(X[cut:]);st.subheader("MODEL VALIDATION")
        st.write(f"Training: {cut} | Test: {len(X)-cut} | Accuracy: {accuracy_score(y[cut:],model.predict(X[cut:])):.3f} | Log Loss: {log_loss(y[cut:],prob,labels=[0,1,2]):.3f}")
        model.fit(X,y);ml=model.predict_proba([[elo.get(ht["id"],1500)+60-elo.get(at["id"],1500),1]])[0]
    else:ml=np.array([.33,.34,.33])
    # Independent FH and SH Poisson, then mathematically combine them.
    fh=matrix((h[2]+a[3])/2,(a[2]+h[3])/2)
    sh=matrix((h[4]+a[5])/2,(a[4]+h[5])/2)
    ft=combine(fh,sh)
    one=np.tril(ft,-1).sum();draw=np.trace(ft);two=np.triu(ft,1).sum()
    p=np.array([one,draw,two]);final=.65*ml+.35*p;final/=final.sum()
    st.subheader("DATA COLLECTED")
    st.write(f"{ht['name']}: {len(H)} matches | {at['name']}: {len(A)} matches")
    for title,m in [("FIRST HALF",fh),("SECOND HALF",sh)]:
        p1=np.array([np.tril(m,-1).sum(),np.trace(m),np.triu(m,1).sum()])
        best=np.unravel_index(np.argmax(m),m.shape)
        st.subheader(title);st.write(f"1/X/2: {p1[0]*100:.1f}% / {p1[1]*100:.1f}% / {p1[2]*100:.1f}% | Most likely: {best[0]}-{best[1]}")
    st.subheader("FULL TIME")
    st.write(f"1: **{final[0]*100:.1f}%** | X: **{final[1]*100:.1f}%** | 2: **{final[2]*100:.1f}%**")
    top=sorted([(i,j,ft[i,j]) for i in range(9) for j in range(9)],key=lambda x:x[2],reverse=True)[:10]
    st.subheader("TOP 10 SCORES")
    st.dataframe(pd.DataFrame([{"Score":f"{i}-{j}","Probability":v*100,"Fair Odds":1/v} for i,j,v in top]),use_container_width=True)
    st.subheader("MARKETS")
    total=np.zeros(17)
    for i in range(9):
        for j in range(9):total[i+j]+=ft[i,j]
    markets={"1":final[0],"X":final[1],"2":final[2],"1X":final[0]+final[1],"X2":final[1]+final[2],"12":final[0]+final[2]}
    markets["BTTS Yes"]=sum(ft[i,j] for i in range(1,9) for j in range(1,9));markets["BTTS No"]=1-markets["BTTS Yes"]
    for n in [.5,1.5,2.5,3.5,4.5]:
        k=int(n+.5);markets[f"Over {n}"]=total[k:].sum();markets[f"Under {n}"]=total[:k].sum()
    st.dataframe(pd.DataFrame([{"Market":k,"Probability":v*100,"Fair Odds":1/v if v else np.inf,"Bookmaker Odds":"NOT AVAILABLE"} for k,v in markets.items()]).sort_values("Probability",ascending=False),use_container_width=True)

st.divider()
st.caption("No fixture, odds, team, or statistics are invented. Only football-data.org data accessible to the supplied token is used.")
