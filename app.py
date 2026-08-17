import streamlit as st, requests, re, difflib, numpy as np, pandas as pd
from scipy.stats import poisson
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss

st.set_page_config(page_title="Football AI Predictor",page_icon="⚽",layout="wide")
API="https://api.football-data.org/v4"

def api(path,token,params=None):
    try:
        r=requests.get(API+path,headers={"X-Auth-Token":token},params=params,timeout=30)
        if r.status_code==429:return None,"RATE_LIMIT"
        if r.status_code in (401,403):return None,f"AUTH_{r.status_code}"
        if r.status_code>=400:return None,f"HTTP_{r.status_code}"
        return r.json(),None
    except Exception as e:return None,str(e)

def clean(x):
    x=str(x).lower().replace("&","and").replace("-"," ")
    return re.sub(r"\s+"," ",re.sub(r"[^a-z0-9\s]"," ",x)).strip()

ALIASES={"psg":["paris saint germain","paris saint-germain","paris sg","psg"],
"paris saint germain":["psg","paris sg","paris saint-germain"],
"man utd":["manchester united","manchester utd","man united"],
"manchester united":["man utd","man united","manchester utd"],
"inter":["inter milan","internazionale"],"internazionale":["inter milan","inter"]}

def name_score(q,t):
    q=clean(q); qs={q,*[clean(x) for x in ALIASES.get(q,[])]}; best=0
    for k,b in [("name",100),("shortName",94),("tla",86)]:
        v=clean(t.get(k,""))
        if v in qs: best=max(best,b)
        best=max(best,88*difflib.SequenceMatcher(None,q,v).ratio())
        if len(q)>3 and (q in v or v in q):best=max(best,82)
    return best

@st.cache_data(ttl=3600,show_spinner=False)
def all_teams(token):
    out=[]; offset=0
    for _ in range(12):
        d,e=api("/teams",token,{"limit":100,"offset":offset})
        if e: return out,e
        x=(d or {}).get("teams",[]); out+=x
        if len(x)<100:break
        offset+=100
    return {t["id"]:t for t in out},None

def resolve(q,token):
    ts,e=all_teams(token)
    if e:return None,[],"API_ERROR"
    scored=sorted([(name_score(q,t),t) for t in ts.values()],reverse=True,key=lambda x:x[0])
    if not scored:return None,[],"NO_TEAM_DATA"
    top=scored[0][0]
    if top>=99:return scored[0][1],scored[:8],"EXACT_OR_ALIAS"
    close=[x for x in scored if x[0]>=top-3]
    if top<72 or len(close)>1:return None,close[:8],"AMBIGUOUS_OR_NO_CONFIDENT_MATCH"
    return scored[0][1],scored[:8],"FUZZY"

def find_fixture(h,a,date,token):
    p={"status":"SCHEDULED"}
    if date:p.update({"dateFrom":date,"dateTo":date})
    d,e=api("/matches",token,p)
    if not e:
        for m in (d or {}).get("matches",[]):
            if m.get("homeTeam",{}).get("id")==h["id"] and m.get("awayTeam",{}).get("id")==a["id"]:
                if not date or m.get("utcDate","")[:10]==date:return m,None
    if not date:
        d,e=api(f"/teams/{h['id']}/matches",token,{"status":"SCHEDULED","limit":100})
        if not e:
            for m in (d or {}).get("matches",[]):
                if m.get("awayTeam",{}).get("id")==a["id"]:return m,None
    return None,"EXACT FIXTURE NOT AVAILABLE"

def history(tid,token):
    out=[]; offset=0
    for _ in range(6):
        d,e=api(f"/teams/{tid}/matches",token,{"status":"FINISHED","limit":100,"offset":offset})
        if e:break
        x=(d or {}).get("matches",[]);out+=x
        if len(x)<100:break
        offset+=100
    return list({m["id"]:m for m in out if m.get("id")}.values())

def frame(ms,tid):
    r=[]
    for m in ms:
        f=(m.get("score") or {}).get("fullTime") or {}; h=(m.get("score") or {}).get("halfTime") or {}
        if f.get("home") is None:continue
        home=m.get("homeTeam",{}).get("id")==tid
        r.append({"date":m.get("utcDate","")[:10],"id":m["id"],
                  "gf":f["home"] if home else f["away"],"ga":f["away"] if home else f["home"],
                  "fhgf":h.get("home") if home else h.get("away"),
                  "fhga":h.get("away") if home else h.get("home"),
                  "venue":"H" if home else "A"})
    return pd.DataFrame(r).sort_values("date").reset_index(drop=True)

KEY=["gf","ga","pts","win","draw","loss","cs","fts","fhgf","fhga","shgf","shga","btts"]
def features(d,n=20):
    x=d.tail(n)
    if len(x)==0:return None
    w=np.arange(1,len(x)+1)
    def wm(s):
        s=s.dropna().tail(n)
        return float(np.average(s,weights=np.arange(1,len(s)+1))) if len(s) else 0.
    return {"gf":wm(d.gf),"ga":wm(d.ga),
    "pts":float(np.average(np.where(x.gf>x.ga,3,np.where(x.gf==x.ga,1,0)),weights=w)),
    "win":float(np.average(x.gf>x.ga,weights=w)),"draw":float(np.average(x.gf==x.ga,weights=w)),
    "loss":float(np.average(x.gf<x.ga,weights=w)),"cs":float(np.average(x.ga==0,weights=w)),
    "fts":float(np.average(x.gf==0,weights=w)),"fhgf":wm(d.fhgf),"fhga":wm(d.fhga),
    "shgf":wm(d.gf-d.fhgf),"shga":wm(d.ga-d.fhga),"btts":float(np.average((x.gf>0)&(x.ga>0),weights=w))}

def train(d):
    if len(d)<25:return None
    X=[];y=[];dates=[]
    for i in range(10,len(d)):
        f=features(d.iloc[:i]);r=d.iloc[i]
        X.append([f[k] for k in KEY]);y.append(2 if r.gf>r.ga else 1 if r.gf==r.ga else 0);dates.append(r.date)
    o=np.argsort(dates);X=np.array(X)[o];y=np.array(y)[o];cut=max(12,int(.8*len(y)))
    if len(set(y[:cut]))<3:return None
    lr=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000));gb=HistGradientBoostingClassifier(max_iter=150,random_state=42)
    lr.fit(X[:cut],y[:cut]);gb.fit(X[:cut],y[:cut]);p=(lr.predict_proba(X[cut:])+gb.predict_proba(X[cut:]))/2
    metrics=(cut,len(y)-cut,accuracy_score(y[cut:],np.argmax(p,1)),log_loss(y[cut:],p,labels=[0,1,2]))
    lr.fit(X,y);gb.fit(X,y);return lr,gb,metrics

def elo(d):
    e=1500.
    for _,r in d.sort_values("date").iterrows():
        exp=1/(1+10**((1500-e)/400));act=1 if r.gf>r.ga else .5 if r.gf==r.ga else 0
        e+=22*(1+.15*min(abs(r.gf-r.ga),4))*(act-exp)
    return e

def pm(a,b,N=8):
    p=np.array([[poisson.pmf(i,a)*poisson.pmf(j,b) for j in range(N+1)] for i in range(N+1)])
    return p/p.sum()
def x12(p):return np.array([np.tril(p,-1).sum(),np.trace(p),np.triu(p,1).sum()])
def markets(p):
    o={};x=x12(p);o.update({"1":x[0],"X":x[1],"2":x[2],"1X":x[0]+x[1],"X2":x[1]+x[2],"12":x[0]+x[2]})
    for n in [.5,1.5,2.5,3.5,4.5]:
        k=int(n+.5);o[f"Over {n}"]=sum(p[i,j] for i in range(9) for j in range(9) if i+j>=k);o[f"Under {n}"]=1-o[f"Over {n}"]
    o["BTTS Yes"]=sum(p[i,j] for i in range(1,9) for j in range(1,9));o["BTTS No"]=1-o["BTTS Yes"]
    for side,vec in [("Home",p.sum(1)),("Away",p.sum(0))]:
        for n in [.5,1.5,2.5]:o[f"{side} Over {n}"]=vec[int(n+.5):].sum()
    o["Home Clean Sheet"]=p[:,0].sum();o["Away Clean Sheet"]=p[0,:].sum()
    o["Home Win To Nil"]=p[1:,0].sum();o["Away Win To Nil"]=p[0,1:].sum()
    return o

st.title("⚽ Football AI Predictor V2")
st.caption("Real ML + Elo + Form + Poisson • football-data.org v4")
with st.sidebar:
    home=st.text_input("HOME TEAM","Paris Saint-Germain");away=st.text_input("AWAY TEAM","Lens")
    date=st.text_input("MATCH DATE (optional)");token=st.text_input("football-data.org X-Auth-Token",type="password")
if not token:st.info("Enter your football-data.org token.");st.stop()

if st.button("🔮 PREDICT",type="primary",use_container_width=True):
    h,hc,hs=resolve(home,token);a,ac,ass=resolve(away,token)
    if not h or not a:
        st.error("TEAM NOT FOUND / NOT UNIQUELY RESOLVED")
        c1,c2=st.columns(2)
        for c,title,data in [(c1,"Home candidates",hc),(c2,"Away candidates",ac)]:
            with c:
                st.write(title);st.dataframe(pd.DataFrame([{"ID":t["id"],"Name":t["name"],"Short":t.get("shortName"),"TLA":t.get("tla"),"match":round(s,1)} for s,t in data]),hide_index=True)
        st.stop()
    fx,e=find_fixture(h,a,date or None,token)
    if not fx:st.error("EXACT FIXTURE NOT AVAILABLE");st.stop()
    st.success("EXACT FIXTURE: YES");st.header(f"{fx['homeTeam']['name']} vs {fx['awayTeam']['name']}")
    st.write(f"{fx.get('competition',{}).get('name','Unknown')} • {fx.get('utcDate','')}")
    H=frame(history(h["id"],token),h["id"]);A=frame(history(a["id"],token),a["id"])
    if len(H)<10 or len(A)<10:st.error("DATA NOT AVAILABLE");st.stop()
    fh,fa=features(H),features(A);hh=features(H[H.venue=="H"],15) or fh;aa=features(A[A.venue=="A"],15) or fa
    hx=max(.05,min(4.5,.6*fh["gf"]+.4*aa["ga"]));ax=max(.05,min(4.5,.6*fa["gf"]+.4*hh["ga"]))
    f1=max(.02,min(2.5,.6*fh["fhgf"]+.4*aa["fhga"]));f2=max(.02,min(2.5,.6*fa["fhgf"]+.4*hh["fhga"]))
    s1=max(.02,hx-f1);s2=max(.02,ax-f2);FH=pm(f1,f2);SH=pm(s1,s2);FT=np.zeros_like(FH)
    for i in range(9):
        for j in range(9):
            for u in range(i+1):
                for v in range(j+1):FT[i,j]+=FH[u,v]*SH[i-u,j-v]
    FT/=FT.sum()
    mh,ma=train(H),train(A);pp=x12(FT)
    if mh and ma:
        def pred(m,d):
            x=np.array([[features(d)[k] for k in KEY]]);return (m[0].predict_proba(x)[0]+m[1].predict_proba(x)[0])/2
        hp,ap=pred(mh,H),pred(ma,A);ml=np.array([(hp[2]+ap[0])/2,(hp[1]+ap[1])/2,(hp[0]+ap[2])/2]);ml/=ml.sum();final=.65*ml+.35*pp
    else:final=pp
    final/=final.sum()
    conf=np.clip(.5*min((len(H)+len(A))/120,1)+.5*(1-np.mean(np.abs((ml if mh and ma else pp)-pp))/2),0,1)
    for title,P,ex in [("FIRST HALF",FH,(f1,f2)),("SECOND HALF",SH,(s1,s2)),("FULL TIME",FT,(hx,ax))]:
        st.subheader(title);q=x12(P);z=np.unravel_index(np.argmax(P),P.shape)
        st.write(f"Expected: **{ex[0]:.2f} - {ex[1]:.2f}**")
        st.write(f"1/X/2: **{q[0]*100:.1f}% / {q[1]*100:.1f}% / {q[2]*100:.1f}%**")
        st.write(f"Most likely: **{z[0]}-{z[1]} ({P[z]*100:.1f}%)**")
    st.metric("MODEL CONFIDENCE",f"{conf*100:.1f}%")
    st.subheader("TOP 10 SCORES")
    scores=sorted([(FT[i,j],f"{i}-{j}") for i in range(9) for j in range(9)],reverse=True)[:10]
    st.dataframe(pd.DataFrame([{"Score":s,"Probability":p*100,"Fair Odds":1/p} for p,s in scores]),hide_index=True)
    mm=markets(FT);md=pd.DataFrame([{"Market":k,"Probability":v*100,"Fair Odds":1/v} for k,v in mm.items() if v>0])
    st.subheader("MARKETS");st.dataframe(md.sort_values("Probability",ascending=False),hide_index=True,use_container_width=True)
    cand=sorted([(v*(.5+.5*conf),k,v,1/v) for k,v in mm.items() if v>=.55],reverse=True)[:3]
    st.subheader("🔥 BEST MODEL BETS")
    if cand:st.dataframe(pd.DataFrame([{"Rank":i+1,"Market":k,"Probability":v*100,"Fair Odds":o,"Bookmaker Odds":"NOT AVAILABLE","Value":"NOT CALCULATED"} for i,(_,k,v,o) in enumerate(cand)]),hide_index=True)
    else:st.write("No sufficiently supported market.")
    st.subheader("DATA COLLECTED");st.write(f"{h['name']}: {len(H)} matches • {a['name']}: {len(A)} matches • Elo: {elo(H):.0f} vs {elo(A):.0f}")
    if mh and ma:
        st.write(f"Chronological ML — Home train/test: {mh[2][0]}/{mh[2][1]}, accuracy {mh[2][2]:.3f}, log loss {mh[2][3]:.3f}")
        st.write(f"Chronological ML — Away train/test: {ma[2][0]}/{ma[2][1]}, accuracy {ma[2][2]:.3f}, log loss {ma[2][3]:.3f}")
    else:st.warning("Insufficient historical examples for ML validation; no synthetic data is created.")
    st.caption("No fabricated fixtures, odds, teams, or statistics.")
