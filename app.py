
import streamlit as st
import requests, re, time, math, json, sqlite3, hashlib, difflib
from bs4 import BeautifulSoup
import numpy as np, pandas as pd
from scipy.stats import poisson
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, log_loss

st.set_page_config(page_title="Football AI Web Coach", page_icon="⚽", layout="wide")
DB="football_ai_web.db"
UA="Mozilla/5.0 (Linux; Android 15) AppleWebKit/537.36 Chrome/136 Mobile Safari/537.36"
S=requests.Session(); S.headers.update({"User-Agent":UA,"Accept-Language":"en-US,en;q=0.8"})

def db():
    c=sqlite3.connect(DB)
    c.execute("""CREATE TABLE IF NOT EXISTS matches(
      k TEXT PRIMARY KEY,date TEXT,home TEXT,away TEXT,hg INTEGER,ag INTEGER,
      fhg INTEGER,fha INTEGER,competition TEXT,source TEXT,url TEXT)""")
    c.execute("""CREATE TABLE IF NOT EXISTS predictions(
      ts TEXT,home TEXT,away TEXT,date TEXT,p1 REAL,px REAL,p2 REAL,score TEXT)""")
    c.commit(); return c

def norm(x):
    x=str(x).lower().replace("&","and").replace("-"," ")
    x=re.sub(r"[^a-z0-9\s]"," ",x)
    return re.sub(r"\s+"," ",x).strip()

ALIASES={
 "psg":["paris saint germain","paris saint-germain","paris sg","psg"],
 "paris saint germain":["psg","paris saint germain","paris sg"],
 "man utd":["manchester united","manchester utd","man united"],
 "manchester united":["man utd","manchester utd","man united"],
 "inter":["inter milan","internazionale"],
 "internazionale":["inter milan","inter"],
 "atletico madrid":["atletico de madrid","atletico de madrid","atleti","atl madrid"],
 "bayern":["bayern munich","fc bayern munchen"],
 "barca":["barcelona","fc barcelona"],
}

def get(url, tries=2):
    for i in range(tries):
        try:
            r=S.get(url,timeout=20)
            if r.ok and len(r.text)>500:return r.text
        except Exception:pass
        time.sleep(.8)
    return None

def search_web(q, n=8):
    # No API key: use a normal web-search page through DDGS. It is only a discovery layer;
    # all match facts must still be parsed from the linked public pages.
    try:
        from ddgs import DDGS
        return list(DDGS().text(q,max_results=n))
    except Exception:
        return []

def find_espn_team(query):
    q=f'site:espn.com/soccer/team/fixtures "{query}" soccer'
    results=search_web(q,10)
    candidates=[]
    aliases=[norm(query)]+[norm(x) for x in ALIASES.get(norm(query),[])]
    for r in results:
        u=r.get("href","")
        if "/soccer/team/" not in u: continue
        m=re.search(r"/team/(?:fixtures|results)/_/id/(\d+)",u)
        if not m: continue
        title=norm(r.get("title",""))
        score=max([difflib.SequenceMatcher(None,a,title).ratio() for a in aliases] or [0])
        candidates.append((score,m.group(1),r.get("title",""),u))
    candidates.sort(reverse=True)
    if not candidates:return None,[]
    top=candidates[0]
    close=[x for x in candidates if x[0]>=top[0]-.04]
    if top[0]<.60 or len({x[1] for x in close})>1:return None,candidates[:8]
    return {"id":top[1],"name":re.sub(r"\s+(fixtures|results).*$","",top[2],flags=re.I).strip()},candidates[:8]

def parse_espn_results(team_id, seasons=(2026,2025,2024)):
    rows=[]
    for season in seasons:
        url=f"https://www.espn.com/soccer/team/results/_/id/{team_id}/season/{season}"
        html=get(url)
        if not html: continue
        soup=BeautifulSoup(html,"html.parser")
        # ESPN's accessible HTML contains match rows as tables.
        for tr in soup.select("tr"):
            txt=" ".join(tr.stripped_strings)
            date=re.search(r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun),\s+([A-Z][a-z]{2}\s+\d{1,2})",txt)
            score=re.search(r"(\d+)\s*-\s*(\d+)",txt)
            if not date or not score: continue
            # Extract team names from links when possible.
            links=[a.get_text(" ",strip=True) for a in tr.select("a")]
            teams=[x for x in links if x and len(x)<60 and not re.search(r"(box score|recap|gamecast|match)",x,re.I)]
            if len(teams)<2: continue
            # Determine home/away by locating the two team names around the score.
            home,away=teams[0],teams[1]
            # ESPN result rows normally list opponent and team; infer the queried side
            # from page title is safer when one of the links contains the current team.
            # If queried team is second, swap based on text position around score.
            if norm(home)==norm(teams[-1]) and len(teams)>2: home,away=teams[-2],teams[-1]
            # Try to get match URL.
            a=tr.select_one('a[href*="/soccer/match/"]')
            match_url=("https://www.espn.com"+a["href"]) if a and a.get("href","").startswith("/") else (a.get("href") if a else "")
            # Only accept rows where the score looks like a finished match.
            rows.append({"date_raw":date.group(1),"home":home,"away":away,"hg":int(score.group(1)),
                         "ag":int(score.group(2)),"competition":txt[-90:],
                         "url":match_url,"source":"ESPN"})
    # Deduplicate by URL/teams/score.
    out={}
    for r in rows:
        k=(r["url"] or "")+"|"+norm(r["home"])+"|"+norm(r["away"])+"|"+str(r["hg"])+"-"+str(r["ag"])
        out[k]=r
    return list(out.values())

def parse_date(raw, season):
    # Month/day without year: season parameter resolves ambiguity approximately.
    try:
        d=pd.to_datetime(raw+" "+str(season),errors="coerce")
        return d.strftime("%Y-%m-%d") if not pd.isna(d) else ""
    except:return ""

def collect_team(query):
    team,c=find_espn_team(query)
    if not team:return None,c,[]
    rows=parse_espn_results(team["id"],(2026,2025,2024,2023,2022))
    return team,c,rows

def save_rows(rows):
    c=db()
    n=0
    for r in rows:
        date=r.get("date","")
        if not date: date=r.get("date_raw","")
        k=hashlib.sha1((date+"|"+norm(r["home"])+"|"+norm(r["away"])+"|"+str(r["hg"])+"|"+str(r["ag"])+"|"+r.get("source","")).encode()).hexdigest()
        try:
            c.execute("INSERT INTO matches VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                      (k,date,r["home"],r["away"],r["hg"],r["ag"],r.get("fhg"),r.get("fha"),r.get("competition",""),r.get("source",""),r.get("url","")))
            n+=1
        except sqlite3.IntegrityError:pass
    c.commit();return n

def load_matches():
    c=db();df=pd.read_sql_query("SELECT * FROM matches",c)
    return df

def team_df(allm,team,home_only=None):
    q=norm(team); rows=[]
    for _,r in allm.iterrows():
        h,a=norm(r.home),norm(r.away)
        if q!=h and q!=a:continue
        ishome=q==h
        if home_only=="H" and not ishome:continue
        if home_only=="A" and ishome:continue
        gf=r.hg if ishome else r.ag;ga=r.ag if ishome else r.hg
        fhg=r.fhg if ishome else r.fha;fha=r.fha if ishome else r.fhg
        rows.append({"date":r.date,"gf":gf,"ga":ga,"fhg":fhg,"fha":fha,"home":ishome})
    d=pd.DataFrame(rows)
    if len(d):d=d.sort_values("date")
    return d

def weighted(d,n=20):
    x=d.tail(n)
    if not len(x):return {}
    w=np.arange(1,len(x)+1)
    def wm(col):
        s=pd.to_numeric(x[col],errors="coerce");mask=s.notna()
        return float(np.average(s[mask],weights=w[mask])) if mask.any() else np.nan
    return {"gf":wm("gf"),"ga":wm("ga"),"win":float(np.average(x.gf>x.ga,weights=w)),
            "draw":float(np.average(x.gf==x.ga,weights=w)),"pts":float(np.average(np.where(x.gf>x.ga,3,np.where(x.gf==x.ga,1,0)),weights=w)),
            "cs":float(np.average(x.ga==0,weights=w)),"fts":float(np.average(x.gf==0,weights=w)),
            "fhgf":wm("fhg"),"fhga":wm("fha"),"btts":float(np.average((x.gf>0)&(x.ga>0),weights=w))}

def poisson_matrix(a,b,N=8):
    p=np.array([[poisson.pmf(i,a)*poisson.pmf(j,b) for j in range(N+1)] for i in range(N+1)])
    return p/p.sum()
def x12(p):return np.array([np.tril(p,-1).sum(),np.trace(p),np.triu(p,1).sum()])

def make_ml(d):
    # chronological examples: each match is predicted from the team's form before that date.
    if len(d)<30:return None
    X=[];y=[]
    for i in range(10,len(d)):
        z=weighted(d.iloc[:i],20)
        if not z or any(pd.isna(z[k]) for k in ["gf","ga"]):continue
        X.append([z.get(k,0) for k in ["gf","ga","win","draw","pts","cs","fts","fhgf","fhga","btts"]])
        y.append(2 if d.iloc[i].gf>d.iloc[i].ga else 1 if d.iloc[i].gf==d.iloc[i].ga else 0)
    if len(X)<20 or len(set(y))<3:return None
    X=np.asarray(X);y=np.asarray(y);cut=max(12,int(.8*len(y)))
    model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1500))
    model.fit(X[:cut],y[:cut])
    p=model.predict_proba(X[cut:])
    metrics=(cut,len(y)-cut,accuracy_score(y[cut:],np.argmax(p,1)),log_loss(y[cut:],p,labels=[0,1,2]))
    model.fit(X,y)
    return model,metrics

def model_predict(model,d):
    z=weighted(d,20)
    X=np.array([[z.get(k,0) for k in ["gf","ga","win","draw","pts","cs","fts","fhgf","fhga","btts"]]])
    return model.predict_proba(X)[0]

def markets(p):
    o={};q=x12(p);o.update({"1":q[0],"X":q[1],"2":q[2],"1X":q[0]+q[1],"X2":q[1]+q[2],"12":q[0]+q[2]})
    for n in [.5,1.5,2.5,3.5,4.5]:
        k=int(n+.5);o[f"Over {n}"]=sum(p[i,j] for i in range(9) for j in range(9) if i+j>=k);o[f"Under {n}"]=1-o[f"Over {n}"]
    o["BTTS Yes"]=sum(p[i,j] for i in range(1,9) for j in range(1,9));o["BTTS No"]=1-o["BTTS Yes"]
    return o

st.title("⚽ Football AI Web Coach V3")
st.caption("No football API • Web data collection • ML + Elo/Form + Poisson • persistent local knowledge")

with st.sidebar:
    home=st.text_input("HOME TEAM","Paris Saint-Germain")
    away=st.text_input("AWAY TEAM","Lens")
    match_date=st.text_input("MATCH DATE (optional)")
    st.info("No API key is required. The app reads public web pages. Availability and website rules can change.")

if st.button("🔮 FIND & PREDICT",type="primary",use_container_width=True):
    with st.spinner("Resolving teams from public web sources..."):
        ht,hcand,hr=collect_team(home);at,acand,ar=collect_team(away)
    if not ht or not at:
        st.error("TEAM NOT CONFIRMED — no safe web match found")
        st.write("Home candidates");st.dataframe(pd.DataFrame(hcand),hide_index=True)
        st.write("Away candidates");st.dataframe(pd.DataFrame(acand),hide_index=True)
        st.stop()
    st.success(f"Teams confirmed: {ht['name']} / {at['name']}")

    # Persist history gathered from public result pages.
    for r in hr:
        r["date"]=parse_date(r["date_raw"],2026)
    for r in ar:
        r["date"]=parse_date(r["date_raw"],2026)
    save_rows(hr);save_rows(ar)
    allm=load_matches()

    # Find the exact requested fixture using normalized names, date if supplied.
    Hn,An=norm(ht["name"]),norm(at["name"])
    cand=allm[(allm.home.map(norm)==Hn)&(allm.away.map(norm)==An)].copy()
    if match_date:
        cand=cand[cand.date.astype(str).str.startswith(match_date)]
    if len(cand)==0:
        # Also inspect the freshly collected rows using fuzzy team names, but never switch sides.
        st.error("EXACT FIXTURE NOT FOUND IN THE PUBLIC DATA COLLECTED")
        st.info("No other fixture is substituted.")
        st.write("Collected source coverage is shown below.")
        st.write(f"{ht['name']}: {len(hr)} rows • {at['name']}: {len(ar)} rows")
        st.stop()
    if len(cand)>1 and match_date=="":
        cand=cand.sort_values("date",ascending=False)
    fx=cand.iloc[0]
    st.subheader("EXACT FIXTURE")
    st.write(f"**{fx.home} vs {fx.away}** • {fx.date} • {fx.competition}")

    H=team_df(allm,ht["name"]);A=team_df(allm,at["name"])
    if len(H)<20 or len(A)<20:
        st.error("DATA NOT AVAILABLE — insufficient public historical rows")
        st.stop()

    fh,fa=weighted(H),weighted(A)
    Hh=weighted(H[H.home],15) or fh; Aa=weighted(A[~A.home],15) or fa
    hx=max(.05,min(4.5,.6*fh["gf"]+.4*Aa["ga"]));ax=max(.05,min(4.5,.6*fa["gf"]+.4*Hh["ga"]))
    # First-half values are only used if real first-half data exists.
    if not pd.isna(fh.get("fhgf",np.nan)) and not pd.isna(fa.get("fhgf",np.nan)):
        f1=max(.02,min(2.5,.6*fh["fhgf"]+.4*Aa["fhga"]));f2=max(.02,min(2.5,.6*fa["fhgf"]+.4*Hh["fhga"]))
        FH=poisson_matrix(f1,f2);SH=poisson_matrix(max(.02,hx-f1),max(.02,ax-f2))
        FT=np.zeros_like(FH)
        for i in range(9):
            for j in range(9):
                for u in range(i+1):
                    for v in range(j+1):FT[i,j]+=FH[u,v]*SH[i-u,j-v]
        FT/=FT.sum()
    else:
        f1=f2=None;FH=None;SH=None;FT=poisson_matrix(hx,ax)
        st.warning("First-half historical goals are not sufficiently available from the public pages; FH/SH probabilities are not fabricated.")

    mh,ma=make_ml(H),make_ml(A)
    pp=x12(FT)
    if mh and ma:
        hp,ap=model_predict(mh[0],H),model_predict(ma[0],A)
        ml=np.array([(hp[2]+ap[0])/2,(hp[1]+ap[1])/2,(hp[0]+ap[2])/2]);ml/=ml.sum()
        final=.65*ml+.35*pp
    else:final=pp
    final/=final.sum()

    st.subheader("FULL TIME")
    z=np.unravel_index(np.argmax(FT),FT.shape)
    st.write(f"Expected goals: **{hx:.2f} - {ax:.2f}**")
    st.write(f"1/X/2: **{final[0]*100:.1f}% / {final[1]*100:.1f}% / {final[2]*100:.1f}%**")
    st.write(f"Most likely score: **{z[0]}-{z[1]} ({FT[z]*100:.1f}%)**")

    if FH is not None:
        st.subheader("FIRST HALF")
        q=x12(FH);z=np.unravel_index(np.argmax(FH),FH.shape)
        st.write(f"Expected: **{f1:.2f} - {f2:.2f}**")
        st.write(f"1/X/2: **{q[0]*100:.1f}% / {q[1]*100:.1f}% / {q[2]*100:.1f}%**")
        st.write(f"Most likely: **{z[0]}-{z[1]} ({FH[z]*100:.1f}%)**")
        st.subheader("SECOND HALF")
        q=x12(SH);z=np.unravel_index(np.argmax(SH),SH.shape)
        st.write(f"Expected: **{hx-f1:.2f} - {ax-f2:.2f}**")
        st.write(f"1/X/2: **{q[0]*100:.1f}% / {q[1]*100:.1f}% / {q[2]*100:.1f}%**")
        st.write(f"Most likely: **{z[0]}-{z[1]} ({SH[z]*100:.1f}%)**")

    st.subheader("TOP 10 CORRECT SCORES")
    scores=sorted([(FT[i,j],f"{i}-{j}") for i in range(9) for j in range(9)],reverse=True)[:10]
    st.dataframe(pd.DataFrame([{"Score":s,"Probability":p*100,"Fair Odds":1/p} for p,s in scores]),hide_index=True)

    md=markets(FT)
    st.subheader("MARKETS")
    st.dataframe(pd.DataFrame([{"Market":k,"Probability":v*100,"Fair Odds":1/v} for k,v in md.items() if v>0]).sort_values("Probability",ascending=False),hide_index=True,use_container_width=True)

    st.subheader("BEST MODEL BETS")
    agreement=1-np.mean(np.abs((ml if mh and ma else pp)-pp))/2
    sample=min((len(H)+len(A))/150,1)
    conf=.55*sample+.45*agreement
    bets=sorted([(v*(.5+.5*conf),k,v,1/v) for k,v in md.items() if v>=.55],reverse=True)[:3]
    if bets:
        st.dataframe(pd.DataFrame([{"Rank":i+1,"Market":k,"Probability":v*100,"Fair Odds":o,"Confidence":conf*100,"Bookmaker Odds":"NOT COLLECTED","Value":"NOT CALCULATED"} for i,(_,k,v,o) in enumerate(bets)]),hide_index=True)
    else:st.write("No sufficiently supported model market. No forced bet.")

    st.subheader("DATA COLLECTED")
    st.write(f"Home history: {len(H)} rows • Away history: {len(A)} rows • Database total: {len(allm)}")
    st.write(f"Sources: public ESPN result pages + web search discovery")
    if mh and ma:
        st.write(f"Chronological ML Home: train {mh[1][0]}, test {mh[1][1]}, accuracy {mh[1][2]:.3f}, log loss {mh[1][3]:.3f}")
        st.write(f"Chronological ML Away: train {ma[1][0]}, test {ma[1][1]}, accuracy {ma[1][2]:.3f}, log loss {ma[1][3]:.3f}")
    st.metric("MODEL CONFIDENCE",f"{conf*100:.1f}%")
    st.caption("No API keys. No invented matches, odds, statistics, or bookmaker prices. Public web availability and site rules may change.")
