
import streamlit as st
import requests, json, re, math, time, base64, os
import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, log_loss

API = "https://api.football-data.org/v4"

st.set_page_config(page_title="Football ML Coach V4", page_icon="⚽", layout="wide")
st.markdown("""<style>
.block-container{max-width:1200px;padding-top:1rem}
@media(max-width:700px){.block-container{padding:.7rem}.stButton button{width:100%;min-height:3rem}}
</style>""", unsafe_allow_html=True)

DATA_FILE = "data/matches.json"

def secret(name, default=""):
    try:
        return st.secrets.get(name, default)
    except Exception:
        return os.getenv(name, default)

GH_TOKEN = secret("GITHUB_TOKEN")
GH_REPO = secret("GITHUB_REPO")
GH_BRANCH = secret("GITHUB_BRANCH", "main")

def gh_headers():
    return {
        "Authorization": f"Bearer {GH_TOKEN}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28"
    }

def gh_read(path):
    if not GH_TOKEN or not GH_REPO:
        return [], None
    url = f"https://api.github.com/repos/{GH_REPO}/contents/{path}?ref={GH_BRANCH}"
    try:
        r = requests.get(url, headers=gh_headers(), timeout=20)
        if r.status_code == 404:
            return [], None
        r.raise_for_status()
        j = r.json()
        return json.loads(base64.b64decode(j["content"]).decode("utf-8")), j.get("sha")
    except Exception as e:
        st.warning(f"Persistent storage read failed: {e}")
        return [], None

def gh_write(path, obj, sha=None):
    if not GH_TOKEN or not GH_REPO:
        return False
    raw = json.dumps(obj, ensure_ascii=False, indent=2)
    payload = {
        "message": f"Update {path}",
        "content": base64.b64encode(raw.encode()).decode(),
        "branch": GH_BRANCH
    }
    if sha:
        payload["sha"] = sha
    try:
        r = requests.put(
            f"https://api.github.com/repos/{GH_REPO}/contents/{path}",
            headers=gh_headers(), json=payload, timeout=30
        )
        r.raise_for_status()
        return True
    except Exception as e:
        st.error(f"Persistent storage write failed: {e}")
        return False

def load_matches():
    data, _ = gh_read(DATA_FILE)
    return data if isinstance(data, list) else []

def save_matches(matches):
    if not GH_TOKEN or not GH_REPO:
        st.warning("Persistent storage is not configured.")
        return False
    _, sha = gh_read(DATA_FILE)
    return gh_write(DATA_FILE, matches, sha)

def api(path, token, params=None):
    try:
        r = requests.get(
            API + path,
            headers={"X-Auth-Token": token},
            params=params,
            timeout=30
        )
        if r.status_code >= 400:
            return None, f"HTTP {r.status_code}: {r.text[:400]}"
        return r.json(), None
    except Exception as e:
        return None, str(e)

def norm(s):
    return re.sub(
        r"\s+", " ",
        re.sub(r"[^a-z0-9 ]", " ", str(s).lower().replace("-", " "))
    ).strip()

ALIASES = {
    "psg": ["paris saint germain", "paris saint-germain", "paris sg"],
    "paris saint germain": ["psg", "paris saint-germain", "paris sg"]
}

@st.cache_data(ttl=900, show_spinner=False)
def get_competitions(token):
    d, e = api("/competitions", token)
    return (d or {}).get("competitions", []), e

def resolve_team(query, token):
    wanted = {norm(query)} | {norm(x) for x in ALIASES.get(norm(query), [])}
    candidates = []
    for offset in range(0, 1000, 100):
        d, _ = api("/teams", token, {"limit": 100, "offset": offset})
        if not d:
            break
        teams = d.get("teams", [])
        if not teams:
            break
        for team in teams:
            vals = {
                norm(team.get("name")),
                norm(team.get("shortName")),
                norm(team.get("tla"))
            }
            if vals & wanted:
                candidates.append((100, team))
            elif any(
                v and any(v.startswith(q) or q.startswith(v) for q in wanted)
                for v in vals
            ):
                candidates.append((70, team))
        if len(teams) < 100:
            break
    if not candidates:
        return None, "Team not found"
    best_score = max(x[0] for x in candidates)
    best = [t for s, t in candidates if s == best_score]
    if len(best) != 1:
        return None, "Ambiguous team name"
    return best[0], None

def exact_fixture(home_id, away_id, token, date=None):
    params = {"status": "SCHEDULED", "limit": 100}
    if date:
        params["dateFrom"] = date
        params["dateTo"] = date
    d, e = api(f"/teams/{home_id}/matches", token, params)
    if not d:
        return None, e
    for m in sorted(d.get("matches", []), key=lambda x: x.get("utcDate", "")):
        if (
            m.get("homeTeam", {}).get("id") == home_id
            and m.get("awayTeam", {}).get("id") == away_id
            and (not date or m.get("utcDate", "")[:10] == date)
        ):
            return m, None
    return None, "EXACT FIXTURE NOT AVAILABLE"

def ingest_team_history(team_id, token):
    d, e = api(
        f"/teams/{team_id}/matches",
        token,
        {"status": "FINISHED", "limit": 100}
    )
    return (d or {}).get("matches", []), e

def normalize_match(m):
    ft = (m.get("score") or {}).get("fullTime") or {}
    ht = (m.get("score") or {}).get("halfTime") or {}
    if ft.get("home") is None or ft.get("away") is None:
        return None
    return {
        "id": m["id"],
        "utcDate": m.get("utcDate"),
        "competition": m.get("competition", {}).get("name"),
        "competition_code": m.get("competition", {}).get("code"),
        "home_id": m.get("homeTeam", {}).get("id"),
        "home_name": m.get("homeTeam", {}).get("name"),
        "away_id": m.get("awayTeam", {}).get("id"),
        "away_name": m.get("awayTeam", {}).get("name"),
        "fh_home": ht.get("home"),
        "fh_away": ht.get("away"),
        "ft_home": ft.get("home"),
        "ft_away": ft.get("away")
    }

def merge_matches(old, new):
    data = {int(x["id"]): x for x in old if "id" in x}
    for m in new:
        x = normalize_match(m)
        if x:
            data[int(x["id"])] = x
    return sorted(data.values(), key=lambda x: x.get("utcDate", ""))

def history(df, team_id):
    rows = []
    for _, m in df[(df.home_id == team_id) | (df.away_id == team_id)].iterrows():
        is_home = int(m.home_id) == int(team_id)
        gf, ga = (m.ft_home, m.ft_away) if is_home else (m.ft_away, m.ft_home)
        fhf, fha = (m.fh_home, m.fh_away) if is_home else (m.fh_away, m.fh_home)
        rows.append({
            "gf": gf, "ga": ga, "fhf": fhf, "fha": fha,
            "shf": gf - fhf, "sha": ga - fha,
            "venue": "home" if is_home else "away"
        })
    return pd.DataFrame(rows)

def weighted_mean(series):
    s = pd.Series(series).dropna()
    return float(np.average(s, weights=np.arange(1, len(s) + 1))) if len(s) else 0.0

def form(d, n=20, venue=None):
    if venue:
        d = d[d.venue == venue]
    d = d.tail(n)
    if d.empty:
        return {"n": 0, "gf": 0, "ga": 0, "fhf": 0, "fha": 0,
                "shf": 0, "sha": 0, "win": 0, "draw": 0, "cs": 0, "btts": 0}
    return {
        "n": len(d),
        "gf": weighted_mean(d.gf), "ga": weighted_mean(d.ga),
        "fhf": weighted_mean(d.fhf), "fha": weighted_mean(d.fha),
        "shf": weighted_mean(d.shf), "sha": weighted_mean(d.sha),
        "win": weighted_mean((d.gf > d.ga).astype(int)),
        "draw": weighted_mean((d.gf == d.ga).astype(int)),
        "cs": weighted_mean((d.ga == 0).astype(int)),
        "btts": weighted_mean(((d.gf > 0) & (d.ga > 0)).astype(int))
    }

def elo_replay(df):
    ratings = {}
    for _, m in df.sort_values(["utcDate", "id"]).iterrows():
        h, a = int(m.home_id), int(m.away_id)
        rh, ra = ratings.get(h, 1500), ratings.get(a, 1500)
        expected = 1 / (1 + 10 ** ((ra - (rh + 60)) / 400))
        actual = 1 if m.ft_home > m.ft_away else 0.5 if m.ft_home == m.ft_away else 0
        k = 20 * (1 + min(abs(m.ft_home - m.ft_away), 3) * 0.25)
        delta = k * (actual - expected)
        ratings[h], ratings[a] = rh + delta, ra - delta
    return ratings

def build_training(df):
    df = df.sort_values(["utcDate", "id"]).reset_index(drop=True)
    hist = {}
    elo = {}
    X, y = [], []

    for _, m in df.iterrows():
        h, a = int(m.home_id), int(m.away_id)
        H = pd.DataFrame(hist.get(h, []))
        A = pd.DataFrame(hist.get(a, []))

        if len(H) >= 5 and len(A) >= 5:
            HH = form(H, 10, "home") or form(H)
            AA = form(A, 10, "away") or form(A)
            H20, A20 = form(H, 20), form(A, 20)

            rh, ra = elo.get(h, 1500), elo.get(a, 1500)
            x = {"elo_diff": rh + 60 - ra, "elo_home": rh, "elo_away": ra}
            for k, v in H20.items(): x["H_" + k] = v
            for k, v in A20.items(): x["A_" + k] = v
            for k, v in HH.items(): x["HH_" + k] = v
            for k, v in AA.items(): x["AA_" + k] = v
            X.append(x)
            y.append(1 if m.ft_home > m.ft_away else 0 if m.ft_home == m.ft_away else 2)

        for tid, is_home in [(h, True), (a, False)]:
            gf, ga = (m.ft_home, m.ft_away) if is_home else (m.ft_away, m.ft_home)
            fhf, fha = (m.fh_home, m.fh_away) if is_home else (m.fh_away, m.fh_home)
            hist.setdefault(tid, []).append({
                "gf": gf, "ga": ga, "fhf": fhf, "fha": fha,
                "shf": gf - fhf, "sha": ga - fha,
                "venue": "home" if is_home else "away"
            })

        rh, ra = elo.get(h, 1500), elo.get(a, 1500)
        expected = 1 / (1 + 10 ** ((ra - (rh + 60)) / 400))
        actual = 1 if m.ft_home > m.ft_away else 0.5 if m.ft_home == m.ft_away else 0
        k = 20 * (1 + min(abs(m.ft_home - m.ft_away), 3) * 0.25)
        delta = k * (actual - expected)
        elo[h], elo[a] = rh + delta, ra - delta

    return pd.DataFrame(X), np.array(y), elo

def train_model(df):
    X, y, elo = build_training(df)
    if len(X) < 30:
        return None
    cut = max(20, int(len(X) * 0.8))
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        SGDClassifier(loss="log_loss", alpha=0.0005, random_state=42)
    )
    model.fit(X.iloc[:cut], y[:cut])
    metrics = {}
    if len(X) > cut:
        p = model.predict_proba(X.iloc[cut:])
        pred = model.classes_[np.argmax(p, axis=1)]
        metrics = {
            "training_matches": int(cut),
            "test_matches": int(len(X) - cut),
            "accuracy": float(accuracy_score(y[cut:], pred)),
            "log_loss": float(log_loss(y[cut:], p, labels=[0, 1, 2]))
        }
    model.fit(X, y)
    return {"model": model, "features": list(X.columns), "elo": elo, "metrics": metrics}

def poisson_matrix(home_xg, away_xg, n=8):
    z = np.outer(
        poisson.pmf(np.arange(n + 1), home_xg),
        poisson.pmf(np.arange(n + 1), away_xg)
    )
    return z / z.sum()

def outcome_probs(matrix):
    return np.array([
        np.tril(matrix, -1).sum(),
        np.trace(matrix),
        np.triu(matrix, 1).sum()
    ])

def combine_halves(first, second, n=8):
    out = np.zeros((n + 1, n + 1))
    for i in range(n + 1):
        for j in range(n + 1):
            for k in range(n + 1):
                for l in range(n + 1):
                    if i + k <= n and j + l <= n:
                        out[i+k, j+l] += first[i, j] * second[k, l]
    return out / out.sum()

# ---------------- UI ----------------
st.title("⚽ Football ML Coach V4")
st.caption("Persistent Knowledge Base • Continual ML • Elo • Form • Poisson • football-data.org v4")

with st.sidebar:
    st.header("MATCH")
    home = st.text_input("HOME_TEAM", "Paris Saint-Germain")
    away = st.text_input("AWAY_TEAM", "Lens")
    date = st.text_input("MATCH_DATE (optional)", "")
    token = st.text_input("football-data.org X-Auth-Token", type="password")
    update = st.button("UPDATE KNOWLEDGE BASE")
    predict = st.button("PREDICT EXACT FIXTURE", type="primary")

if not token:
    st.info("Enter your football-data.org token.")
    st.stop()

comps, err = get_competitions(token)
if err:
    st.error("API NOT AVAILABLE: " + str(err))
    st.stop()

st.write(f"API competitions visible to your account: **{len(comps)}**")

if update:
    with st.spinner("Collecting history and saving the knowledge base..."):
        ht, he = resolve_team(home, token)
        at, ae = resolve_team(away, token)
        if not ht or not at:
            st.error(f"TEAM RESOLUTION FAILED: {he or ae}")
        else:
            hm, _ = ingest_team_history(ht["id"], token)
            time.sleep(6.2)
            am, _ = ingest_team_history(at["id"], token)
            merged = merge_matches(load_matches(), hm + am)
            if save_matches(merged):
                st.success(f"Knowledge base saved: {len(merged)} matches.")
            else:
                st.warning("History collected, but persistent GitHub storage is not configured.")

if predict:
    ht, he = resolve_team(home, token)
    at, ae = resolve_team(away, token)
    if not ht or not at:
        st.error(f"TEAM RESOLUTION FAILED: {he or ae}")
        st.stop()

    fixture, fe = exact_fixture(ht["id"], at["id"], token, date or None)
    if not fixture:
        st.error("EXACT FIXTURE NOT AVAILABLE")
        st.stop()

    st.success("EXACT FIXTURE: YES")
    st.header(f"{fixture['homeTeam']['name']} vs {fixture['awayTeam']['name']}")
    st.write(
        f"Competition: {fixture.get('competition', {}).get('name')} | "
        f"Date: {fixture.get('utcDate')}"
    )

    df = pd.DataFrame(load_matches())
    if df.empty:
        st.warning("DATA NOT AVAILABLE. Press UPDATE KNOWLEDGE BASE first.")
        st.stop()

    for col in ["home_id", "away_id", "ft_home", "ft_away", "fh_home", "fh_away"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["home_id", "away_id", "ft_home", "ft_away"])
    state = train_model(df)

    if not state:
        st.warning(
            f"DATA NOT AVAILABLE: only {len(df)} stored matches. "
            "At least 30 usable chronological training rows are required."
        )
        st.stop()

    H = history(df, ht["id"])
    A = history(df, at["id"])
    HH = form(H, 10, "home")
    AA = form(A, 10, "away")
    if not HH["n"]: HH = form(H)
    if not AA["n"]: AA = form(A)
    H20, A20 = form(H, 20), form(A, 20)

    rh = state["elo"].get(ht["id"], 1500)
    ra = state["elo"].get(at["id"], 1500)
    x = {"elo_diff": rh + 60 - ra, "elo_home": rh, "elo_away": ra}
    for k, v in H20.items(): x["H_" + k] = v
    for k, v in A20.items(): x["A_" + k] = v
    for k, v in HH.items(): x["HH_" + k] = v
    for k, v in AA.items(): x["AA_" + k] = v

    X = pd.DataFrame([x]).reindex(columns=state["features"])
    ml = state["model"].predict_proba(X)[0]

    st.subheader("DATA COLLECTED")
    c1, c2 = st.columns(2)
    c1.write(
        f"**{ht['name']}** — {len(H)} matches | "
        f"W/D/L: {sum(H.gf > H.ga)}/{sum(H.gf == H.ga)}/{sum(H.gf < H.ga)}"
    )
    c2.write(
        f"**{at['name']}** — {len(A)} matches | "
        f"W/D/L: {sum(A.gf > A.ga)}/{sum(A.gf == A.ga)}/{sum(A.gf < A.ga)}"
    )

    h2h = df[
        ((df.home_id == ht["id"]) & (df.away_id == at["id"])) |
        ((df.home_id == at["id"]) & (df.away_id == ht["id"]))
    ]
    st.write(f"H2H matches available in stored data: **{len(h2h)}**")

    home_xg = max((HH["gf"] + AA["ga"]) / 2, 0.05)
    away_xg = max((AA["gf"] + HH["ga"]) / 2, 0.05)
    fh = poisson_matrix(
        max((HH["fhf"] + AA["fha"]) / 2, 0.01),
        max((AA["fhf"] + HH["fha"]) / 2, 0.01)
    )
    sh = poisson_matrix(
        max((HH["shf"] + AA["sha"]) / 2, 0.01),
        max((AA["shf"] + HH["sha"]) / 2, 0.01)
    )
    ft = combine_halves(fh, sh)
    pp = outcome_probs(ft)
    final = 0.65 * ml + 0.35 * pp
    final /= final.sum()

    st.subheader("FIRST HALF")
    fp = outcome_probs(fh)
    st.write({
        "Expected": f"{fh.sum(1) @ np.arange(9):.2f} - {fh.sum(0) @ np.arange(9):.2f}",
        "1": f"{fp[0]*100:.1f}%", "X": f"{fp[1]*100:.1f}%", "2": f"{fp[2]*100:.1f}%"
    })

    st.subheader("SECOND HALF")
    sp = outcome_probs(sh)
    st.write({
        "Expected": f"{sh.sum(1) @ np.arange(9):.2f} - {sh.sum(0) @ np.arange(9):.2f}",
        "1": f"{sp[0]*100:.1f}%", "X": f"{sp[1]*100:.1f}%", "2": f"{sp[2]*100:.1f}%"
    })

    st.subheader("FULL TIME")
    c1, c2, c3 = st.columns(3)
    c1.metric("HOME", f"{final[0]*100:.1f}%")
    c2.metric("DRAW", f"{final[1]*100:.1f}%")
    c3.metric("AWAY", f"{final[2]*100:.1f}%")
    st.write(f"Expected Goals: **{home_xg:.2f} - {away_xg:.2f}**")

    top = sorted(
        [(i, j, float(ft[i, j])) for i in range(9) for j in range(9)],
        key=lambda z: z[2], reverse=True
    )[:10]
    st.subheader("TOP CORRECT SCORES")
    st.dataframe(
        pd.DataFrame([
            {"Score": f"{i}-{j}", "Probability": p*100, "Fair Odds": 1/p}
            for i, j, p in top
        ]),
        use_container_width=True
    )

    total = np.zeros(17)
    for i in range(9):
        for j in range(9):
            total[i+j] += ft[i, j]

    markets = {
        "1": final[0], "X": final[1], "2": final[2],
        "1X": final[0] + final[1],
        "X2": final[1] + final[2],
        "12": final[0] + final[2],
        "BTTS Yes": sum(ft[i,j] for i in range(1,9) for j in range(1,9))
    }
    markets["BTTS No"] = 1 - markets["BTTS Yes"]
    for line in [0.5, 1.5, 2.5, 3.5, 4.5]:
        k = int(line + 0.5)
        markets[f"Over {line}"] = total[k:].sum()
        markets[f"Under {line}"] = total[:k].sum()

    md = pd.DataFrame([
        {"Market": k, "Probability": v, "Fair Odds": 1/v if v > 0 else np.inf}
        for k, v in markets.items()
    ])
    st.subheader("MARKETS")
    st.dataframe(md.sort_values("Probability", ascending=False), use_container_width=True)

    agreement = 1 - float(np.mean(np.abs(ml - pp)))
    confidence = 0.65 * agreement + 0.35 * min((len(H) + len(A)) / 60, 1)
    st.subheader("BEST BETS")
    st.write(f"Model confidence: **{confidence*100:.1f}%**")
    best = md.sort_values("Probability", ascending=False).head(3).copy()
    best["Bookmaker Odds"] = "NOT AVAILABLE"
    best["Value"] = "NOT CALCULATED"
    st.dataframe(best, use_container_width=True)

    st.subheader("MODEL VALIDATION")
    st.json(state["metrics"])

st.divider()
st.subheader("PERSISTENCE")
if GH_TOKEN and GH_REPO:
    st.success(f"Persistent GitHub storage enabled: {GH_REPO}")
else:
    st.warning(
        "Persistent storage is NOT enabled. Add GITHUB_TOKEN and GITHUB_REPO "
        "to Streamlit Secrets so the knowledge base survives restarts."
    )

st.caption("No unavailable fixture, odds, or statistics are fabricated.")
