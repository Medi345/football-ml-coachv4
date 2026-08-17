# Football AI Predictor V2
Uses https://api.football-data.org/v4 and X-Auth-Token.
Team resolver uses /teams with exact aliases and fuzzy matching, then confirms Team ID.
Exact fixture only; no replacement fixture. Chronological ML + Elo + Form + Poisson.
Deploy app.py on Streamlit Community Cloud.
