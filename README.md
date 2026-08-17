# Football AI Web Coach V3

No football-data.org/API-Football/API key is required.
The app discovers teams through public web search, then collects publicly accessible match-result pages and stores them in SQLite.

Features:
- Team alias + fuzzy matching with safety checks
- Exact home/away fixture check; no replacement fixture
- Persistent local knowledge base
- Chronological Logistic Regression ML
- Elo-style rating and weighted form
- Poisson score model
- First/second half only when real FH data is available
- Full-time prediction mathematically from the Poisson model
- Markets and fair odds
- No invented bookmaker odds

Important: this is a web-scraping system, not an official data feed. Public websites can change their HTML, rate-limit requests, require consent, or prohibit automated access. The app therefore fails safely instead of inventing data. For production-scale reliability, licensed feeds are preferable.

Deploy app.py + requirements.txt on Streamlit Community Cloud.
