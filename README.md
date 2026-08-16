# Football ML Coach V4 — Persistent Continual Learning

This version fixes the Streamlit Cloud local-storage problem.

For persistent knowledge, add these Streamlit Secrets:
GITHUB_TOKEN = "your GitHub token"
GITHUB_REPO = "Medi345/football-ml-coach"
GITHUB_BRANCH = "main"

The football-data.org token is entered only in the app.

The app stores collected match history in `data/matches.json` in the GitHub repository and rebuilds its chronological ML state after restarts.

Do not commit any API token or GitHub token to the repository.
