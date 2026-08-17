# Football AI Predictor V1

A mobile-friendly Streamlit/PWA-style football prediction app.

## Data
- football-data.org v4 for teams, fixtures and historical matches.
- Optional odds connector: The Odds API v4. It is NOT required for model predictions.

## Required
Create a football-data.org token and enter it in the app.

## Optional odds
Enter a real Odds API key to display bookmaker odds. Without it the app explicitly reports bookmaker odds as unavailable and only shows model-implied fair odds.

## Deploy on Streamlit Community Cloud
1. Upload `app.py` and `requirements.txt` to GitHub.
2. Create a Streamlit Community Cloud app.
3. Select `app.py`.
4. Open the generated URL on your phone.
5. Use the browser menu -> Add to Home screen.

The model uses chronological training rather than a random split. It combines Logistic Regression ML with Poisson score probabilities and an Elo-style rating. It does not invent unavailable data.
