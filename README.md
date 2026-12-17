# NSE & BSE FII / DII Most-Traded Shares Dashboard

A Python + Streamlit dashboard for tracking:
1. **Daily FII/FPI vs. DII Cash Market Net Flows**
2. **Most Traded Stocks by Large / Institutional Deals (NSE & BSE)** with **Deal-Flow Bias** (`Bullish Flow`, `Bearish Flow`, `Two-Way / Churn`)
3. **Promoter Pledges & Unpledges (NSE & BSE)** with date-range filtering
4. **Live LTP, Day Change (%), and `▲`/`▼` Indicators** across every stock table

---

## Deploy to Streamlit Community Cloud

### 1. Push This Project to a GitHub Repository
Make sure you do **not** upload `.venv/`, `__pycache__/`, or `.pytest_cache/` (already excluded in `.gitignore`). Keep `data/nse_dashboard.db` (1.3 MB) so the cloud app starts pre-loaded with snapshots.

- **Option A — GitHub Web UI (no Git CLI needed):**
  1. Create a new repository on [github.com/new](https://github.com/new) (e.g., `nse-bse-fii-dii-dashboard`).
  2. Click **uploading an existing file** and upload all files/folders **except** `.venv`, `__pycache__`, and `.pytest_cache` (remember to include `requirements.txt`, `.streamlit/config.toml`, and `data/nse_dashboard.db`).
- **Option B — Using Git CLI (after installing Git):**
  ```powershell
  cd "C:\Users\Yadavendra Singh\.gemini\antigravity\scratch\nse-fii-dii-dashboard"
  git init
  git add .
  git commit -m "Initial NSE & BSE FII/DII dashboard"
  git branch -M main
  git remote add origin https://github.com/<your-username>/<your-repo>.git
  git push -u origin main
  ```

### 2. Deploy on Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub** (or private).
3. Select your repository and branch (`main`), and set **Main file path** to `app.py`.
4. Open **Advanced settings** and set **Python version** to **3.12**.
5. Click **Deploy!**.

### Cloud Deployment Caveats
- **Ephemeral filesystem:** Streamlit Community Cloud resets local SQLite edits whenever the container sleeps or redeploys. Keep `data/nse_dashboard.db` updated in GitHub (or use the sidebar **Upload Bulk / Block CSV** for ad-hoc sessions).
- **NSE Cloud IP blocking:** `nseindia.com` frequently returns `403 Forbidden` to cloud datacenter IPs (AWS/GCP). BSE quotes/deals and Yahoo Finance quotes normally work from cloud IPs; for NSE deals on Community Cloud, you can upload NSE CSVs via the sidebar or push refreshed snapshots from your local `fetch_data.py`.

---

## Local Setup (Windows)

```powershell
cd "C:\Users\Yadavendra Singh\.gemini\antigravity\scratch\nse-fii-dii-dashboard"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

### Fetch Latest Data via CLI
```powershell
.\.venv\Scripts\python.exe fetch_data.py --exchange all --pledge-days 30
```
