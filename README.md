# DASA — Distributed Agents for Smart Analytics

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment variables

Edit `config.py` directly or set environment variables:

```bash
set GROQ_API_KEY=gsk_your_groq_api_key_here
set MAIL_USERNAME=your_gmail@gmail.com
set MAIL_PASSWORD=xxxx xxxx xxxx xxxx
set MONGO_URI=mongodb://localhost:27017/
```

### 3. Start MongoDB

Make sure MongoDB is running locally on port 27017, or update `MONGO_URI` in `config.py` with your MongoDB Atlas connection string.

### 4. Run

```bash
python app.py
```

Open: **http://localhost:5000**

---

## File Structure

```
dasa/
├── app.py              # Flask routes: landing, dashboard, history, run, results
├── config.py           # All settings: MongoDB, Groq, Gmail, Flask
├── auth.py             # Auth blueprint: signup, signin, OTP, reset password
├── agents.py           # All 12 DASA agents + run_pipeline orchestrator
├── requirements.txt    # Python dependencies
├── templates/
│   ├── landing.html    # Public landing page (hero, features, agents, team, footer)
│   ├── auth.html       # Sign up / Sign in / Forgot password / OTP / Reset
│   ├── dashboard.html  # Post-login: upload form, agent overview, recent runs
│   ├── history.html    # Full run history with search
│   └── results.html    # Full 12-agent results with expandable cards
└── static/
    └── style.css       # Complete UI stylesheet
```

---

## Gmail App Password (for OTP)

1. Enable 2FA on your Google account
2. Go to: https://myaccount.google.com/apppasswords
3. Create an App Password for "Mail"
4. Use the 16-character password as `MAIL_PASSWORD`

---

## 12 Agent Pipeline

| #     | Agent                 | Technology                  |
| ----- | --------------------- | --------------------------- |
| 1     | Data Ingestion        | LLaMA-3 via Groq            |
| 2     | Data Cleaning         | pandas + LLaMA-3            |
| 3     | Feature Engineering   | pandas + LLaMA-3            |
| 4     | Anomaly Detection     | IsolationForest + LLaMA-3   |
| 5     | Prediction            | scipy stats + LLaMA-3       |
| **6** | **Classification**    | **XGBoost** (only ML agent) |
| 7     | Root Cause Analysis   | LLaMA-3                     |
| 8     | NLP Query             | LLaMA-3                     |
| 9     | Graph Topology        | LLaMA-3                     |
| 10    | Statistical Testing   | scipy + LLaMA-3             |
| 11    | Drift Detection       | PSI + KS-test + LLaMA-3     |
| 12    | Web Scraping + Report | BeautifulSoup + LLaMA-3     |

---

## Target Venues

- IEEE TNNLS
- ACM SIGKDD
- IJCAI
- Elsevier Information Fusion
