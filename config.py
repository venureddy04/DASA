
MONGO_URI =''
MONGO_DB  = "dasa_db"
# ── Groq API (LLaMA-3) ────────────────────────────────────────────────────────
GROQ_API_KEY = ''
GROQ_MODEL   = ""
# ── Gmail SMTP (OTP emails) ───────────────────────────────────────────────────
MAIL_SERVER   = "smtp.gmail.com"
MAIL_PORT     = 587
MAIL_USERNAME =''
MAIL_PASSWORD = ''
MAIL_FROM     = MAIL_USERNAME
# ── Flask ─────────────────────────────────────────────────────────────────────
SECRET_KEY         =''
UPLOAD_FOLDER      = "uploads"
MAX_CONTENT_LENGTH = 16 * 1024 * 1024   # 16 MB
# ── Web Scraping ──────────────────────────────────────────────────────────────
SCRAPE_TIMEOUT = 15