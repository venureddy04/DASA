"""app.py — DASA Flask Application"""
import json, os, uuid
from datetime import datetime

import pandas as pd
from flask import (Flask, Response, flash, jsonify, redirect,
                   render_template, request, session, url_for)
from pymongo import MongoClient

from config import (MAX_CONTENT_LENGTH, MONGO_DB, MONGO_URI,
                    SECRET_KEY, UPLOAD_FOLDER)
from auth import auth_bp, login_required
from agents import run_pipeline, run_scrape_only, _llm

app = Flask(__name__)
app.secret_key = SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

_db  = MongoClient(MONGO_URI)[MONGO_DB]
runs = _db["pipeline_runs"]

app.register_blueprint(auth_bp)


@app.route("/")
def landing():
    return render_template("landing.html")


@app.route("/dashboard")
@login_required
def dashboard():
    recent = list(runs.find({"user_email": session["user_email"]},
        {"_id":0,"run_id":1,"filename":1,"project_title":1,"num_rows":1,"num_cols":1,"created_at":1}
    ).sort("created_at",-1).limit(6))
    total = runs.count_documents({"user_email": session["user_email"]})
    return render_template("dashboard.html", history=recent, total_runs=total)


@app.route("/history")
@login_required
def history():
    all_runs = list(runs.find({"user_email": session["user_email"]},
        {"_id":0,"run_id":1,"filename":1,"project_title":1,"notes":1,
         "num_rows":1,"num_cols":1,"created_at":1}
    ).sort("created_at",-1))
    return render_template("history.html", runs=all_runs)


@app.route("/run", methods=["POST"])
@login_required
def run_agents():
    file          = request.files.get("dataset")
    scrape_url    = request.form.get("scrape_url", "").strip()
    project_title = request.form.get("project_title", "").strip()
    notes         = request.form.get("notes", "").strip()

    if not file or file.filename == "":
        flash("Please upload a dataset file.", "error")
        return redirect(url_for("dashboard"))

    fname = file.filename.lower()
    try:
        if fname.endswith(".csv"):    df = pd.read_csv(file)
        elif fname.endswith((".xlsx",".xls")): df = pd.read_excel(file)
        elif fname.endswith(".json"): df = pd.read_json(file)
        else:
            flash("Unsupported format. Use CSV, Excel, or JSON.", "error")
            return redirect(url_for("dashboard"))
    except Exception as e:
        flash(f"Could not read file: {e}", "error")
        return redirect(url_for("dashboard"))

    if df.empty:
        flash("File is empty.", "error")
        return redirect(url_for("dashboard"))

    try:
        results = run_pipeline(df, scrape_url=scrape_url)
    except Exception as e:
        flash(f"Pipeline error: {e}", "error")
        return redirect(url_for("dashboard"))

    run_id = str(uuid.uuid4())[:8].upper()
    serial = []
    for r in results:
        row = {}
        for k, v in r.items():
            try: json.dumps(v); row[k] = v
            except: row[k] = str(v)
        serial.append(row)

    runs.insert_one({
        "run_id": run_id, "user_email": session["user_email"],
        "user_name": session["user_name"], "filename": file.filename,
        "project_title": project_title or file.filename, "notes": notes,
        "scrape_url": scrape_url, "num_rows": int(df.shape[0]),
        "num_cols": int(df.shape[1]), "results": serial, "created_at": datetime.utcnow(),
    })
    return redirect(url_for("results", run_id=run_id))


@app.route("/scrape-only", methods=["POST"])
@login_required
def scrape_only():
    url = request.form.get("url", "").strip()
    if not url or not url.startswith("http"):
        return jsonify({"error": "Invalid URL"}), 400
    result = run_scrape_only(url)
    return jsonify(result)


@app.route("/nlp-query", methods=["POST"])
@login_required
def nlp_query():
    question = request.json.get("question", "")
    context  = request.json.get("context", "")
    if not question:
        return jsonify({"error": "No question"}), 400
    answer = _llm(
        "You are DASA NLP Query Agent. Answer concisely about the dataset.",
        f"Context:\n{context[:2000]}\n\nQuestion: {question}",
        max_tokens=300
    )
    return jsonify({"answer": answer})


@app.route("/results/<run_id>")
@login_required
def results(run_id):
    run = runs.find_one({"run_id": run_id, "user_email": session["user_email"]})
    if not run:
        flash("Run not found.", "error")
        return redirect(url_for("history"))
    run["_id"] = str(run["_id"])
    return render_template("results.html", run=run)


@app.route("/delete-run/<run_id>", methods=["POST"])
@login_required
def delete_run(run_id):
    runs.delete_one({"run_id": run_id, "user_email": session["user_email"]})
    flash("Run deleted.", "info")
    return redirect(url_for("history"))


@app.route("/download-csv/<run_id>")
@login_required
def download_csv(run_id):
    run = runs.find_one({"run_id": run_id, "user_email": session["user_email"]},
                         {"results": 1})
    if not run:
        return "Not found", 404
    csv_data = ""
    for r in run.get("results", []):
        if r.get("agent") == 12 and r.get("clean_csv"):
            csv_data = r["clean_csv"]
            break
    if not csv_data:
        return "No cleaned CSV available", 404
    return Response(csv_data, mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment;filename=dasa_cleaned_{run_id}.csv"})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)