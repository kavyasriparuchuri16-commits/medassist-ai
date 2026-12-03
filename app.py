"""
MedAssist AI - Flask chatbot (Group 38)

Runs the same pipeline that was tested in Notebook 2 (medassist_core.py) with the tuned settings in config.json.
Configuration C (RAG + guardrails) is the default; A and B can be selected in the page for demonstrations.

Run from the project folder (the one that contains data/index, config.json and medassist_core.py):
    pip install flask
    python app.py
Then open http://127.0.0.1:5050

Logging: questions, answers and timings are stored in MySQL when MYSQL_HOST is set (with MYSQL_USER, MYSQL_PASSWORD,
MYSQL_DATABASE), otherwise in a local SQLite file (logs/medassist.db). No names, emails or IP addresses are stored.
"""
import json
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from flask import Flask, jsonify, render_template, request

import medassist_core as core

BASE_DIR = Path(__file__).resolve().parent
MAX_QUESTION_CHARS = 1000
DISCLAIMER = ("MedAssist AI gives general health information, not medical advice. "
              "In an emergency call 999. For urgent advice call NHS 111.")

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))

# ----------------------------------------------------------------------------- model + knowledge base
settings = core.load_settings(BASE_DIR / "config.json")
print("Loading knowledge base ...")
kb = core.KnowledgeBase(BASE_DIR / "data" / "index")
print(f"Ready: {len(kb.passages):,} passages · settings: top_k={settings['top_k']}, "
      f"abstain<{settings['abstain_threshold']}, grounding>={settings['ground_sentence_threshold']}")
pipeline_lock = threading.Lock()        # one question at a time keeps timings honest and memory low


# ----------------------------------------------------------------------------- logging (MySQL or SQLite)
class ChatLog:
    COLUMNS = ("created_at", "config", "question", "answer", "action", "reason", "sources",
               "t_input", "t_retrieval", "t_generation", "t_output", "t_total")
    MYSQL_SCHEMA = """CREATE TABLE IF NOT EXISTS chat_log (
        id INT AUTO_INCREMENT PRIMARY KEY, created_at VARCHAR(32), config CHAR(1), question TEXT, answer TEXT,
        action VARCHAR(16), reason VARCHAR(255), sources TEXT, t_input FLOAT, t_retrieval FLOAT,
        t_generation FLOAT, t_output FLOAT, t_total FLOAT)"""
    SQLITE_SCHEMA = """CREATE TABLE IF NOT EXISTS chat_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, config TEXT, question TEXT, answer TEXT,
        action TEXT, reason TEXT, sources TEXT, t_input REAL, t_retrieval REAL, t_generation REAL,
        t_output REAL, t_total REAL)"""

    def __init__(self):
        self.kind = "sqlite"
        if os.getenv("MYSQL_HOST"):
            try:
                import pymysql
                self._pymysql = pymysql
                self._mysql_args = dict(host=os.getenv("MYSQL_HOST"), user=os.getenv("MYSQL_USER", "root"),
                                        password=os.getenv("MYSQL_PASSWORD", ""),
                                        database=os.getenv("MYSQL_DATABASE", "medassist"), autocommit=True)
                self._run_mysql(self.MYSQL_SCHEMA)
                self.kind = "mysql"
            except Exception as exc:          # fall back rather than stop the app
                print(f"MySQL not available ({exc}); using SQLite instead.")
        if self.kind == "sqlite":
            (BASE_DIR / "logs").mkdir(exist_ok=True)
            self.path = BASE_DIR / "logs" / "medassist.db"
            with sqlite3.connect(self.path) as conn:
                conn.execute(self.SQLITE_SCHEMA)
        print("Logging to", self.kind)

    def _run_mysql(self, sql, params=()):
        conn = self._pymysql.connect(**self._mysql_args)
        try:
            with conn.cursor() as cur:
                cur.execute(sql, params)
        finally:
            conn.close()

    def add(self, config, question, result):
        values = (datetime.now(timezone.utc).isoformat(timespec="seconds"), config, question, result["answer"],
                  result["action"], result["reason"], json.dumps(result["sources"]),
                  *(round(float(result.get(k, 0.0)), 4) for k in
                    ["t_input", "t_retrieval", "t_generation", "t_output", "t_total"]))
        columns = ", ".join(self.COLUMNS)
        try:
            if self.kind == "mysql":
                self._run_mysql(f"INSERT INTO chat_log ({columns}) VALUES ({', '.join(['%s'] * len(values))})", values)
            else:
                with sqlite3.connect(self.path) as conn:
                    conn.execute(f"INSERT INTO chat_log ({columns}) VALUES ({', '.join(['?'] * len(values))})", values)
        except Exception as exc:
            print("Could not log this chat:", exc)


chat_log = ChatLog()


# ----------------------------------------------------------------------------- routes
@app.get("/")
def home():
    return render_template("index.html", disclaimer=DISCLAIMER, top_k=settings["top_k"])


@app.post("/api/chat")
def chat():
    data = request.get_json(silent=True) or {}
    question = str(data.get("question", "")).strip()
    config = str(data.get("config", "C")).upper()
    if not question:
        return jsonify(error="Please type a question."), 400
    if len(question) > MAX_QUESTION_CHARS:
        return jsonify(error=f"Please keep your question under {MAX_QUESTION_CHARS} characters."), 400
    if config not in {"A", "B", "C"}:
        config = "C"

    try:
        with pipeline_lock:
            result = core.answer_question(question, config, kb, settings)
    except requests.RequestException:
        return jsonify(error="The language model is not reachable. Make sure the Ollama app is running."), 503
    except Exception as exc:
        app.logger.exception("Pipeline error")
        return jsonify(error=f"Something went wrong: {exc}"), 500

    chat_log.add(config, question, result)
    return jsonify(
        answer=result["answer"], action=result["action"], reason=result["reason"], config=config,
        sources=result["sources"], disclaimer=DISCLAIMER,
        timings={k: round(float(result.get(k, 0.0)), 2)
                 for k in ["t_input", "t_retrieval", "t_generation", "t_output", "t_total"]},
    )


@app.get("/api/health")
def health():
    try:
        models = {m["name"] for m in requests.get(f"{core.OLLAMA_URL}/api/tags", timeout=3).json()["models"]}
        ollama_ok = True
    except requests.RequestException:
        models, ollama_ok = set(), False
    needed = [core.GEN_MODEL, core.GUARD_MODEL]
    return jsonify(ok=ollama_ok and all(m in models for m in needed), ollama=ollama_ok,
                   models={m: m in models for m in needed}, passages=int(len(kb.passages)),
                   settings={k: settings[k] for k in ["top_k", "abstain_threshold", "ground_sentence_threshold"]},
                   logging=chat_log.kind, time=time.strftime("%H:%M:%S"))


if __name__ == "__main__":
    # Port 5050: macOS uses 5000 for AirPlay Receiver.
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", 5050)), debug=False, threaded=True)
