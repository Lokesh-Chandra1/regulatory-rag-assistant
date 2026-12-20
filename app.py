"""Regulatory RAG Assistant: fully local, SQLite-backed, scope-isolated document retrieval."""
from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import sys
from collections import Counter
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
DATABASE = Path(os.environ.get("REGULATORY_RAG_DB", ROOT / "data" / "regulatory_rag.db"))
DATA_DIR = Path(os.environ.get("REGULATORY_RAG_DATA_DIR", ROOT / "data" / "sample"))
MODEL = os.environ.get("LOCAL_LLM_MODEL", "qwen2.5:3b")
from document_memory import refresh_scope


def db() -> sqlite3.Connection:
    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection

SAMPLE_SCOPES = [
    ("Capital Adequacy", "Capital ratios, buffers and leverage concepts from sample regulatory filings.", "capital-adequacy"),
    ("Liquidity", "Liquidity coverage and funding concepts from sample regulatory filings.", "liquidity"),
    ("Operational Risk", "Operational risk events, controls and loss concepts from sample regulatory filings.", "operational-risk"),
]


def init_database() -> None:
    """Create the local SQLite catalogue and seed generic sample scopes on first run."""
    DATABASE.parent.mkdir(parents=True, exist_ok=True)
    schema = (ROOT / "database_schema.sql").read_text(encoding="utf-8")
    with db() as connection:
        connection.executescript(schema)
        if connection.execute("SELECT COUNT(*) FROM Assistants").fetchone()[0]:
            return
        for order, (name, description, folder) in enumerate(SAMPLE_SCOPES, start=1):
            cursor = connection.execute(
                "INSERT INTO Assistants (name, description, architecture_path, source_folder, display_order) VALUES (?, ?, '', ?, ?)",
                (name, description, str(DATA_DIR / folder), order),
            )
            connection.execute(
                "INSERT INTO Assistant_Reports (assistant_id, report_name, description, url, is_know_more, display_order) VALUES (?, ?, ?, NULL, 1, 1)",
                (cursor.lastrowid, f"Ask about {name.lower()}", "Ask a free-text question; retrieval is limited to this scope's local sample documents."),
            )


def row_dict(row: sqlite3.Row | None) -> dict | None:
    return dict(row) if row else None


def terms(value: str) -> set[str]:
    return set(re.findall(r"[a-z0-9][a-z0-9-]{1,}", value.lower()))


def assistants() -> list[dict]:
    with db() as connection:
        return [dict(row) for row in connection.execute("SELECT * FROM Assistants ORDER BY display_order, id")]


def assistant(assistant_id: int) -> dict | None:
    with db() as connection:
        return row_dict(connection.execute("SELECT * FROM Assistants WHERE id = ?", (assistant_id,)).fetchone())


def reports(assistant_id: int) -> list[dict]:
    with db() as connection:
        return [dict(row) for row in connection.execute("SELECT * FROM Assistant_Reports WHERE assistant_id = ? ORDER BY display_order, id", (assistant_id,))]


def report(assistant_id: int, report_id: int) -> dict | None:
    with db() as connection:
        return row_dict(connection.execute("SELECT * FROM Assistant_Reports WHERE id = ? AND assistant_id = ?", (report_id, assistant_id)).fetchone())


def search(question: str, chunks: list[dict], limit: int = 4) -> list[dict]:
    query = terms(question)
    if not query or not chunks:
        return []
    frequencies = Counter()
    for chunk in chunks:
        frequencies.update(terms(chunk["text"] + " " + chunk["source_file"]))
    average = sum(len(terms(chunk["text"])) for chunk in chunks) / len(chunks)
    ranked: list[tuple[float, dict]] = []
    for chunk in chunks:
        count = Counter(re.findall(r"[a-z0-9][a-z0-9-]{1,}", chunk["text"].lower()))
        length, score = sum(count.values()), 0.0
        for token in query:
            if count[token]:
                idf = math.log(1 + (len(chunks) - frequencies[token] + 0.5) / (frequencies[token] + 0.5))
                score += idf * (count[token] * 2) / (count[token] + 1.2 * (0.25 + 0.75 * length / max(average, 1)))
        if score:
            ranked.append((score, chunk))
    return [chunk for _, chunk in sorted(ranked, key=lambda item: item[0], reverse=True)[:limit]]


def ollama_available() -> tuple[bool, str]:
    try:
        with urlopen("http://127.0.0.1:11434/api/tags", timeout=3) as response:
            installed = {item["name"] for item in json.loads(response.read()).get("models", [])}
        return (MODEL in installed or any(name.startswith(f"{MODEL}:") for name in installed), "")
    except Exception as error:
        return False, str(error)


def ensure_local_model() -> tuple[bool, str]:
    """Check the local Ollama model is present; never installs anything itself."""
    return ollama_available()


def synthesize(team: dict, question: str, matches: list[dict]) -> tuple[str, str]:
    evidence = "\n\n".join(f"{chunk['source_file']} — {chunk['source_unit']}, excerpt {chunk['chunk_number']}\n{chunk['text']}" for chunk in matches)
    prompt = f"""You are the {team['name']} Assistant. Answer only from the scope-specific local evidence below.
Write a helpful, concise response in your own words. Do not invent facts, do not rely on outside knowledge, and say if the evidence does not answer the question. This is demonstration research support, not legal advice.

Question: {question}
Local evidence:
{evidence}
"""
    try:
        payload = json.dumps({"model": MODEL, "prompt": prompt, "stream": False, "options": {"temperature": 0.1}}).encode("utf-8")
        request = Request("http://127.0.0.1:11434/api/generate", data=payload, headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=120) as response:
            return json.loads(response.read())["response"].strip(), evidence
    except Exception as error:
        return f"The local model is unavailable ({error}). Review the scope-limited excerpts below.", evidence


def ask(team: dict, question: str) -> dict:
    folder = Path(team["source_folder"])
    if not folder.is_absolute():
        folder = ROOT / folder
    chunks, error = refresh_scope(team["name"], folder)
    if error:
        return {"message": error, "evidence": "", "sources": []}
    matches = search(question, chunks)
    if not matches:
        return {"message": f"I could not find grounded evidence for that in the {team['name']} source folder.", "evidence": "", "sources": []}
    message, evidence = synthesize(team, question, matches)
    return {"message": message, "evidence": evidence, "sources": [f"{chunk['source_file']} ({chunk['source_unit']})" for chunk in matches]}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-cache")  # demo UI: always serve fresh pages
        super().end_headers()

    def do_GET(self) -> None:
        parts = [unquote(part) for part in urlparse(self.path).path.split("/") if part]
        if parts == ["api", "assistants"]:
            return self.send_json({"assistants": assistants()})
        if len(parts) == 3 and parts[:2] == ["api", "assistants"]:
            try:
                team = assistant(int(parts[2]))
            except ValueError:
                team = None
            if not team:
                return self.send_error(404, "Assistant not found")
            return self.send_json({"assistant": team, "reports": reports(team["id"])})
        return super().do_GET()

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/conversation":
            return self.send_error(404)
        try:
            length = int(self.headers.get("Content-Length", "0")); payload = json.loads(self.rfile.read(length))
            team = assistant(int(payload.get("assistant_id")))
            if not team:
                return self.send_error(404, "Assistant not found")
            report_id, question = payload.get("report_id"), str(payload.get("message", "")).strip()
            if report_id:
                selected = report(team["id"], int(report_id))
                if not selected:
                    response = {"message": "This report is unavailable.", "evidence": "", "sources": []}
                elif selected["is_know_more"]:
                    response = {"message": "Ask a question below and I will search only this scope's local source folder.", "evidence": "", "sources": []}
                else:
                    response = {"message": selected["description"], "url": selected["url"], "evidence": "", "sources": []}
            elif question:
                response = ask(team, question)
            else:
                response = {"message": "Select a report or ask a question.", "evidence": "", "sources": []}
            self.send_json({"response": response})
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self.send_error(400, f"Invalid request: {error}")

    def send_json(self, payload: object) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200); self.send_header("Content-Type", "application/json; charset=utf-8"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)


if __name__ == "__main__":
    available, reason = ensure_local_model()
    if not available:
        print(f"Ollama model '{MODEL}' is unavailable: {reason}\nInstall Ollama, then run: ollama pull {MODEL}", file=sys.stderr)
        raise SystemExit(1)
    init_database()
    print("Regulatory RAG Assistant running locally at http://127.0.0.1:8080")
    ThreadingHTTPServer(("127.0.0.1", 8080), Handler).serve_forever()
