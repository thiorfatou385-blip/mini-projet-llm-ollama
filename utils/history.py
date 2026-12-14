"""Gestion de l'historique : liste de messages, export TXT et sauvegarde SQLite."""

import sqlite3
from datetime import datetime

import config


class ChatHistory:
    """Historique d'une conversation (hors prompt système)."""

    def __init__(self) -> None:
        self.messages: list[dict] = []

    def add(self, role: str, content: str) -> None:
        self.messages.append({"role": role, "content": content})

    def pop_last(self) -> None:
        if self.messages:
            self.messages.pop()

    def reset(self) -> None:
        self.messages.clear()

    def to_api_messages(self, system_prompt: str) -> list[dict]:
        """Messages à envoyer à Ollama, prompt système en tête."""
        msgs = [{"role": "system", "content": system_prompt}] if system_prompt.strip() else []
        return msgs + self.messages

    def __len__(self) -> int:
        return len(self.messages)


def export_txt(history: ChatHistory, model: str) -> str:
    """Retourne la conversation au format texte."""
    lines = [f"Conversation — modèle : {model} — {datetime.now():%Y-%m-%d %H:%M}", ""]
    for m in history.messages:
        who = "Utilisateur" if m["role"] == "user" else "Assistant"
        lines.append(f"[{who}]\n{m['content']}\n")
    return "\n".join(lines)


# ---------- SQLite (bonus) ----------

def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(config.DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS conversations (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               title TEXT NOT NULL,
               model TEXT NOT NULL,
               created_at TEXT NOT NULL)"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS messages (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
               role TEXT NOT NULL,
               content TEXT NOT NULL)"""
    )
    return conn


def save_conversation(history: ChatHistory, model: str) -> int:
    """Enregistre la conversation et retourne son identifiant."""
    first_user = next((m["content"] for m in history.messages if m["role"] == "user"), "Sans titre")
    title = first_user[:50]
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO conversations (title, model, created_at) VALUES (?, ?, ?)",
            (title, model, datetime.now().isoformat(timespec="seconds")),
        )
        conv_id = cur.lastrowid
        conn.executemany(
            "INSERT INTO messages (conversation_id, role, content) VALUES (?, ?, ?)",
            [(conv_id, m["role"], m["content"]) for m in history.messages],
        )
    return conv_id


def list_conversations() -> list[tuple]:
    """Retourne [(id, titre, modèle, date)], du plus récent au plus ancien."""
    with _connect() as conn:
        return conn.execute(
            "SELECT id, title, model, created_at FROM conversations ORDER BY id DESC"
        ).fetchall()


def load_conversation(conv_id: int) -> ChatHistory:
    history = ChatHistory()
    with _connect() as conn:
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY id",
            (conv_id,),
        ).fetchall()
    for role, content in rows:
        history.add(role, content)
    return history
