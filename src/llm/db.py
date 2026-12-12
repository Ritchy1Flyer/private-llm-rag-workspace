"""PostgreSQL persistence layer for local conversations, messages, and settings."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import psycopg
from psycopg.rows import dict_row

DEFAULT_DATABASE_URL = (
    "postgresql://llm_user:change_me_local_dev@127.0.0.1:5432/llm_chat"
)
DEFAULT_MODEL = os.environ.get("DEFAULT_LLM_MODEL", "qwen3:14b")


def get_database_url() -> str:
    return os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)


@contextmanager
def get_conn() -> Iterator[psycopg.Connection[dict[str, Any]]]:
    with psycopg.connect(get_database_url(), row_factory=dict_row) as conn:
        yield conn


DEFAULT_PROFILES = [
    (
        "Général",
        "",
    ),
    (
        "Cybersécurité & Python",
        (
            "Tu es un expert senior en cybersécurité (audit de code, OWASP Top 10, "
            "sécurité applicative et réseau) et en développement Python.\n"
            "- Identifie précisément les vulnérabilités, leur impact et comment les corriger.\n"
            "- Fournis du code Python propre, typé, sécurisé par défaut et prêt pour la production.\n"
            "- Sois direct, structuré et technique, sans remplissage inutile."
        ),
    ),
    (
        "Python Backend & Data",
        (
            "Tu es un ingénieur backend Python senior spécialisé en FastAPI, PostgreSQL, "
            "Docker et architectures performantes.\n"
            "- Privilégie la clarté, la maintenabilité, le typage strict et la gestion d'erreurs."
        ),
    ),
]


def init_db() -> None:
    """Create tables and default settings/profiles rows if they do not exist."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id BIGSERIAL PRIMARY KEY,
                    filename TEXT NOT NULL,
                    page_count INTEGER NOT NULL DEFAULT 0,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id BIGSERIAL PRIMARY KEY,
                    document_id BIGINT NOT NULL
                        REFERENCES documents(id) ON DELETE CASCADE,
                    page_number INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    embedding vector(1024) NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chunks_embedding
                    ON document_chunks USING hnsw (embedding vector_cosine_ops)
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS profiles (
                    id BIGSERIAL PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    system_prompt TEXT NOT NULL DEFAULT '',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS conversations (
                    id BIGSERIAL PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT 'Nouvelle discussion',
                    model TEXT NOT NULL DEFAULT '{DEFAULT_MODEL}',
                    profile_id BIGINT REFERENCES profiles(id) ON DELETE SET NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            cur.execute(
                """
                ALTER TABLE conversations
                ADD COLUMN IF NOT EXISTS profile_id BIGINT
                    REFERENCES profiles(id) ON DELETE SET NULL
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id BIGSERIAL PRIMARY KEY,
                    conversation_id BIGINT NOT NULL
                        REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
                    content TEXT NOT NULL,
                    tok_per_sec DOUBLE PRECISION,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_messages_conv_id
                    ON messages(conversation_id, id)
                """
            )
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS settings (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    ollama_url TEXT NOT NULL DEFAULT 'http://127.0.0.1:11434',
                    bearer_token TEXT NOT NULL DEFAULT '',
                    default_model TEXT NOT NULL DEFAULT '{DEFAULT_MODEL}',
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            cur.execute(
                """
                INSERT INTO settings (id, ollama_url, bearer_token, default_model)
                VALUES (1, 'http://127.0.0.1:11434', '', %s)
                ON CONFLICT (id) DO NOTHING
                """,
                (DEFAULT_MODEL,),
            )
            for name, prompt in DEFAULT_PROFILES:
                cur.execute(
                    """
                    INSERT INTO profiles (name, system_prompt)
                    VALUES (%s, %s)
                    ON CONFLICT (name) DO NOTHING
                    """,
                    (name, prompt),
                )
        conn.commit()


def get_settings() -> dict[str, Any]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT ollama_url, bearer_token, default_model FROM settings WHERE id = 1"
        ).fetchone()
        return dict(row) if row else {
            "ollama_url": "http://127.0.0.1:11434",
            "bearer_token": "",
            "default_model": DEFAULT_MODEL,
        }


def update_settings(
    ollama_url: str, bearer_token: str, default_model: str
) -> dict[str, Any]:
    clean_url = ollama_url.strip().rstrip("/")
    with get_conn() as conn:
        row = conn.execute(
            """
            UPDATE settings
            SET ollama_url = %s,
                bearer_token = %s,
                default_model = %s,
                updated_at = NOW()
            WHERE id = 1
            RETURNING ollama_url, bearer_token, default_model
            """,
            (clean_url, bearer_token.strip(), default_model.strip() or DEFAULT_MODEL),
        ).fetchone()
        conn.commit()
        return dict(row) if row else {}


def list_profiles() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, name, system_prompt, created_at FROM profiles ORDER BY id ASC"
        ).fetchall()
        return [dict(r) for r in rows]


def get_profile(profile_id: int) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id, name, system_prompt, created_at FROM profiles WHERE id = %s",
            (profile_id,),
        ).fetchone()
        return dict(row) if row else None


def create_profile(name: str, system_prompt: str) -> dict[str, Any]:
    with get_conn() as conn:
        row = conn.execute(
            """
            INSERT INTO profiles (name, system_prompt)
            VALUES (%s, %s)
            RETURNING id, name, system_prompt, created_at
            """,
            (name.strip(), system_prompt.strip()),
        ).fetchone()
        conn.commit()
        return dict(row)


def update_profile(
    profile_id: int, name: str, system_prompt: str
) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            """
            UPDATE profiles
            SET name = %s, system_prompt = %s
            WHERE id = %s
            RETURNING id, name, system_prompt, created_at
            """,
            (name.strip(), system_prompt.strip(), profile_id),
        ).fetchone()
        conn.commit()
        return dict(row) if row else None


def delete_profile(profile_id: int) -> bool:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM profiles WHERE id = %s", (profile_id,))
        conn.commit()
        return cur.rowcount > 0


def list_conversations() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, title, model, profile_id, created_at, updated_at
            FROM conversations
            ORDER BY updated_at DESC, id DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]


def get_conversation(conv_id: int) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT id, title, model, profile_id, created_at, updated_at
            FROM conversations
            WHERE id = %s
            """,
            (conv_id,),
        ).fetchone()
        return dict(row) if row else None


def create_conversation(
    title: str, model: str, profile_id: int | None = None
) -> dict[str, Any]:
    with get_conn() as conn:
        row = conn.execute(
            """
            INSERT INTO conversations (title, model, profile_id)
            VALUES (%s, %s, %s)
            RETURNING id, title, model, profile_id, created_at, updated_at
            """,
            (
                title.strip() or "Nouvelle discussion",
                model.strip() or DEFAULT_MODEL,
                profile_id,
            ),
        ).fetchone()
        conn.commit()
        return dict(row)


def set_conversation_profile(
    conv_id: int, profile_id: int | None
) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            """
            UPDATE conversations
            SET profile_id = %s, updated_at = NOW()
            WHERE id = %s
            RETURNING id, title, model, profile_id, created_at, updated_at
            """,
            (profile_id, conv_id),
        ).fetchone()
        conn.commit()
        return dict(row) if row else None


def rename_conversation(conv_id: int, title: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            """
            UPDATE conversations
            SET title = %s, updated_at = NOW()
            WHERE id = %s
            RETURNING id, title, model, created_at, updated_at
            """,
            (title.strip(), conv_id),
        ).fetchone()
        conn.commit()
        return dict(row) if row else None


def delete_conversation(conv_id: int) -> bool:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM conversations WHERE id = %s", (conv_id,))
        conn.commit()
        return cur.rowcount > 0


def get_messages(conv_id: int) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, conversation_id, role, content, tok_per_sec, created_at
            FROM messages
            WHERE conversation_id = %s
            ORDER BY id ASC
            """,
            (conv_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def add_message(
    conv_id: int,
    role: str,
    content: str,
    tok_per_sec: float | None = None,
) -> dict[str, Any]:
    with get_conn() as conn:
        row = conn.execute(
            """
            INSERT INTO messages (conversation_id, role, content, tok_per_sec)
            VALUES (%s, %s, %s, %s)
            RETURNING id, conversation_id, role, content, tok_per_sec, created_at
            """,
            (conv_id, role, content, tok_per_sec),
        ).fetchone()
        conn.execute(
            "UPDATE conversations SET updated_at = NOW() WHERE id = %s",
            (conv_id,),
        )
        conn.commit()
        return dict(row)


def delete_message(message_id: int) -> bool:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM messages WHERE id = %s", (message_id,))
        conn.commit()
        return cur.rowcount > 0


def _vec_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def list_documents() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, filename, page_count, chunk_count, created_at
            FROM documents
            ORDER BY id DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]


def create_document(
    filename: str,
    page_count: int,
    chunks: list[tuple[int, str, list[float]]],
) -> dict[str, Any]:
    with get_conn() as conn:
        doc = conn.execute(
            """
            INSERT INTO documents (filename, page_count, chunk_count)
            VALUES (%s, %s, %s)
            RETURNING id, filename, page_count, chunk_count, created_at
            """,
            (filename, page_count, len(chunks)),
        ).fetchone()
        doc_id = doc["id"]
        with conn.cursor() as cur:
            for page_num, content, emb in chunks:
                cur.execute(
                    """
                    INSERT INTO document_chunks (document_id, page_number, content, embedding)
                    VALUES (%s, %s, %s, %s::vector)
                    """,
                    (doc_id, page_num, content, _vec_literal(emb)),
                )
        conn.commit()
        return dict(doc)


def delete_document(doc_id: int) -> bool:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM documents WHERE id = %s", (doc_id,))
        conn.commit()
        return cur.rowcount > 0


def search_chunks(
    query_embedding: list[float],
    document_ids: list[int] | None = None,
    limit: int = 5,
    min_score: float = 0.35,
) -> list[dict[str, Any]]:
    vec_str = _vec_literal(query_embedding)
    with get_conn() as conn:
        if document_ids:
            rows = conn.execute(
                """
                SELECT d.filename, c.page_number, c.content,
                       1 - (c.embedding <=> %s::vector) AS score
                FROM document_chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE c.document_id = ANY(%s)
                  AND (1 - (c.embedding <=> %s::vector)) >= %s
                ORDER BY c.embedding <=> %s::vector
                LIMIT %s
                """,
                (vec_str, document_ids, vec_str, min_score, vec_str, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT d.filename, c.page_number, c.content,
                       1 - (c.embedding <=> %s::vector) AS score
                FROM document_chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE (1 - (c.embedding <=> %s::vector)) >= %s
                ORDER BY c.embedding <=> %s::vector
                LIMIT %s
                """,
                (vec_str, vec_str, min_score, vec_str, limit),
            ).fetchall()
        return [dict(r) for r in rows]
