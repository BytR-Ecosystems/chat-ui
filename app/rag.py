"""Document RAG: extract -> chunk -> embed (:8003) -> sqlite index -> search + rerank (:8004)."""

import asyncio
import io
import math
import re
import sqlite3
import time
from array import array
from contextlib import contextmanager
from pathlib import Path

import httpx

from . import config, store

# ── text extraction ──────────────────────────────────────────────────────────

TEXT_EXT = {".txt", ".md", ".markdown", ".rst", ".csv", ".tsv", ".json", ".yaml", ".yml",
            ".xml", ".html", ".htm", ".log", ".py", ".js", ".ts", ".c", ".cpp", ".h", ".hpp",
            ".java", ".ino", ".sh", ".bat", ".sql", ".ini", ".toml", ".srt", ".vtt"}


def extract_text(filename: str, data: bytes, mime: str = "") -> str:
    ext = Path(filename).suffix.lower()
    mime = (mime or "").lower()
    if ext == ".pdf" or mime == "application/pdf":
        return _extract_pdf(data)
    if ext == ".docx" or mime == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        return _extract_docx(data)
    if ext in TEXT_EXT or mime.startswith("text/"):
        return _decode(data)
    raise ValueError(f"kan tekst niet extraheren uit {ext or mime or 'onbekend bestand'}")


def _decode(data: bytes) -> str:
    for enc in ("utf-8", "utf-16", "latin-1"):
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    return data.decode("utf-8", errors="replace")


def _extract_pdf(data: bytes) -> str:
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    parts = []
    for page in reader.pages:
        try:
            parts.append(page.extract_text() or "")
        except Exception:
            parts.append("")
    return "\n\n".join(parts)


def _extract_docx(data: bytes) -> str:
    from docx import Document
    doc = Document(io.BytesIO(data))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            parts.append(" | ".join(c.text.strip() for c in row.cells))
    return "\n".join(parts)


# ── chunking ─────────────────────────────────────────────────────────────────

CHUNK_SIZE = 900
CHUNK_OVERLAP = 120


def chunk_text(text: str) -> list[str]:
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    paragraphs, buf = [], []
    size = 0
    for para in text.split("\n\n"):
        plen = len(para) + 2
        if buf and size + plen > CHUNK_SIZE:
            paragraphs.append("\n\n".join(buf))
            buf, size = [], 0
        while plen > CHUNK_SIZE * 2:  # giant paragraph without breaks: hard split lines
            chunk_lines, lsize = [], 0
            rest = para
            while rest:
                line, sep, rest2 = rest.partition("\n")
                if lsize + len(line) + 1 > CHUNK_SIZE and chunk_lines:
                    break
                chunk_lines.append(line + sep)
                lsize += len(line) + 1
                rest = rest2
            para = rest
            paragraphs.append("\n".join(chunk_lines))
            plen = len(para)
        buf.append(para)
        size += plen
    if buf:
        paragraphs.append("\n\n".join(buf))

    chunks = []
    for p in paragraphs:
        if len(p) <= CHUNK_SIZE * 1.2:
            chunks.append(p)
        else:
            for i in range(0, len(p), CHUNK_SIZE - CHUNK_OVERLAP):
                piece = p[i:i + CHUNK_SIZE]
                if piece.strip():
                    chunks.append(piece)
    return [c.strip() for c in chunks if len(c.strip()) > 20] or ([text[:CHUNK_SIZE]] if text.strip() else [])


# ── sqlite vector index ──────────────────────────────────────────────────────

def _db_path(pid):
    return str(store.project_dir(pid) / "index.db")


@contextmanager
def _connect(pid):
    store.touch(store.project_dir(pid))
    conn = sqlite3.connect(_db_path(pid), timeout=30)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.row_factory = sqlite3.Row
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_index(pid):
    with _connect(pid) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS docs(
            id TEXT PRIMARY KEY, name TEXT, size INTEGER, chunks INTEGER DEFAULT 0,
            status TEXT DEFAULT 'pending', error TEXT, created REAL)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS chunks(
            id INTEGER PRIMARY KEY AUTOINCREMENT, doc_id TEXT, idx INTEGER,
            text TEXT, vec BLOB)""")
        conn.execute("CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id)")


def add_doc(pid, doc_id, name, size):
    init_index(pid)
    with _connect(pid) as conn:
        conn.execute("INSERT INTO docs(id,name,size,created) VALUES(?,?,?,?)",
                     (doc_id, name, size, time.time()))


def doc_rows(pid) -> list[dict]:
    init_index(pid)
    with _connect(pid) as conn:
        rows = conn.execute("SELECT id,name,size,chunks,status,error,created FROM docs ORDER BY created").fetchall()
    return [dict(r) for r in rows]


def delete_doc(pid, doc_id):
    init_index(pid)
    with _connect(pid) as conn:
        conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
        conn.execute("DELETE FROM docs WHERE id=?", (doc_id,))
    invalidate_cache(pid)
    try:
        (store.project_dir(pid) / "docs" / doc_id).unlink(missing_ok=True)
    except Exception:
        pass


def indexed_chunk_count(pid) -> int:
    try:
        with _connect(pid) as conn:
            return conn.execute("SELECT count(*) c FROM chunks").fetchone()["c"]
    except sqlite3.OperationalError:
        return 0


def index_chunks(pid, doc_id, texts, vectors):
    init_index(pid)
    with _connect(pid) as conn:
        conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
        for i, (t, v) in enumerate(zip(texts, vectors)):
            conn.execute("INSERT INTO chunks(doc_id,idx,text,vec) VALUES(?,?,?,?)",
                         (doc_id, i, t, array("f", v).tobytes()))
        conn.execute("UPDATE docs SET status='ready', chunks=?, error=NULL WHERE id=?", (len(texts), doc_id))
    invalidate_cache(pid)


def set_doc_status(pid, doc_id, status, error=None):
    init_index(pid)
    with _connect(pid) as conn:
        conn.execute("UPDATE docs SET status=?, error=? WHERE id=?", (status, error, doc_id))


# ── embedding + rerank clients ───────────────────────────────────────────────

async def embed(texts: list[str]) -> list[list[float]]:
    out = []
    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0)) as client:
        for i in range(0, len(texts), 12):
            batch = [t[:2000] for t in texts[i:i + 12]]
            for attempt in range(3):
                try:
                    r = await client.post(config.EMBED_URL + "/v1/embeddings",
                                          json={"model": config.EMBED_MODEL, "input": batch})
                    r.raise_for_status()
                    data = sorted(r.json()["data"], key=lambda d: d["index"])
                    out.extend([d["embedding"] for d in data])
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    await asyncio.sleep(1 + attempt)
    return out


async def rerank(query: str, docs: list[str], top_n: int) -> list[tuple[int, float]]:
    """Returns [(index, score)] sorted desc. Falls back to cosine-only order on failure."""
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0)) as client:
            r = await client.post(config.RERANK_URL + "/v1/rerank", json={
                "model": config.RERANK_MODEL,
                "query": query[:2000],
                "documents": [d[:2000] for d in docs],
                "top_n": min(top_n, len(docs)),
            })
            r.raise_for_status()
            results = r.json().get("results", [])
            return [(res["index"], res.get("relevance_score", 0.0)) for res in results]
    except Exception:
        return [(i, 1.0 - i * 0.001) for i in range(min(top_n, len(docs)))]


# ── search (vector -> rerank) ────────────────────────────────────────────────

_cache: dict[str, tuple[int, object]] = {}  # pid -> (rowid_watermark, matrix)


def invalidate_cache(pid):
    _cache.pop(pid, None)


def _load_matrix(pid):
    with _connect(pid) as conn:
        row = conn.execute("SELECT max(rowid) m FROM chunks").fetchone()
        watermark = row["m"] or 0
        key = (pid, watermark)
        if pid in _cache and _cache[pid][0] == watermark:
            return _cache[pid][1]
        rows = conn.execute("SELECT c.id, d.name, c.idx, c.text, c.vec FROM chunks c JOIN docs d ON d.id=c.doc_id ORDER BY c.rowid").fetchall()
    if not rows:
        _cache[pid] = (watermark, None)
        return None
    dim = len(rows[0]["vec"]) // 4
    ids, names, idxs, texts, vecs = [], [], [], [], []
    for r in rows:
        v = array("f")
        v.frombytes(r["vec"])
        ids.append(r["id"]); names.append(r["name"]); idxs.append(r["idx"])
        texts.append(r["text"]); vecs.append(v)
    matrix = {"ids": ids, "names": names, "idxs": idxs, "texts": texts, "vecs": vecs, "dim": dim}
    _cache[pid] = (watermark, matrix)
    return matrix


def _cosine(a, b) -> float:
    dot = 0.0; na = 0.0; nb = 0.0
    for x, y in zip(a, b):
        dot += x * y; na += x * x; nb += y * y
    if na <= 0 or nb <= 0:
        return 0.0
    return dot / math.sqrt(na * nb)


async def search(pid: str, query: str, k: int | None = None) -> list[dict]:
    k = k or config.RETRIEVE_TOP_K
    if indexed_chunk_count(pid) == 0:
        return []
    qv = (await embed([query]))[0]
    matrix = _load_matrix(pid)
    if not matrix:
        return []
    scored = sorted(
        ((i, _cosine(qv, v)) for i, v in enumerate(matrix["vecs"])),
        key=lambda t: t[1], reverse=True,
    )[: config.RETRIEVE_CANDIDATES]
    if not scored:
        return []
    cand_texts = [matrix["texts"][ix] for ix, _ in scored]
    ranked = await rerank(query, cand_texts, k)
    out = []
    for ci, score in ranked:
        _, cos = scored[ci]
        i = scored[ci][0]
        out.append({
            "doc": matrix["ids"][i],
            "doc_name": matrix["names"][i],
            "chunk": matrix["idxs"][i],
            "text": matrix["texts"][i],
            "score": round(score, 4),
            "cosine": round(cos, 4),
        })
    return out


async def index_document(pid: str, doc_id: str, filename: str, data: bytes, mime: str = ""):
    """Background task: extract, chunk, embed, store."""
    try:
        set_doc_status(pid, doc_id, "indexing")
        text = extract_text(filename, data, mime)
        chunks = chunk_text(text)
        if not chunks:
            set_doc_status(pid, doc_id, "error", "bestand bevat geen leesbare tekst")
            return
        vectors = await embed(chunks)
        index_chunks(pid, doc_id, chunks, vectors)
    except Exception as e:
        try:
            set_doc_status(pid, doc_id, "error", str(e)[:300])
        except Exception:
            pass
