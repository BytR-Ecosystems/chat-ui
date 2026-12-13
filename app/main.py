"""
chat-ui — classroom chat with projects, artifacts and semantic document search.

Access model: internal LAN always allowed; outside the LAN only the instructor token.
Documents uploaded to a project are chunked, embedded (:8003) and stored in a local
sqlite vector index; retrieval uses cosine similarity + rerank (:8004). Long sessions
are compacted with an LLM summary instead of stuffing everything into the context.
"""

import asyncio
import base64
import json
import mimetypes
import time
import uuid
from pathlib import Path

import httpx
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import aibom, auth, config, rag, store

app = FastAPI()
app.include_router(aibom.router)
STATIC_DIR = Path(__file__).parent / "static"


@app.exception_handler(ValueError)
async def _value_error_handler(request: Request, exc: ValueError):
    return JSONResponse({"detail": str(exc)}, status_code=400)
app.mount(f"{config.BASE_PATH}/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_session_locks: dict[str, asyncio.Lock] = {}

# ── LLM endpoint resolution: gateway first (reachable from the container),
#    direct vLLM as fallback; probed and cached for 60 s ─────────────────────
_llm_cache: dict = {"base": None, "headers": {}, "ts": 0.0}

async def _llm_endpoint() -> tuple[str, dict]:
    """Return (base_url_incl_/v1, headers) for the first reachable LLM backend."""
    import time as _t
    if _llm_cache["base"] and _t.time() - _llm_cache["ts"] < 60:
        return _llm_cache["base"], _llm_cache["headers"]
    cands = [
        (config.GATEWAY_URL, {"Authorization": "Bearer " + config.gateway_token()}),
        (config.VLLM_URL.rstrip("/") + "/v1", {}),
    ]
    for base, hdrs in cands:
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(5.0, connect=3.0)) as client:
                r = await client.get(base + "/models", headers=hdrs)
                if r.status_code == 200:
                    _llm_cache.update(base=base, headers=hdrs, ts=_t.time())
                    return base, hdrs
        except Exception:
            continue
    return config.VLLM_URL.rstrip("/") + "/v1", {}


def _lock(key: str) -> asyncio.Lock:
    return _session_locks.setdefault(key, asyncio.Lock())


def _j(data) -> JSONResponse:
    return JSONResponse(json.loads(json.dumps(data, default=str)))


def _require_project(pid: str) -> dict:
    p = store.get_project(pid)
    if not p:
        raise HTTPException(status_code=404, detail="project niet gevonden")
    return p


# ── auth pages ───────────────────────────────────────────────────────────────

@app.get(f"{config.BASE_PATH}/login", response_class=HTMLResponse)
async def login_page(next: str = f"{config.BASE_PATH}/"):
    html = (STATIC_DIR / "login.html").read_text()
    return HTMLResponse(html.replace("{{NEXT}}", next))


@app.post(f"{config.BASE_PATH}/login")
async def login_submit(request: Request):
    form = await request.form()
    token = str(form.get("password", "")).strip()
    next_url = str(form.get("next", f"{config.BASE_PATH}/"))
    if not next_url.startswith(config.BASE_PATH):
        next_url = f"{config.BASE_PATH}/"
    label = auth._validate_bearer(token)
    if not label or not auth.is_instructor(label):
        return RedirectResponse(f"{config.BASE_PATH}/login?error=1&next={next_url}", status_code=303)
    resp = RedirectResponse(next_url, status_code=303)
    resp.set_cookie(config.COOKIE, auth.make_cookie(label), httponly=True,
                    samesite="lax", max_age=86400 * config.COOKIE_DAYS)
    return resp


@app.get(f"{config.BASE_PATH}/logout")
async def logout():
    resp = RedirectResponse(f"{config.BASE_PATH}/login", status_code=303)
    resp.delete_cookie(config.COOKIE)
    return resp


@app.get(config.BASE_PATH, response_class=HTMLResponse)
@app.get(f"{config.BASE_PATH}/", response_class=HTMLResponse)
async def index(request: Request):
    try:
        ident = auth.authenticate(request)
    except HTTPException:
        return RedirectResponse(f"{config.BASE_PATH}/login?next={config.BASE_PATH}/", status_code=303)
    html = (STATIC_DIR / "index.html").read_text()
    html = html.replace("{{LABEL}}", ident["label"])
    html = html.replace("{{MODEL}}", config.CHAT_MODEL)
    html = html.replace("{{BASE_PATH}}", config.BASE_PATH)
    html = html.replace("{{ACCESS}}", "lan" if ident["lan"] else "token")
    return HTMLResponse(html)


@app.get(f"{config.BASE_PATH}/api/whoami")
async def whoami(request: Request):
    ident = auth.authenticate(request)
    return {"label": ident["label"], "lan": ident["lan"], "ip": auth.client_ip(request)}


# ── projects ─────────────────────────────────────────────────────────────────

@app.get(f"{config.BASE_PATH}/api/projects")
async def projects_list(request: Request):
    auth.authenticate(request)
    return {"projects": store.list_projects()}


@app.post(f"{config.BASE_PATH}/api/projects")
async def projects_create(request: Request):
    ident = auth.authenticate(request)
    body = await request.json()
    return _j(store.create_project(body.get("name", ""), ident["label"]))


@app.patch(f"{config.BASE_PATH}/api/projects/{{pid}}")
async def projects_rename(pid: str, request: Request):
    _require_project(pid)
    auth.authenticate(request)
    body = await request.json()
    return _j(store.rename_project(pid, body.get("name", "")))


@app.delete(f"{config.BASE_PATH}/api/projects/{{pid}}")
async def projects_delete(pid: str, request: Request):
    _require_project(pid)
    auth.authenticate(request)
    store.delete_project(pid)
    return {"ok": True}


# ── sessions ─────────────────────────────────────────────────────────────────

@app.get(f"{config.BASE_PATH}/api/projects/{{pid}}/sessions")
async def sessions_list(pid: str, request: Request):
    _require_project(pid)
    auth.authenticate(request)
    return {"sessions": store.list_sessions(pid)}


@app.post(f"{config.BASE_PATH}/api/projects/{{pid}}/sessions")
async def sessions_create(pid: str, request: Request):
    _require_project(pid)
    auth.authenticate(request)
    body = await request.json() if request.headers.get("content-type", "").startswith("application/json") else {}
    s = store.create_session(pid, body.get("title", ""), body.get("model", ""))
    return _j({"id": s["id"], "title": s["title"], "messages": []})


@app.get(f"{config.BASE_PATH}/api/projects/{{pid}}/sessions/{{sid}}")
async def session_get(pid: str, sid: str, request: Request):
    _require_project(pid)
    auth.authenticate(request)
    s = store.load_session(pid, sid)
    if not s:
        raise HTTPException(status_code=404, detail="sessie niet gevonden")
    for m in s.get("messages", []):
        _expand_refs_for_ui(m, pid, sid)
    return _j(s)


@app.delete(f"{config.BASE_PATH}/api/projects/{{pid}}/sessions/{{sid}}")
async def session_delete(pid: str, sid: str, request: Request):
    _require_project(pid)
    auth.authenticate(request)
    store.delete_session(pid, sid)
    return {"ok": True}


@app.post(f"{config.BASE_PATH}/api/projects/{{pid}}/sessions/{{sid}}/compact")
async def session_compact(pid: str, sid: str, request: Request):
    _require_project(pid)
    auth.authenticate(request)
    async with _lock(sid):
        s = store.load_session(pid, sid)
        if not s:
            raise HTTPException(status_code=404, detail="sessie niet gevonden")
        did = await _compact_session(pid, s, s.get("model") or config.CHAT_MODEL, force=True)
    return {"ok": True, "compacted": did, "summary_upto": s.get("summary_upto", 0)}


# ── documents & search ───────────────────────────────────────────────────────

@app.get(f"{config.BASE_PATH}/api/projects/{{pid}}/docs")
async def docs_list(pid: str, request: Request):
    _require_project(pid)
    auth.authenticate(request)
    return {"docs": rag.doc_rows(pid)}


@app.post(f"{config.BASE_PATH}/api/projects/{{pid}}/docs")
async def docs_upload(pid: str, request: Request, file: UploadFile = File(...)):
    _require_project(pid)
    auth.authenticate(request)
    data = await file.read()
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Bestand te groot (max {config.MAX_UPLOAD_MB} MB)")
    doc_id = store.new_id("d")
    doc_dir = store.project_dir(pid) / "docs"
    store.touch(doc_dir)
    ext = Path(file.filename or "").suffix.lower()[:10]
    (doc_dir / f"{doc_id}{ext}").write_bytes(data)
    rag.add_doc(pid, doc_id, file.filename or doc_id, len(data))
    asyncio.create_task(rag.index_document(pid, doc_id, file.filename or "", data,
                                           file.content_type or ""))
    return {"id": doc_id, "name": file.filename, "status": "pending"}


@app.delete(f"{config.BASE_PATH}/api/projects/{{pid}}/docs/{{doc_id}}")
async def docs_delete(pid: str, doc_id: str, request: Request):
    _require_project(pid)
    auth.authenticate(request)
    rag.delete_doc(pid, doc_id)
    return {"ok": True}


@app.post(f"{config.BASE_PATH}/api/projects/{{pid}}/search")
async def search_docs(pid: str, request: Request):
    _require_project(pid)
    auth.authenticate(request)
    body = await request.json()
    query = body.get("query", "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="query ontbreekt")
    k = max(1, min(int(body.get("k", config.RETRIEVE_TOP_K)), 20))
    return {"results": await rag.search(pid, query, k)}


# ── artifacts ────────────────────────────────────────────────────────────────

@app.get(f"{config.BASE_PATH}/api/projects/{{pid}}/artifacts")
async def artifacts_list(pid: str, request: Request):
    _require_project(pid)
    auth.authenticate(request)
    return {"artifacts": store.list_artifacts(pid)}


@app.post(f"{config.BASE_PATH}/api/projects/{{pid}}/artifacts")
async def artifacts_save(pid: str, request: Request):
    _require_project(pid)
    auth.authenticate(request)
    body = await request.json()
    name = store.sanitize_filename(body.get("filename", ""))
    content = str(body.get("content", ""))
    if len(content) > 5_000_000:
        raise HTTPException(status_code=413, detail="Artefact te groot")
    path = store.unique_artifact_path(pid, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return {"name": str(path.relative_to(store.artifacts_dir(pid))), "size": len(content.encode())}


@app.get(f"{config.BASE_PATH}/api/projects/{{pid}}/artifacts/{{name:path}}")
async def artifact_get(pid: str, name: str, request: Request):
    _require_project(pid)
    auth.authenticate(request)
    path = store.artifact_path(pid, name)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="artefact niet gevonden")
    mime = mimetypes.guess_type(name)[0] or "text/plain"
    disposition = "inline" if request.query_params.get("download") != "1" else "attachment"
    return FileResponse(path, media_type=mime,
                        headers={"Content-Disposition": f'{disposition}; filename="{path.name}"'})


@app.delete(f"{config.BASE_PATH}/api/projects/{{pid}}/artifacts/{{name:path}}")
async def artifact_delete(pid: str, name: str, request: Request):
    _require_project(pid)
    auth.authenticate(request)
    path = store.artifact_path(pid, name)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="artefact niet gevonden")
    path.unlink()
    return {"ok": True}


# ── attachments (images stored per session) ──────────────────────────────────

@app.get(f"{config.BASE_PATH}/api/att/{{pid}}/{{sid}}/{{name}}")
async def attachment_get(pid: str, sid: str, name: str, request: Request):
    _require_project(pid)
    auth.authenticate(request)
    path = store.attachment_path(pid, sid, name)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="bijlage niet gevonden")
    mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
    return FileResponse(path, media_type=mime)


# ── misc kept from previous version ──────────────────────────────────────────

@app.get(f"{config.BASE_PATH}/api/models")
async def list_models(request: Request):
    auth.authenticate(request)
    async with httpx.AsyncClient(timeout=5.0) as client:
        try:
            base, hdrs = await _llm_endpoint()
            r = await client.get(base + "/models", headers=hdrs)
            return JSONResponse(r.json())
        except Exception:
            return JSONResponse({"data": [{"id": config.CHAT_MODEL}]})


@app.post(f"{config.BASE_PATH}/api/upload")
async def upload_preview(request: Request, file: UploadFile = File(...)):
    """Ephemeral upload for chat attachments: returns a data_url for preview/send."""
    auth.authenticate(request)
    data = await file.read()
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Bestand te groot (max {config.MAX_UPLOAD_MB} MB)")
    mime = file.content_type or mimetypes.guess_type(file.filename or "")[0] or "application/octet-stream"
    b64 = base64.b64encode(data).decode()
    return JSONResponse({
        "filename": file.filename, "mime": mime, "is_image": mime.startswith("image/"),
        "size": len(data), "data_url": f"data:{mime};base64,{b64}", "b64": b64,
    })


@app.get(f"{config.BASE_PATH}/api/logs")
async def get_logs(request: Request, days: int = 1):
    ident = auth.authenticate(request)
    label = ident["label"]
    entries = []
    now = time.time()
    safe = "".join(c for c in label if c.isalnum() or c in "-_.")
    for i in range(days):
        day = time.strftime("%Y-%m-%d", time.localtime(now - i * 86400))
        log_path = config.LOG_DIR / f"{day}-{safe}.jsonl"
        if log_path.exists():
            with open(log_path) as f:
                for line in f:
                    try:
                        entries.append(json.loads(line))
                    except Exception:
                        pass
    return JSONResponse({"logs": entries[-500:]})


@app.get(f"{config.BASE_PATH}/health")
async def health():
    return {"ok": True, "time": time.time()}


# ── chat with server-side session, retrieval and compaction ─────────────────

def _est_tokens(text: str) -> int:
    return int(len(text) / 3.5)


def _parts_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


def _expand_refs_for_ui(msg: dict, pid: str, sid: str):
    files = msg.get("files") or []
    for f in files:
        if f.get("ref") and f.get("is_image"):
            f["url"] = f"{config.BASE_PATH}/api/att/{pid}/{sid}/{f['ref']}"
    content = msg.get("content")
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_ref":
                part["url"] = f"{config.BASE_PATH}/api/att/{pid}/{sid}/{part['ref']}"


def _expand_refs_for_upstream(msg: dict, pid: str, sid: str) -> dict:
    content = msg.get("content")
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text":
                if part.get("text"):
                    parts.append({"type": "text", "text": part["text"]})
            elif part.get("type") == "image_ref":
                path = store.attachment_path(pid, sid, part.get("ref", ""))
                if path.is_file():
                    mime = mimetypes.guess_type(part.get("ref", ""))[0] or "image/png"
                    url = f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()
                    parts.append({"type": "image_url", "image_url": {"url": url}})
        return {"role": msg["role"], "content": parts or " "}
    return {"role": msg["role"], "content": content or " "}


def _log(label: str, session_id: str, role: str, content, files=None, tokens=None):
    rec = {
        "t": time.time(), "session": session_id, "label": label, "role": role,
        "content": content if isinstance(content, str) else str(content),
        "files": files or [], "tokens": tokens or {},
    }
    day = time.strftime("%Y-%m-%d")
    safe = "".join(c for c in label if c.isalnum() or c in "-_.")
    try:
        with open(config.LOG_DIR / f"{day}-{safe}.jsonl", "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


async def _chat_completion_once(model: str, messages: list, max_tokens: int = 600,
                                temperature: float = 0.3, thinking: bool = False) -> str:
    body = {"model": model, "messages": messages, "stream": False,
            "max_tokens": max_tokens, "temperature": temperature}
    if not thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=10.0)) as client:
        base, hdrs = await _llm_endpoint()
        r = await client.post(base + "/chat/completions", json=body, headers=hdrs)
        r.raise_for_status()
        content = (r.json()["choices"][0]["message"] or {}).get("content")
        if not content or not str(content).strip():
            raise ValueError("leeg modelantwoord")
        return str(content)


def _render_for_summary(messages: list) -> str:
    lines = []
    for m in messages:
        role = m.get("role", "?")
        if role == "error":
            continue
        text = _parts_text(m.get("content", ""))
        files = m.get("files") or []
        names = ", ".join(f.get("filename", "afbeelding") for f in files if not f.get("is_image"))
        imgs = sum(1 for f in files if f.get("is_image"))
        if imgs:
            text = (text + f" [gebruiker voegde {imgs} afbeelding(en) toe]").strip()
        if names:
            text = (text + f" [bestanden: {names}]").strip()
        if text:
            lines.append(f"{role}: {text[:2000]}")
    return "\n".join(lines)


async def _compact_session(pid: str, s: dict, model: str, force: bool = False) -> bool:
    """Summarize older turns so the context stays small. Returns True if compacted."""
    msgs = s.get("messages", [])
    upto = s.get("summary_upto", 0)
    tail = msgs[upto:]
    kept = config.COMPACT_KEEP_RECENT
    est = _est_tokens(_render_for_summary(tail))
    if not force and (est < config.COMPACT_THRESHOLD or len(tail) <= kept + 2):
        return False
    cut = len(msgs) - kept
    if cut <= upto:
        return False
    older = msgs[upto:cut]
    prompt = (
        "Samenvatten in het Nederlands (of de taal van het gesprek), maximaal 300 woorden, "
        "feitelijk en compact. Behoud: belangrijke feiten, beslissingen, bestanden/code die zijn "
        "aangemaakt, namen, en openstaande taken.\n\n"
    )
    if s.get("summary"):
        prompt += f"EERDERE SAMENVATTING:\n{s['summary']}\n\nVERVOLG:\n"
    prompt += _render_for_summary(older)
    try:
        summary = await _chat_completion_once(
            model,
            [{"role": "system", "content": "Je bent een behulpzame samenvatter van gesprekken."},
             {"role": "user", "content": prompt}],
            max_tokens=700, temperature=0.2)
    except Exception:
        return False
    summary = (summary or "").strip()
    if not summary:
        return False
    s["summary"] = summary
    s["summary_upto"] = cut
    s["compacted_at"] = time.time()
    store.save_session(pid, s)
    return True


ARTIFACT_TOOLS = [{
    "type": "function",
    "function": {
        "name": "save_artifact",
        "description": ("Sla tekst (document, markdown, notities, code) op als artefact in het "
                        "project van dit gesprek. Gebruik dit ALTIJD wanneer de gebruiker vraagt "
                        "om iets op te slaan, te bewaren of als bestand/bijlage toe te voegen."),
        "parameters": {
            "type": "object",
            "properties": {
                "filename": {"type": "string",
                             "description": "bestandsnaam met extensie, bv. samenvatting.md of code/knipper.ino"},
                "content": {"type": "string", "description": "volledige inhoud van het bestand"},
            },
            "required": ["filename", "content"],
        },
    },
}]


def _run_artifact_tool(pid: str, arguments: str):
    """Execute a save_artifact tool call. Returns (result_text, saved_meta|None)."""
    try:
        args = json.loads(arguments or "{}")
        name = store.sanitize_filename(str(args.get("filename", "")))
        content = str(args.get("content", ""))
        if len(content) > 5_000_000:
            return "fout: inhoud te groot (max 5 MB)", None
        path = store.unique_artifact_path(pid, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        rel = str(path.relative_to(store.artifacts_dir(pid)))
        size = len(content.encode())
        return f"opgeslagen als {rel} ({size} bytes)", {"name": rel, "size": size}
    except Exception as e:
        return f"fout: {e}", None


@app.post(f"{config.BASE_PATH}/api/chat")
async def chat(request: Request):
    ident = auth.authenticate(request)
    body = await request.json()
    pid = body.get("project_id") or ""
    _require_project(pid) if pid else None
    if not pid:
        pid = store.ensure_default_project()
    model = body.get("model") or config.CHAT_MODEL
    enable_thinking = bool(body.get("enable_thinking", False))
    use_docs = body.get("use_docs", True)
    content = body.get("content", "")
    if isinstance(content, str) and not content.strip():
        raise HTTPException(status_code=400, detail="bericht is leeg")

    sid = body.get("session_id")
    if not sid:
        s = store.create_session(pid, _parts_text(content)[:60] or "Nieuw gesprek", model)
        sid = s["id"]
    else:
        store.safe_id(sid)
        s = store.load_session(pid, sid)
        if not s:
            s = store.create_session(pid, _parts_text(content)[:60] or "Nieuw gesprek", model)
            sid = s["id"]

    async with _lock(sid):
        s = store.load_session(pid, sid) or s

        # 1. store the user message (images become on-disk attachments)
        stored_parts, file_meta = [], []
        parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
        for p in parts:
            if not isinstance(p, dict):
                continue
            if p.get("type") == "text":
                stored_parts.append({"type": "text", "text": p.get("text", "")})
            elif p.get("type") == "image_url":
                url = p.get("image_url", {}).get("url", "")
                filename = p.get("filename") or "afbeelding.png"
                if url.startswith("data:"):
                    try:
                        header, b64 = url.split(",", 1)
                        mime = header.split(";")[0].split(":")[1]
                        raw = base64.b64decode(b64)
                        ext = mimetypes.guess_extension(mime) or ".png"
                        ref = f"{uuid.uuid4().hex[:12]}{ext}"
                        adir = store.attachment_dir(pid, sid)
                        store.touch(adir)
                        (adir / ref).write_bytes(raw)
                        stored_parts.append({"type": "image_ref", "ref": ref})
                        file_meta.append({"filename": filename, "mime": mime,
                                          "is_image": True, "size": len(raw), "ref": ref})
                    except Exception:
                        pass
        if not stored_parts and not file_meta:
            raise HTTPException(status_code=400, detail="bericht is leeg")
        user_msg = {"role": "user",
                    "content": stored_parts[0]["text"] if len(stored_parts) == 1 else stored_parts,
                    "files": file_meta, "ts": time.time()}
        s["messages"].append(user_msg)
        if len([m for m in s["messages"] if m["role"] == "user"]) == 1:
            s["title"] = _parts_text(content)[:60] or "Gesprek met bestand"
        store.save_session(pid, s)
        _log(ident["label"], sid, "user", _parts_text(content),
             files=[f["filename"] for f in file_meta])

        # 2. compact if the context is getting long
        compacted = await _compact_session(pid, s, model)

        # 3. semantic retrieval from project documents
        sources = []
        if use_docs:
            query = _parts_text(content)
            if query:
                try:
                    sources = await rag.search(pid, query)
                except Exception:
                    sources = []

        # 4. build upstream messages
        upstream = []
        if s.get("summary"):
            upstream.append({"role": "system",
                             "content": "Samenvatting van het eerdere deel van dit gesprek:\n" + s["summary"]})
        for m in s["messages"][s.get("summary_upto", 0):]:
            if m.get("role") in ("user", "assistant"):
                upstream.append(_expand_refs_for_upstream(m, pid, sid))
        if sources:
            ctx = ("Gebruik de volgende fragmenten uit de projectdocumenten als kennisbron. "
                   "Citeer met [1], [2], ... waar je ze gebruikt. Als ze niet relevant zijn, "
                   "negeer ze dan.\n\n")
            for i, src in enumerate(sources, 1):
                ctx += f"[{i}] {src['doc_name']} (fragment {src['chunk']}):\n{src['text']}\n\n"
            # the tool-calling template only accepts a system message at index 0,
            # so merge the context into the first system message (or add one)
            if upstream and upstream[0].get("role") == "system":
                upstream[0]["content"] += "\n\n" + ctx
            else:
                upstream.insert(0, {"role": "system", "content": ctx})
        if not upstream or upstream[-1].get("role") != "user":
            raise HTTPException(status_code=400, detail="berichten ontbreken")

        upstream_body = {"model": model, "messages": upstream, "stream": True,
                         "stream_options": {"include_usage": True},
                         "tools": ARTIFACT_TOOLS}
        if enable_thinking:
            upstream_body["chat_template_kwargs"] = {"enable_thinking": True}

        meta = {"session_id": sid, "project_id": pid, "compacted": compacted,
                "sources": [{"doc_name": s2["doc_name"], "chunk": s2["chunk"],
                             "score": s2["score"]} for s2 in sources]}

        async def generate():
            usage, answer_chunks, thinking_chunks, saved = {}, [], [], []
            yield f"data: {json.dumps({'meta': meta})}\n\n"
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10.0)) as client:
                    body = dict(upstream_body)
                    base, hdrs = await _llm_endpoint()
                    for round_no in (1, 2):
                        tc_map, had_tools = {}, False
                        async with client.stream("POST", base + "/chat/completions",
                                                 json=body, headers={**hdrs, "Accept": "text/event-stream"}) as resp:
                            if resp.status_code != 200:
                                err = (await resp.aread()).decode()[:500]
                                yield f"data: {json.dumps({'error': err})}\n\n"
                                return
                            async for line in resp.aiter_lines():
                                if not line:
                                    yield "\n"
                                    continue
                                if line.startswith("data:"):
                                    payload = line[5:].strip()
                                    if payload == "[DONE]":
                                        yield "data: [DONE]\n\n"
                                        continue
                                    try:
                                        j = json.loads(payload)
                                        if j.get("usage"):
                                            usage.update(j["usage"])
                                        for ch in j.get("choices", []):
                                            d = ch.get("delta", {})
                                            if d.get("content"):
                                                answer_chunks.append(d["content"])
                                            if d.get("reasoning_content"):
                                                thinking_chunks.append(d["reasoning_content"])
                                            for tc in d.get("tool_calls") or []:
                                                had_tools = True
                                                e = tc_map.setdefault(tc.get("index", 0),
                                                                      {"id": "", "name": "", "arguments": ""})
                                                if tc.get("id"):
                                                    e["id"] = tc["id"]
                                                fn = tc.get("function") or {}
                                                if fn.get("name"):
                                                    e["name"] += fn["name"]
                                                if fn.get("arguments"):
                                                    e["arguments"] += fn["arguments"]
                                    except Exception:
                                        pass
                                    yield f"data: {payload}\n\n"
                                else:
                                    yield line + "\n"
                        if round_no == 1 and had_tools and tc_map:
                            # execute the model's save_artifact calls, then let it continue
                            tool_calls = [{"id": v["id"] or f"call{i}", "type": "function",
                                           "function": {"name": v["name"], "arguments": v["arguments"]}}
                                          for i, v in sorted(tc_map.items())]
                            msgs2 = list(body["messages"])
                            msgs2.append({"role": "assistant",
                                          "content": "".join(answer_chunks) or None,
                                          "tool_calls": tool_calls})
                            for i, tcv in enumerate(tool_calls):
                                res, saved_one = _run_artifact_tool(pid, tcv["function"]["arguments"])
                                if saved_one:
                                    saved.append(saved_one)
                                msgs2.append({"role": "tool",
                                              "tool_call_id": tcv["id"] or f"call{i}",
                                              "name": tcv["function"]["name"], "content": res})
                            if saved:
                                meta["artifacts"] = saved
                                yield f"data: {json.dumps({'artifacts': saved})}\n\n"
                            body = dict(body, messages=msgs2)
                            continue
                        break
            except Exception as e:
                yield f"data: {json.dumps({'error': str(e)[:300]})}\n\n"
            finally:
                # purely synchronous IO: safe even when the client disconnects
                answer = "".join(answer_chunks)
                thinking = "".join(thinking_chunks)
                if answer or saved:
                    try:
                        s2 = store.load_session(pid, sid) or s
                        s2["messages"].append({"role": "assistant", "content": answer,
                                               "thinking": thinking, "ts": time.time(),
                                               "sources": meta["sources"],
                                               "artifacts": saved})
                        store.save_session(pid, s2)
                        _log(ident["label"], sid, "assistant", answer, tokens=usage)
                    except Exception:
                        pass

        return StreamingResponse(generate(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.on_event("startup")
async def startup():
    store.ensure_default_project()
