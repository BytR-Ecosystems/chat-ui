"""Disk-backed store: projects, sessions, artifacts. Atomic writes, safe ids."""

import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path

from . import config

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_FILENAME_RE = re.compile(r"^[\w ÄÄÖÜäöüÉÈÀéèà\-./]{1,140}$")


def safe_id(s: str) -> str:
    if not s or not _ID_RE.match(s):
        raise ValueError(f"ongeldig id: {s!r}")
    return s


def new_id(prefix: str = "") -> str:
    return f"{prefix}{uuid.uuid4().hex[:12]}"


def sanitize_filename(name: str) -> str:
    """Allow simple filenames incl. subdirs; block traversal and hidden files."""
    name = (name or "").strip().lstrip(".\\/")
    parts = []
    for part in name.replace("\\", "/").split("/"):
        part = part.strip().strip(".")
        if not part or part in (".", ".."):
            raise ValueError(f"ongeldige bestandsnaam: {name!r}")
        if len(part) > 100 or not re.match(r"^[\w ÄÄÖÜäöüÉÈÀéèà\-\. ]+$", part):
            raise ValueError(f"ongeldige bestandsnaam: {name!r}")
        parts.append(part)
    return "/".join(parts)


def atomic_write(path, data: str):
    path = str(path)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path, obj) -> None:
    atomic_write(path, json.dumps(obj, ensure_ascii=False))


def read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def touch(path):
    path.mkdir(parents=True, exist_ok=True)


# ── projects ─────────────────────────────────────────────────────────────────

def project_dir(pid: str):
    return config.PROJECTS_DIR / safe_id(pid)


def list_projects() -> list[dict]:
    out = []
    try:
        entries = sorted(config.PROJECTS_DIR.iterdir())
    except FileNotFoundError:
        return out
    for d in entries:
        if not d.is_dir():
            continue
        p = read_json(d / "project.json")
        if p and p.get("id") == d.name:
            out.append(p)
    out.sort(key=lambda p: p.get("created", 0))
    return out


def create_project(name: str, owner: str) -> dict:
    name = (name or "").strip()[:80] or "Nieuw project"
    pid = new_id("p")
    d = config.PROJECTS_DIR / pid
    (d / "docs").mkdir(parents=True)
    (d / "artifacts").mkdir(parents=True)
    (d / "sessions").mkdir(parents=True)
    proj = {"id": pid, "name": name, "owner": owner, "created": time.time()}
    write_json(d / "project.json", proj)
    return proj


def get_project(pid: str) -> dict | None:
    return read_json(project_dir(pid) / "project.json")


def rename_project(pid: str, name: str) -> dict:
    p = get_project(pid) or {"id": safe_id(pid), "name": "", "created": time.time()}
    p["name"] = (name or "").strip()[:80] or p.get("name", "")
    write_json(project_dir(pid) / "project.json", p)
    return p


def delete_project(pid: str):
    shutil.rmtree(project_dir(pid), ignore_errors=True)


def ensure_default_project() -> str:
    """Guarantee at least one project exists (shared classroom default)."""
    projects = list_projects()
    if projects:
        return projects[0]["id"]
    p = create_project("Standaard", "systeem")
    return p["id"]


# ── sessions ─────────────────────────────────────────────────────────────────

def sessions_dir(pid: str):
    return project_dir(pid) / "sessions"


def list_sessions(pid: str) -> list[dict]:
    out = []
    d = sessions_dir(pid)
    try:
        entries = sorted(d.glob("*.json"))
    except FileNotFoundError:
        return out
    for f in entries:
        s = read_json(f)
        if not s or not s.get("id"):
            continue
        out.append({
            "id": s["id"],
            "title": s.get("title", "Gesprek"),
            "created": s.get("created", 0),
            "updated": s.get("updated", 0),
            "messages": len(s.get("messages", [])),
            "compacted_at": s.get("compacted_at"),
        })
    out.sort(key=lambda s: s.get("updated", 0), reverse=True)
    return out


def session_path(pid: str, sid: str):
    return sessions_dir(pid) / f"{safe_id(sid)}.json"


def load_session(pid: str, sid: str) -> dict | None:
    return read_json(session_path(pid, sid))


def create_session(pid: str, title: str = "", model: str = "") -> dict:
    sid = new_id("s")
    now = time.time()
    s = {
        "id": sid,
        "title": (title or "Nieuw gesprek")[:80],
        "model": model,
        "created": now,
        "updated": now,
        "summary": "",
        "summary_upto": 0,
        "messages": [],
    }
    write_json(session_path(pid, sid), s)
    return s


def save_session(pid: str, s: dict):
    s["updated"] = time.time()
    write_json(session_path(pid, s["id"]), s)


def delete_session(pid: str, sid: str):
    try:
        session_path(pid, sid).unlink(missing_ok=True)
    except ValueError:
        raise
    att = sessions_dir(pid) / f"{safe_id(sid)}_att"
    shutil.rmtree(att, ignore_errors=True)


# ── attachments (images referenced by stored messages) ──────────────────────

def attachment_dir(pid: str, sid: str):
    return sessions_dir(pid) / f"{safe_id(sid)}_att"


def attachment_path(pid: str, sid: str, name: str):
    return attachment_dir(pid, sid) / safe_attachment_name(name)


def safe_attachment_name(name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name or "file")
    return name[:120] or "file"


# ── artifacts ────────────────────────────────────────────────────────────────

def artifacts_dir(pid: str):
    return project_dir(pid) / "artifacts"


def artifact_path(pid: str, name: str):
    return artifacts_dir(pid) / sanitize_filename(name)


def unique_artifact_path(pid: str, name: str):
    path = artifact_path(pid, name)
    if not path.exists():
        return path
    base, ext = os.path.splitext(str(path))
    i = 1
    while True:
        cand = Path(f"{base}-{i}{ext}")
        if not cand.exists():
            return cand
        i += 1


def list_artifacts(pid: str) -> list[dict]:
    out = []
    root = artifacts_dir(pid)
    if not root.is_dir():
        return out
    for f in sorted(root.rglob("*")):
        if not f.is_file():
            continue
        st = f.stat()
        out.append({
            "name": str(f.relative_to(root)),
            "size": st.st_size,
            "updated": st.st_mtime,
        })
    out.sort(key=lambda a: a["updated"], reverse=True)
    return out

