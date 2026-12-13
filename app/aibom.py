"""AIBOM scan view: runs the host-built `aibom` binary (mounted at /aibom)
over a read-only mounted source tree (/scan) and renders the gate verdict."""

import asyncio
import json
import os
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

from . import config

router = APIRouter()

AIBOM_BIN = os.environ.get("AIBOM_BIN", "/aibom")
SCAN_ROOT = Path(os.environ.get("AIBOM_SCAN_ROOT", "/scan"))
SCAN_TIMEOUT_S = int(os.environ.get("AIBOM_TIMEOUT_S", "180"))

PAGE = (Path(__file__).parent / "static" / "aibom.html").read_text(encoding="utf-8")


@router.get(f"{config.BASE_PATH}/aibom", response_class=HTMLResponse)
async def aibom_page(request: Request):
    return HTMLResponse(PAGE)


def _resolve_target(raw: str) -> Path:
    """Only allow scanning paths inside the read-only SCAN_ROOT mount."""
    p = Path(raw).resolve()
    root = SCAN_ROOT.resolve()
    if root not in p.parents and p != root:
        raise HTTPException(status_code=400, detail="path must be under /scan")
    if not p.is_dir():
        raise HTTPException(status_code=404, detail="not a directory under /scan")
    return p


@router.post(f"{config.BASE_PATH}/api/aibom/scan")
async def aibom_scan(request: Request):
    body = await request.json()
    target = _resolve_target(str(body.get("path", "")))
    if not os.path.exists(AIBOM_BIN):
        raise HTTPException(status_code=503, detail="aibom binary not mounted")
    proc = await asyncio.create_subprocess_exec(
        AIBOM_BIN, "scan", str(target),
        "--taxonomy", "all", "--format", "report", "--gate",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=SCAN_TIMEOUT_S)
    except asyncio.TimeoutError:
        proc.kill()
        raise HTTPException(status_code=504, detail="scan timed out")
    if proc.returncode != 0:
        raise HTTPException(status_code=500, detail=err.decode()[:500] or f"exit {proc.returncode}")
    return JSONResponse(json.loads(out.decode()))
