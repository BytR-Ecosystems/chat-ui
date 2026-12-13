"""Access control: internal LAN is always allowed, everyone else needs an instructor token."""

import base64
import hashlib
import hmac
import ipaddress
import json
import re
import time

from fastapi import HTTPException, Request

from . import config


def _norm_ip(ip: str) -> str:
    ip = ip.strip().strip("[]")
    if ip.startswith("::ffff:") and ip.count(":") == 3:
        ip = ip[7:]  # IPv4-mapped IPv6
    return ip


def _in_networks(ip, nets) -> bool:
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return any(addr in net for net in nets)


def _peer(request: Request) -> str:
    return _norm_ip(request.client.host if request.client else "")


def _xff(request: Request) -> str:
    return request.headers.get("x-forwarded-for", "")


def client_ip(request: Request) -> str:
    """Real client IP. XFF is only trusted when the direct peer is a known proxy
    (Caddy); we take the RIGHTMOST forwarded entry, which the proxy itself appended
    and a remote client cannot control."""
    xff = _xff(request)
    if xff and _in_networks(_peer(request), config.TRUSTED_PROXY_NETS):
        last = _norm_ip(xff.split(",")[-1])
        if last:
            return last
    return _peer(request)


def is_local_direct(request: Request) -> bool:
    """Direct connection from this host (docker-proxy rewrites localhost connections
    to the bridge gateway IP, so 127.0.0.1 never arrives at the container).
    Only counts without an XFF header, i.e. traffic that did not come through Caddy."""
    return not _xff(request) and _in_networks(_peer(request), config.TRUSTED_PROXY_NETS)


def is_lan(request: Request) -> bool:
    return _in_networks(client_ip(request), config.LAN_NETS) or is_local_direct(request)


def _load_vpn_state() -> dict:
    try:
        with open(config.VPN_STATE) as f:
            return json.load(f)
    except Exception:
        return {}


def _validate_bearer(token: str) -> str | None:
    st = _load_vpn_state()
    master = st.get("api_key", "")
    if master and hmac.compare_digest(token, master):
        return "master"
    now = time.time()
    for t in st.get("tokens", []):
        tok = t.get("token", "")
        if tok and hmac.compare_digest(token, tok):
            exp = t.get("expires")
            if exp is not None and now > exp:
                return None
            return t.get("label") or "token"
    return None


def is_instructor(label: str) -> bool:
    return label == "master" or label.lower() in config.INSTRUCTOR_LABEL_SET


# ── signed stateless login cookie ───────────────────────────────────────────

def make_cookie(label: str) -> str:
    exp = int(time.time()) + 86400 * config.COOKIE_DAYS
    payload = f"{exp}.{label}".encode()
    b64 = base64.urlsafe_b64encode(payload).decode().rstrip("=")
    sig = hmac.new(config.COOKIE_SECRET, b64.encode(), hashlib.sha256).hexdigest()[:32]
    return f"{b64}.{sig}"


def check_cookie(value: str) -> str | None:
    try:
        b64, sig = value.rsplit(".", 1)
        expect = hmac.new(config.COOKIE_SECRET, b64.encode(), hashlib.sha256).hexdigest()[:32]
        if not hmac.compare_digest(sig, expect):
            return None
        payload = base64.urlsafe_b64decode(b64 + "=" * (-len(b64) % 4)).decode()
        exp_s, label = payload.split(".", 1)
        if time.time() > int(exp_s):
            return None
        return label
    except Exception:
        return None


# ── main entry point ─────────────────────────────────────────────────────────

def authenticate(request: Request) -> dict:
    """Returns {label, lan, instructor}. Raises 401/403 when not allowed.

    Rules:
      - internal LAN  -> always allowed, no token needed (label = nickname or lan-<ip>)
      - elsewhere     -> only the instructor token (or master key) is accepted
    """
    if is_lan(request):
        nick = sanitize_label(request.headers.get("x-user", ""))
        ip = client_ip(request).replace(".", "-").replace(":", "-")
        return {"label": nick or f"lan-{ip}", "lan": True, "instructor": True}

    label = None
    auth = request.headers.get("authorization", "")
    if auth.startswith("Bearer "):
        label = _validate_bearer(auth[7:].strip())
    if not label:
        token_param = request.query_params.get("token", "")
        if token_param:
            label = _validate_bearer(token_param)
    if not label:
        cookie_label = check_cookie(request.cookies.get(config.COOKIE, ""))
        if cookie_label:
            label = cookie_label

    if not label:
        raise HTTPException(status_code=401, detail="instructor token vereist")
    if not is_instructor(label):
        raise HTTPException(status_code=403, detail="enkel de instructor mag buiten het LAN toegang")
    return {"label": label, "lan": False, "instructor": True}


def sanitize_label(s: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._\- \u00C0-\u024F]", "", s or "").strip()
    return s[:40]
