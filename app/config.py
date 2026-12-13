"""Central configuration for chat-ui, all overridable via env."""

import ipaddress
import os
import secrets
from pathlib import Path

DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
PROJECTS_DIR = DATA_DIR / "projects"
LOG_DIR = DATA_DIR / "logs"

VLLM_URL = os.environ.get("VLLM_URL", "http://host.docker.internal:8001")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "qwen3.8-27b")
# public gateway (reachable from the container even when :8001/:8443 are firewalled)
GATEWAY_URL = os.environ.get("GATEWAY_URL", "https://byterider-ai.duckdns.org:8445/api/v1")


def gateway_token() -> str:
    """The jan token from the vpn-gw state.json (mounted read-only), else env."""
    try:
        import json as _json
        st = _json.loads(Path(VPN_STATE).read_text())
        for t in st.get("tokens", []):
            if t.get("label") == "jan" and t.get("token"):
                return t["token"]
    except Exception:
        pass
    return os.environ.get("GATEWAY_TOKEN", "")

EMBED_URL = os.environ.get("EMBED_URL", "http://host.docker.internal:8003")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "qwen3-embedding")
RERANK_URL = os.environ.get("RERANK_URL", "http://host.docker.internal:8004")
RERANK_MODEL = os.environ.get("RERANK_MODEL", "qwen3-reranker")

VPN_STATE = os.environ.get("VPN_STATE", "/vpn-state/state.json")
BASE_PATH = os.environ.get("BASE_PATH", "/chat").rstrip("/")
COOKIE = "chat_session"

# networks that are always allowed without a token
LAN_CIDRS = os.environ.get("LAN_CIDRS", "192.168.0.0/24,100.64.0.0/10,127.0.0.0/8,::1")
# proxies whose X-Forwarded-For header we trust (Caddy comes over the docker bridge)
TRUSTED_PROXY_CIDRS = os.environ.get("TRUSTED_PROXY_CIDRS", "127.0.0.0/8,172.16.0.0/12")
# token labels that grant non-LAN access (vpn-gw state.json labels); master key always ok
INSTRUCTOR_LABELS = os.environ.get("INSTRUCTOR_LABELS", "instrucror,instructor")

MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "25"))
COMPACT_THRESHOLD = int(os.environ.get("COMPACT_THRESHOLD", "24000"))  # est. tokens
COMPACT_KEEP_RECENT = int(os.environ.get("COMPACT_KEEP_RECENT", "8"))  # messages kept verbatim
RETRIEVE_CANDIDATES = int(os.environ.get("RETRIEVE_CANDIDATES", "24"))
RETRIEVE_TOP_K = int(os.environ.get("RETRIEVE_TOP_K", "5"))

COOKIE_DAYS = 7


def _parse_cidrs(spec: str):
    nets = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            nets.append(ipaddress.ip_network(part, strict=False))
        except ValueError:
            pass
    return nets


LAN_NETS = _parse_cidrs(LAN_CIDRS)
TRUSTED_PROXY_NETS = _parse_cidrs(TRUSTED_PROXY_CIDRS)
INSTRUCTOR_LABEL_SET = {s.strip().lower() for s in INSTRUCTOR_LABELS.split(",") if s.strip()}


def _load_cookie_secret() -> bytes:
    """Persistent HMAC secret so login cookies survive restarts."""
    key_file = DATA_DIR / "secret.key"
    try:
        return key_file.read_bytes()
    except Exception:
        pass
    secret = secrets.token_bytes(32)
    try:
        key_file.parent.mkdir(parents=True, exist_ok=True)
        key_file.write_bytes(secret)
        key_file.chmod(0o600)
    except Exception:
        pass
    return secret


COOKIE_SECRET = _load_cookie_secret()

for _d in (DATA_DIR, LOG_DIR, PROJECTS_DIR):
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
