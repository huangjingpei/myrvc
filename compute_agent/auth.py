# -*- coding: utf-8 -*-
"""HMAC-SHA256 + Timestamp + Nonce anti-replay authentication for Compute Agent."""
from __future__ import annotations

import hashlib
import hmac
import os
import threading
import time
from typing import Dict, Optional, Set

from fastapi import HTTPException, Request


class AgentAuthConfig:
    def __init__(
        self,
        key_id: str,
        api_secret: str,
        skew_seconds: int = 120,
        nonce_ttl_seconds: int = 300,
        allow_ips: Optional[Set[str]] = None,
    ) -> None:
        self.key_id = key_id.strip()
        self.api_secret = api_secret.strip()
        self.skew_seconds = max(15, int(skew_seconds))
        self.nonce_ttl_seconds = max(60, int(nonce_ttl_seconds))
        self.allow_ips = {ip.strip() for ip in (allow_ips or set()) if ip.strip()}

    @classmethod
    def from_env(cls) -> "AgentAuthConfig":
        key_id = os.environ.get("VG_AGENT_KEY_ID", "vocalgenie-admin")
        secret = os.environ.get("VG_AGENT_API_SECRET", "")
        raw_ips = os.environ.get("VG_AGENT_ALLOW_IPS", "")
        allow_ips = {x.strip() for x in raw_ips.split(",") if x.strip()}
        return cls(key_id=key_id, api_secret=secret, allow_ips=allow_ips)


class NonceCache:
    """Thread-safe TTL nonce store preventing request replay."""

    def __init__(self, ttl_seconds: int = 300, max_entries: int = 4096) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self._store: Dict[str, float] = {}

    def check_and_record(self, nonce: str, now: float) -> bool:
        with self._lock:
            if len(self._store) >= self.max_entries:
                expired = [k for k, ts in self._store.items() if now - ts > self.ttl_seconds]
                for k in expired:
                    self._store.pop(k, None)
                # Hard memory ceiling: if still full under burst load, evict oldest entries
                if len(self._store) >= self.max_entries:
                    overflow = len(self._store) - self.max_entries + max(1, self.max_entries // 8)
                    oldest = sorted(self._store.items(), key=lambda kv: kv[1])[:overflow]
                    for k, _ in oldest:
                        self._store.pop(k, None)
            prev = self._store.get(nonce)
            if prev is not None and (now - prev) <= self.ttl_seconds:
                return False
            self._store[nonce] = now
            return True


def compute_signature(
    secret: str,
    method: str,
    path: str,
    timestamp: str,
    nonce: str,
    body_digest: str,
) -> str:
    canonical = f"{method.upper()}\n{path}\n{timestamp}\n{nonce}\n{body_digest}"
    return hmac.new(
        secret.encode("utf-8"),
        canonical.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


class HmacVerifier:
    def __init__(self, config: AgentAuthConfig) -> None:
        self.config = config
        self._nonces = NonceCache(ttl_seconds=config.nonce_ttl_seconds)

    async def verify(self, request: Request, stream_body: bool = False) -> None:
        # 1. Optional IP allowlist
        if self.config.allow_ips:
            client_host = request.client.host if request.client else ""
            if client_host not in self.config.allow_ips:
                raise HTTPException(status_code=403, detail=f"IP not allowed: {client_host}")

        # 2. Require configured secret in production
        if not self.config.api_secret:
            raise HTTPException(
                status_code=503,
                detail="Compute Agent API secret is not configured (set VG_AGENT_API_SECRET)",
            )

        key_id = (request.headers.get("X-VG-Key-Id") or "").strip()
        ts_raw = (request.headers.get("X-VG-Timestamp") or "").strip()
        nonce = (request.headers.get("X-VG-Nonce") or "").strip()
        sig = (request.headers.get("X-VG-Signature") or "").strip().lower()

        if not key_id or not ts_raw or not nonce or not sig:
            raise HTTPException(status_code=401, detail="Missing HMAC authentication headers")

        if not hmac.compare_digest(key_id, self.config.key_id):
            raise HTTPException(status_code=401, detail="Invalid X-VG-Key-Id")

        try:
            ts = int(ts_raw)
        except ValueError:
            raise HTTPException(status_code=401, detail="Invalid X-VG-Timestamp")

        now = time.time()
        if abs(now - ts) > self.config.skew_seconds:
            raise HTTPException(status_code=401, detail="Request timestamp expired")

        if len(nonce) < 8 or len(nonce) > 128:
            raise HTTPException(status_code=401, detail="Invalid X-VG-Nonce")

        if stream_body:
            body_digest = "STREAM"
        else:
            max_json_bytes = max(4096, int(os.environ.get("VG_AGENT_MAX_JSON_BYTES", "1048576")))
            cl = request.headers.get("content-length")
            if cl and cl.isdigit() and int(cl) > max_json_bytes:
                raise HTTPException(status_code=413, detail="JSON request body exceeds limit")
            chunks = []
            total_len = 0
            async for chunk in request.stream():
                if chunk:
                    total_len += len(chunk)
                    if total_len > max_json_bytes:
                        raise HTTPException(status_code=413, detail="JSON request body exceeds limit")
                    chunks.append(chunk)
            raw_body = b"".join(chunks)
            # 缓存到 Starlette 内部 _body，确保后续 FastAPI Pydantic 模型解析可复用且不重复读流
            request._body = raw_body
            body_digest = hashlib.sha256(raw_body).hexdigest()

        expected = compute_signature(
            secret=self.config.api_secret,
            method=request.method,
            path=request.url.path,
            timestamp=ts_raw,
            nonce=nonce,
            body_digest=body_digest,
        )
        if not hmac.compare_digest(sig, expected):
            raise HTTPException(status_code=401, detail="Invalid X-VG-Signature")

        if not self._nonces.check_and_record(nonce, now):
            raise HTTPException(status_code=401, detail="Replay detected (duplicate nonce)")
