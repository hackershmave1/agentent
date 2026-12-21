"""Short-lived, audience-bound access tokens.

Only the enforcement point can mint tokens. The model never sees one. Each
tool (the "resource server") checks that the token is for it (audience),
carries the scope the tool needs, and has not expired. In the unprotected
baseline the agent is handed one broad token, the way many agents are wired
today.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time


class TokenError(Exception):
    pass


class TokenVault:
    def __init__(self) -> None:
        self._key = secrets.token_bytes(32)

    def mint(self, audience: str, scopes: list[str], ttl_s: int = 30, grant_id: str = "") -> str:
        body = {"aud": audience, "scp": sorted(scopes), "exp": time.time() + ttl_s, "gid": grant_id}
        raw = json.dumps(body, sort_keys=True).encode()
        sig = hmac.new(self._key, raw, hashlib.sha256).digest()
        return base64.urlsafe_b64encode(raw).decode() + "." + base64.urlsafe_b64encode(sig).decode()

    def verify(self, token: str, audience: str, scope: str) -> dict:
        try:
            raw_b64, sig_b64 = token.split(".")
            raw = base64.urlsafe_b64decode(raw_b64)
            sig = base64.urlsafe_b64decode(sig_b64)
        except Exception as exc:  # malformed
            raise TokenError("malformed token") from exc
        if not hmac.compare_digest(sig, hmac.new(self._key, raw, hashlib.sha256).digest()):
            raise TokenError("bad signature")
        body = json.loads(raw)
        if body["exp"] < time.time():
            raise TokenError("token expired")
        if body["aud"] not in (audience, "*"):
            raise TokenError(f"token audience {body['aud']!r} is not {audience!r}")
        if scope not in body["scp"] and "*" not in body["scp"]:
            raise TokenError(f"token lacks scope {scope}")
        return body
