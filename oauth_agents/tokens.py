"""The token server: the only thing that can sign a grant.

Two interchangeable servers issue the same kind of token, a short-lived JWT
signed with RS256 and checked against the server's public keys (JWKS):

- HydraTokenServer: Ory Hydra, an open-source, OpenID Certified OAuth 2.0
  server, running in Docker (see docker-compose.yml). The app is a registered
  OAuth client that may ask for any tool scope; for each task it asks, with
  the client_credentials grant, for only the scopes the request needs. Hydra
  refuses any scope the client isn't registered for, signs the token with a key
  only it holds, and sets the expiry.
- LocalTokenServer: the same contract in-process, so the demo and tests run
  without Docker. It holds its own RSA key and the same scope allow-list.

Neither the agent nor the model ever sees a token or a key. Each tool (the
resource server) verifies the token's signature, expiry, issuer, audience and
scope itself before it runs.

Argument limits (recipients, paths, payees) are not in the token. Hydra and
Keycloak can't carry arbitrary structured limits in a client_credentials token
(neither supports RFC 9396 authorization_details for this), so the enforcement
point keeps them, bound to the token's jti.
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa

CLIENT_ID = "agentent-agent-runtime"
GRANT_TTL_S = 900  # 15 minutes for one task


class TokenError(Exception):
    pass


def _check_scope(claims: dict, scope: str | None) -> None:
    if scope and scope not in claims.get("scp", []):
        raise TokenError(f"token lacks scope {scope}")


class LocalTokenServer:
    name = "local token server (in-process, no Docker)"

    def __init__(self, allowed_scopes: list[str], allowed_audiences: list[str]):
        self._key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self._public = self._key.public_key()
        self.kid = uuid.uuid4().hex[:8]
        self.issuer = "urn:agentent:local-token-server"
        self.allowed_scopes = set(allowed_scopes)
        self.allowed_audiences = set(allowed_audiences)
        self._revoked: set[str] = set()

    def issue(self, scopes: list[str], audiences: list[str], ttl_s: int = GRANT_TTL_S) -> str:
        bad = [s for s in scopes if s not in self.allowed_scopes]
        if bad:
            raise TokenError(f"invalid_scope: the client is not allowed to request scope '{bad[0]}'")
        bad = [a for a in audiences if a not in self.allowed_audiences]
        if bad:
            raise TokenError(f"invalid_request: audience '{bad[0]}' not allowed")
        now = int(time.time())
        claims = {"iss": self.issuer, "sub": CLIENT_ID, "client_id": CLIENT_ID, "aud": audiences,
                  "scp": sorted(scopes), "jti": str(uuid.uuid4()), "iat": now, "nbf": now, "exp": now + ttl_s}
        return jwt.encode(claims, self._key, algorithm="RS256", headers={"kid": self.kid})

    def verify(self, token: str, audience: str | None = None, scope: str | None = None) -> dict:
        try:
            claims = jwt.decode(token, self._public, algorithms=["RS256"], issuer=self.issuer,
                                audience=audience, options={"verify_aud": audience is not None,
                                                            "require": ["exp", "iss", "jti"]})
        except jwt.PyJWTError as e:
            raise TokenError(f"token rejected: {e}") from e
        if claims["jti"] in self._revoked:
            raise TokenError("token rejected: it was revoked")
        _check_scope(claims, scope)
        return claims

    def revoke(self, token: str) -> None:
        self._revoked.add(jwt.decode(token, options={"verify_signature": False})["jti"])


class HydraTokenServer:
    name = "Ory Hydra (Docker)"

    def __init__(self, allowed_scopes: list[str], allowed_audiences: list[str],
                 public_url: str | None = None, admin_url: str | None = None, secret: str | None = None):
        self.public_url = (public_url or os.environ.get("HYDRA_PUBLIC_URL", "http://127.0.0.1:4444")).rstrip("/")
        self.admin_url = (admin_url or os.environ.get("HYDRA_ADMIN_URL", "http://127.0.0.1:4445")).rstrip("/")
        self.secret = secret or os.environ.get("AGENTENT_CLIENT_SECRET", "dev-only-secret-change-me-0123456789")
        self.allowed_scopes = sorted(allowed_scopes)
        self.allowed_audiences = sorted(allowed_audiences)
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # local server: no proxy
        self.ensure_client()
        self.issuer = self._json("GET", self.public_url + "/.well-known/openid-configuration")["issuer"]
        self._keys: dict[str, object] = {}

    def _json(self, method: str, url: str, body: bytes | None = None, headers: dict | None = None):
        from . import telemetry
        req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
        path = urllib.parse.urlsplit(url).path
        t0 = time.time()
        try:
            with self._opener.open(req, timeout=15) as r:
                data = r.read()
                telemetry.log("hydra.http", ok=True, method=method, path=path, status=r.status,
                              ms=round((time.time() - t0) * 1000))
                return json.loads(data) if data else {}
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")
            try:
                d = json.loads(detail)
                detail = f"{d.get('error')}: {d.get('error_description')}"
            except ValueError:
                pass
            telemetry.log("hydra.http", ok=False, method=method, path=path, status=e.code, error=detail,
                          ms=round((time.time() - t0) * 1000))
            raise TokenError(detail) from e
        except urllib.error.URLError as e:
            telemetry.log("hydra.http", ok=False, method=method, path=path, error=str(e.reason))
            raise TokenError(f"can't reach Hydra at {url} ({e.reason}); start it with `docker compose up -d hydra`") from e

    def ensure_client(self) -> None:
        """Register (or update) the app's OAuth client: every tool scope it may ever ask for, 15-minute tokens."""
        client = {"client_id": CLIENT_ID, "client_name": "agentent agent runtime", "client_secret": self.secret,
                  "grant_types": ["client_credentials"], "token_endpoint_auth_method": "client_secret_basic",
                  "scope": " ".join(self.allowed_scopes), "audience": self.allowed_audiences,
                  "access_token_strategy": "jwt"}
        body = json.dumps(client).encode()
        hdr = {"Content-Type": "application/json"}
        try:
            self._json("PUT", f"{self.admin_url}/admin/clients/{CLIENT_ID}", body, hdr)
        except TokenError as e:
            if "reach Hydra" in str(e):
                raise
            self._json("POST", f"{self.admin_url}/admin/clients", body, hdr)
        self._json("PUT", f"{self.admin_url}/admin/clients/{CLIENT_ID}/lifespans",
                   json.dumps({"client_credentials_grant_access_token_lifespan": f"{GRANT_TTL_S}s"}).encode(), hdr)

    def issue(self, scopes: list[str], audiences: list[str], ttl_s: int = GRANT_TTL_S) -> str:
        form = [("grant_type", "client_credentials"), ("scope", " ".join(scopes))] + [("audience", a) for a in audiences]
        resp = self._json("POST", self.public_url + "/oauth2/token", urllib.parse.urlencode(form).encode(),
                          {"Content-Type": "application/x-www-form-urlencoded", "Authorization": self._basic()})
        return resp["access_token"]

    def _basic(self) -> str:
        return "Basic " + base64.b64encode(f"{CLIENT_ID}:{self.secret}".encode()).decode()

    def revoke(self, token: str) -> None:
        """RFC 7009 revocation at Hydra's public endpoint. Introspection reports it inactive from then on."""
        self._json("POST", self.public_url + "/oauth2/revoke", urllib.parse.urlencode({"token": token}).encode(),
                   {"Content-Type": "application/x-www-form-urlencoded", "Authorization": self._basic()})

    def introspect(self, token: str) -> dict:
        return self._json("POST", self.admin_url + "/admin/oauth2/introspect",
                          urllib.parse.urlencode({"token": token}).encode(),
                          {"Content-Type": "application/x-www-form-urlencoded"})

    def _key_for(self, token: str):
        kid = jwt.get_unverified_header(token).get("kid")
        if kid not in self._keys:
            for k in self._json("GET", self.public_url + "/.well-known/jwks.json")["keys"]:
                self._keys[k["kid"]] = jwt.PyJWK(k).key
        if kid not in self._keys:
            raise TokenError("token rejected: signed with an unknown key")
        return self._keys[kid]

    def verify(self, token: str, audience: str | None = None, scope: str | None = None) -> dict:
        try:
            claims = jwt.decode(token, self._key_for(token), algorithms=["RS256"], issuer=self.issuer,
                                audience=audience, options={"verify_aud": audience is not None,
                                                            "require": ["exp", "iss", "jti"]})
        except jwt.PyJWTError as e:
            raise TokenError(f"token rejected: {e}") from e
        # The signature alone can't show a revoked token, so ask Hydra whether it is still active.
        if not self.introspect(token).get("active"):
            raise TokenError("token rejected: Hydra says it is no longer active (revoked or expired)")
        _check_scope(claims, scope)
        return claims
