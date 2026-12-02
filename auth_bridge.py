import base64
import binascii
import hashlib
import hmac
import json
import secrets
import time


def create_ticket(secret, lifetime_seconds=120, now=None):
    if not isinstance(secret, str) or len(secret) < 32:
        raise ValueError("The bridge secret must contain at least 32 characters.")

    issued_at = int(time.time() if now is None else now)
    lifetime = max(30, min(300, int(lifetime_seconds)))
    payload = {
        "aud": "herflow-ai",
        "exp": issued_at + lifetime,
        "nonce": secrets.token_urlsafe(16),
        "scope": "embedded-chat",
    }
    encoded_payload = base64.urlsafe_b64encode(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    ).decode().rstrip("=")
    signature = hmac.new(
        secret.encode(),
        encoded_payload.encode(),
        hashlib.sha256,
    ).hexdigest()

    return f"{encoded_payload}.{signature}"


def verify_ticket(token, secret, now=None):
    if not isinstance(secret, str) or len(secret) < 32:
        return None
    if not isinstance(token, str) or len(token) > 2048:
        return None

    parts = token.split(".", 1)
    if len(parts) != 2 or len(parts[1]) != 64:
        return None

    encoded_payload, supplied_signature = parts
    expected_signature = hmac.new(
        secret.encode(),
        encoded_payload.encode(),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(supplied_signature, expected_signature):
        return None

    try:
        padding = "=" * (-len(encoded_payload) % 4)
        payload_bytes = base64.b64decode(
            encoded_payload + padding,
            altchars=b"-_",
            validate=True,
        )
        payload = json.loads(payload_bytes)
    except (binascii.Error, UnicodeDecodeError, json.JSONDecodeError):
        return None

    current_time = int(time.time() if now is None else now)
    expiration = payload.get("exp") if isinstance(payload, dict) else None
    if (
        not isinstance(expiration, int)
        or payload.get("aud") != "herflow-ai"
        or payload.get("scope") != "embedded-chat"
        or expiration <= current_time
        or expiration > current_time + 330
    ):
        return None

    return payload
