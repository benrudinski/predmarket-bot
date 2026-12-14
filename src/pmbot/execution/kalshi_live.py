"""Live order placement on Kalshi (EXPERIMENTAL, untested against a funded account).

Requests are signed with your API key: RSA-PSS over `timestamp + method + path`.
Nothing here runs unless you pass `--live` AND set PMBOT_LIVE=I_UNDERSTAND_THIS_USES_REAL_MONEY.
Check the request format against Kalshi's current API docs before using it, and
start with tiny sizes; the paper broker is the default for a reason.
"""

from __future__ import annotations

import base64
import os
import time
import uuid
from pathlib import Path

import httpx

from ..data.kalshi import BASE

CONFIRM = "I_UNDERSTAND_THIS_USES_REAL_MONEY"


class LiveDisabled(RuntimeError):
    pass


class KalshiLive:
    def __init__(self, key_id: str, private_key_path: str | Path) -> None:
        if os.environ.get("PMBOT_LIVE") != CONFIRM:
            raise LiveDisabled(f"live trading is off; set PMBOT_LIVE={CONFIRM} to enable it")
        try:
            from cryptography.hazmat.primitives import hashes, serialization
            from cryptography.hazmat.primitives.asymmetric import padding
        except ImportError as e:  # pragma: no cover
            raise LiveDisabled("pip install 'pmbot[live]' for live trading") from e
        self._hashes, self._padding = hashes, padding
        self.key_id = key_id
        self.key = serialization.load_pem_private_key(Path(private_key_path).read_bytes(), password=None)
        self.client = httpx.Client(timeout=15)

    def _headers(self, method: str, path: str) -> dict[str, str]:
        ts = str(int(time.time() * 1000))
        msg = (ts + method + path.split("?")[0]).encode()
        sig = self.key.sign(
            msg,
            self._padding.PSS(mgf=self._padding.MGF1(self._hashes.SHA256()), salt_length=self._padding.PSS.DIGEST_LENGTH),
            self._hashes.SHA256(),
        )
        return {
            "KALSHI-ACCESS-KEY": self.key_id,
            "KALSHI-ACCESS-TIMESTAMP": ts,
            "KALSHI-ACCESS-SIGNATURE": base64.b64encode(sig).decode(),
            "Content-Type": "application/json",
        }

    def _req(self, method: str, path: str, json: dict | None = None) -> dict:
        full = "/trade-api/v2" + path
        r = self.client.request(method, BASE + path, json=json, headers=self._headers(method, full))
        r.raise_for_status()
        return r.json()

    def balance(self) -> float:
        return self._req("GET", "/portfolio/balance")["balance"] / 100.0

    def positions(self) -> dict:
        return self._req("GET", "/portfolio/positions")

    def buy(self, ticker: str, side: str, count: int, limit: float) -> dict:
        """Immediate-or-cancel limit buy: never rests on the book, never pays more than `limit`."""
        cents = int(round(limit * 100))
        body = {
            "ticker": ticker,
            "action": "buy",
            "side": side,
            "count": int(count),
            "type": "limit",
            f"{side}_price": cents,
            "time_in_force": "immediate_or_cancel",
            "client_order_id": str(uuid.uuid4()),
        }
        return self._req("POST", "/portfolio/orders", json=body)
