"""Compteurs partagés et persistants du serveur, sans texte d'annonce."""

import hashlib
import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from ipaddress import IPv6Address, ip_address, ip_network
from pathlib import Path

from fastapi import HTTPException

VISITOR_LIMIT = 5


def visitor_id(host: str) -> str:
    """Regrouper les adresses temporaires d'un même réseau IPv6."""
    try:
        address = ip_address(host)
    except ValueError:
        raise HTTPException(503, "Adresse du visiteur indisponible.") from None
    if isinstance(address, IPv6Address):
        address = address.ipv4_mapped or address
    network = (
        str(ip_network(f"{address}/64", strict=False))
        if address.version == 6
        else str(address)
    )
    return hashlib.sha256(network.encode()).hexdigest()


def limit(name: str, default: int) -> int:
    try:
        return max(0, int(os.getenv(name, str(default))))
    except ValueError:
        return 0


class Usage:
    def __init__(self, path: Path = Path("data/interim/demo.sqlite3")) -> None:
        self.path = path
        self.daily = limit("JOBSCOPE_LLM_DAILY_CALLS", 10)
        self.total = limit("JOBSCOPE_LLM_TOTAL_CALLS", 50)

    def reserve_visit(self, host: str) -> None:
        self._reserve(visitor_id(host))

    def reserve_call(self) -> None:
        # Une tentative échouée peut déjà être facturée. Aucune remise de crédit.
        self._reserve("llm")

    def _reserve(self, bucket: str) -> None:
        day = datetime.now(UTC).date().isoformat()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                db.execute(
                    "CREATE TABLE IF NOT EXISTS usage ("
                    "day TEXT, bucket TEXT, count INTEGER NOT NULL, PRIMARY KEY(day, bucket))"
                )
                db.execute(
                    "DELETE FROM usage WHERE day < ? AND bucket != 'llm'", (day,)
                )
                if bucket == "llm":
                    total, today = db.execute(
                        "SELECT COALESCE(SUM(count),0), COALESCE(SUM(count) FILTER (WHERE day=?),0) "
                        "FROM usage WHERE bucket='llm'",
                        (day,),
                    ).fetchone()
                    if total >= self.total or today >= self.daily:
                        raise HTTPException(
                            429, "Le plafond d’appels au LLM est atteint."
                        )
                cursor = db.execute(
                    "INSERT INTO usage VALUES (?, ?, 1) ON CONFLICT(day, bucket) "
                    "DO UPDATE SET count=count+1 RETURNING count",
                    (day, bucket),
                )
                used = int(cursor.fetchall()[0][0])
                if bucket != "llm" and used > VISITOR_LIMIT:
                    raise HTTPException(
                        429,
                        "Vos 5 analyses du jour sont utilisées. Réessayez demain (UTC).",
                    )
        except (OSError, sqlite3.Error) as exc:
            raise HTTPException(
                503, "Le contrôle des quotas est indisponible."
            ) from exc
