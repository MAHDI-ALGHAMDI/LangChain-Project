"""التحليل: الإشغال الحالي، مستوى الخطورة، ترتيب البوابات، أوقات الذروة."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from .database import TS_FORMAT, connect_readonly, get_now
from .errors import InvalidInputError

# عتبات اللائحة (المادة 2 من لائحة الطاقة الاستيعابية)
RISK_THRESHOLDS = [(100.0, "critical"), (90.0, "high"), (80.0, "medium")]


def risk_level(occupancy_pct: float) -> str:
    """أقل من 80% منخفض، 80+ متوسط، 90+ مرتفع، 100+ حرج."""
    for threshold, level in RISK_THRESHOLDS:
        if occupancy_pct >= threshold:
            return level
    return "low"


class FootfallAnalytics:
    """حسابات المؤشرات التشغيلية من قاعدة SQLite (اتصال قراءة فقط)."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)

    # ------------------------------------------------------------ أدوات مساعدة
    def now(self) -> datetime:
        return get_now(self.db_path)

    def _query(self, sql: str, params: tuple = ()) -> list[dict]:
        with connect_readonly(self.db_path) as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def gate_ids(self) -> list[str]:
        return [r["gate_id"] for r in self._query("SELECT gate_id FROM gates ORDER BY gate_id")]

    def _check_gate(self, gate: str | None) -> str | None:
        if gate is None or str(gate).strip() == "":
            return None
        gate = str(gate).strip().upper()
        if gate not in self.gate_ids():
            raise InvalidInputError(
                f"البوابة «{gate}» غير موجودة. البوابات المتاحة: {', '.join(self.gate_ids())}."
            )
        return gate

    # ------------------------------------------------------------ الإشغال
    def zone_occupancy(self) -> dict:
        """الإشغال الحالي = (مجموع الداخلين − مجموع الخارجين) منذ بداية اليوم."""
        now = self.now()
        day_start = now.replace(hour=0, minute=0, second=0).strftime(TS_FORMAT)
        rows = self._query(
            """
            SELECT z.zone_id, z.name, z.max_capacity,
                   COALESCE(SUM(f.entries), 0) AS entries,
                   COALESCE(SUM(f.exits), 0)   AS exits
            FROM zones z
            LEFT JOIN gates g    ON g.zone_id = z.zone_id
            LEFT JOIN footfall f ON f.gate_id = g.gate_id AND f.ts >= ? AND f.ts <= ?
            GROUP BY z.zone_id ORDER BY z.max_capacity DESC
            """,
            (day_start, now.strftime(TS_FORMAT)),
        )
        zones = []
        for r in rows:
            occupancy = max(0, r["entries"] - r["exits"])
            pct = round(occupancy * 100.0 / r["max_capacity"], 1)
            zones.append({
                "zone_id": r["zone_id"],
                "zone": r["name"],
                "max_capacity": r["max_capacity"],
                "occupancy": occupancy,
                "occupancy_pct": pct,
                "risk_level": risk_level(pct),
                "entries_today": r["entries"],
                "exits_today": r["exits"],
            })
        return {"now": now.strftime("%Y-%m-%d %H:%M"), "zones": zones}

    # ------------------------------------------------------------ ترتيب البوابات
    def rank_gates(self, hours: int = 2) -> dict:
        """ترتيب البوابات حسب الداخلين في آخر N ساعة، مع نسبة التغير عن الفترة التي قبلها."""
        try:
            hours = int(hours)
        except (TypeError, ValueError):
            raise InvalidInputError("عدد الساعات يجب أن يكون رقمًا صحيحًا بين 1 و72.")
        if not 1 <= hours <= 72:
            raise InvalidInputError("عدد الساعات يجب أن يكون بين 1 و72.")
        now = self.now()
        t1 = (now - timedelta(hours=hours)).strftime(TS_FORMAT)
        t0 = (now - timedelta(hours=2 * hours)).strftime(TS_FORMAT)
        rows = self._query(
            """
            SELECT g.gate_id, g.name, g.zone_id,
                   COALESCE(SUM(CASE WHEN f.ts > ? THEN f.entries END), 0) AS entries,
                   COALESCE(SUM(CASE WHEN f.ts > ? AND f.ts <= ? THEN f.entries END), 0) AS previous
            FROM gates g LEFT JOIN footfall f ON f.gate_id = g.gate_id AND f.ts > ? AND f.ts <= ?
            GROUP BY g.gate_id ORDER BY entries DESC
            """,
            (t1, t0, t1, t0, now.strftime(TS_FORMAT)),
        )
        gates = []
        for r in rows:
            change = None
            if r["previous"]:
                change = round((r["entries"] - r["previous"]) * 100.0 / r["previous"], 1)
            gates.append({
                "gate_id": r["gate_id"],
                "gate": r["name"],
                "zone_id": r["zone_id"],
                "entries": r["entries"],
                "previous_entries": r["previous"],
                "change_pct": change,
                "entries_per_hour": round(r["entries"] / hours, 1),
            })
        return {"now": now.strftime("%Y-%m-%d %H:%M"), "hours": hours, "gates": gates}

    # ------------------------------------------------------------ الذروة
    def peak_hours(self, days: int = 7, gate: str | None = None, top: int = 3) -> dict:
        """أعلى ساعات الذروة: متوسط الداخلين لكل ساعة من اليوم خلال آخر N يوم."""
        try:
            days = int(days)
        except (TypeError, ValueError):
            raise InvalidInputError("عدد الأيام يجب أن يكون رقمًا صحيحًا بين 1 و60.")
        if not 1 <= days <= 60:
            raise InvalidInputError("عدد الأيام يجب أن يكون بين 1 و60.")
        gate = self._check_gate(gate)
        now = self.now()
        since = (now - timedelta(days=days)).strftime(TS_FORMAT)
        params: list = [since, now.strftime(TS_FORMAT)]
        gate_filter = ""
        if gate:
            gate_filter = "AND gate_id = ?"
            params.append(gate)
        rows = self._query(
            f"""
            SELECT hour, ROUND(AVG(total), 0) AS avg_entries, COUNT(*) AS days
            FROM (
                SELECT date(ts) AS d, strftime('%H', ts) AS hour, SUM(entries) AS total
                FROM footfall WHERE ts > ? AND ts <= ? {gate_filter}
                GROUP BY d, hour
            )
            GROUP BY hour ORDER BY avg_entries DESC LIMIT ?
            """,
            (*params, int(top)),
        )
        peaks = [
            {"hour": f"{r['hour']}:00", "avg_entries": int(r["avg_entries"]), "days": r["days"]}
            for r in rows
        ]
        return {"now": now.strftime("%Y-%m-%d %H:%M"), "days": days, "gate": gate or "كل البوابات", "peaks": peaks}

    # ------------------------------------------------------------ للوحة المؤشرات
    def hourly_flow_today(self) -> list[dict]:
        """الدخول والخروج الساعي لكل منطقة اليوم (للرسم البياني)."""
        now = self.now()
        return self._query(
            """
            SELECT strftime('%H:00', f.ts) AS hour, z.name AS zone,
                   SUM(f.entries) AS entries, SUM(f.exits) AS exits
            FROM footfall f JOIN gates g ON g.gate_id = f.gate_id JOIN zones z ON z.zone_id = g.zone_id
            WHERE date(f.ts) = ?
            GROUP BY hour, z.zone_id ORDER BY hour
            """,
            (now.strftime("%Y-%m-%d"),),
        )

    def summary(self) -> dict:
        with connect_readonly(self.db_path) as conn:
            records = conn.execute("SELECT COUNT(*) FROM footfall").fetchone()[0]
        return {"records": records, "now": self.now().strftime("%Y-%m-%d %H:%M")}
