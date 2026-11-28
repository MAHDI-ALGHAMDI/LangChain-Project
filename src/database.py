"""قاعدة SQLite: المخطط، توليد بيانات العرض، والاستعلام الآمن للقراءة فقط."""

from __future__ import annotations

import math
import random
import re
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

from .errors import DatabaseUnavailableError, UnsafeQueryError

TS_FORMAT = "%Y-%m-%d %H:%M:%S"
MAX_ROWS = 100

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS zones (
    zone_id      TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    max_capacity INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS gates (
    gate_id TEXT PRIMARY KEY,
    name    TEXT NOT NULL,
    zone_id TEXT NOT NULL REFERENCES zones(zone_id)
);
CREATE TABLE IF NOT EXISTS footfall (
    ts      TEXT NOT NULL,          -- بداية الساعة: YYYY-MM-DD HH:00:00
    gate_id TEXT NOT NULL REFERENCES gates(gate_id),
    entries INTEGER NOT NULL,
    exits   INTEGER NOT NULL,
    PRIMARY KEY (ts, gate_id)
);
CREATE INDEX IF NOT EXISTS idx_footfall_gate ON footfall(gate_id, ts);
"""

# وصف المخطط الذي يُضمَّن في أمر النظام ليكتب النموذج استعلامات SQL صحيحة.
SCHEMA_DESCRIPTION = """\
جداول قاعدة SQLite:
- zones(zone_id TEXT, name TEXT, max_capacity INTEGER): المناطق. zone_id: MALL, HALL, FOOD.
- gates(gate_id TEXT, name TEXT, zone_id TEXT): البوابات A, B, C, D, E وكل بوابة مرتبطة بمنطقة.
- footfall(ts TEXT 'YYYY-MM-DD HH:00:00', gate_id TEXT, entries INTEGER, exits INTEGER):
  سجل ساعي لكل بوابة (من 10:00 حتى 23:00). للتاريخ استخدم date(ts) وللساعة strftime('%H', ts).
"""

ZONES = [
    ("MALL", "المول الرئيسي", 5000),
    ("HALL", "قاعة الفعاليات", 1900),
    ("FOOD", "ساحة المطاعم", 1200),
]

GATES = [
    ("A", "البوابة A - المدخل الرئيسي", "MALL"),
    ("B", "البوابة B - مدخل المواقف", "MALL"),
    ("C", "البوابة C - قاعة الفعاليات", "HALL"),
    ("D", "البوابة D - المدخل الشرقي", "MALL"),
    ("E", "البوابة E - ساحة المطاعم", "FOOD"),
]

# إعدادات سيناريو العرض
DEMO_DAYS = 14
DEMO_END = datetime(2026, 11, 5, 20, 0, 0)  # «الآن» في العرض
OPEN_HOUR, CLOSE_HOUR = 10, 23  # آخر سجل في اليوم يبدأ 23:00 (حتى منتصف الليل)
SEED = 7

# متوسط الداخلين في الساعة لكل بوابة (يوم عادي)
GATE_BASE = {"A": 240, "B": 200, "C": 95, "D": 185, "E": 140}
# مدة البقاء التقريبية بالساعات لكل منطقة (تأخر الخروج عن الدخول)
DWELL_HOURS = {"MALL": 2, "HALL": 3, "FOOD": 1}


# ---------------------------------------------------------------- الاتصال

def connect(db_path: str | Path) -> sqlite3.Connection:
    """اتصال عادي (قراءة وكتابة) يُستخدم للتهيئة فقط."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def connect_readonly(db_path: str | Path) -> sqlite3.Connection:
    """اتصال قراءة فقط (mode=ro): طبقة الحماية الثانية؛ أي كتابة ترفضها SQLite نفسها."""
    path = Path(db_path)
    if not path.exists():
        raise DatabaseUnavailableError(
            f"ملف قاعدة البيانات غير موجود ({path.name}). شغّل الأمر: python scripts/seed_data.py"
        )
    try:
        conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    except sqlite3.Error as exc:  # pragma: no cover - نادر
        raise DatabaseUnavailableError(f"تعذر فتح قاعدة البيانات: {exc}") from exc
    conn.row_factory = sqlite3.Row
    return conn


# ---------------------------------------------------------------- التحقق من الاستعلام

_FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|GRANT)\b",
    re.IGNORECASE,
)


def _strip_sql_comments(sql: str) -> str:
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    return re.sub(r"--[^\n]*", " ", sql)


def validate_readonly_sql(sql: str) -> str:
    """طبقة الحماية الأولى: استعلام SELECT/WITH واحد فقط بلا أوامر تعديل."""
    if not sql or not sql.strip():
        raise UnsafeQueryError("الاستعلام فارغ.")
    cleaned = _strip_sql_comments(sql).strip().rstrip(";").strip()
    if not cleaned:
        raise UnsafeQueryError("الاستعلام فارغ.")
    if ";" in cleaned:
        raise UnsafeQueryError("يُسمح باستعلام واحد فقط (لا تستخدم أكثر من أمر).")
    first_word = cleaned.split(None, 1)[0].upper()
    if first_word not in {"SELECT", "WITH"}:
        raise UnsafeQueryError("يُسمح فقط باستعلامات القراءة التي تبدأ بـ SELECT أو WITH.")
    match = _FORBIDDEN.search(cleaned)
    if match:
        raise UnsafeQueryError(f"الاستعلام يحتوي على أمر غير مسموح: {match.group(1).upper()}.")
    return cleaned


def run_readonly_query(db_path: str | Path, sql: str, max_rows: int = MAX_ROWS) -> list[dict]:
    """ينفذ استعلام قراءة آمنًا ويعيد حتى max_rows صفًا."""
    cleaned = validate_readonly_sql(sql)
    with connect_readonly(db_path) as conn:
        cursor = conn.execute(cleaned)
        rows = cursor.fetchmany(max_rows)
        return [dict(row) for row in rows]


def get_now(db_path: str | Path) -> datetime:
    """«الآن» في النظام = آخر سجل في قاعدة البيانات."""
    with connect_readonly(db_path) as conn:
        row = conn.execute("SELECT MAX(ts) AS ts FROM footfall").fetchone()
    if not row or not row["ts"]:
        raise DatabaseUnavailableError("قاعدة البيانات فارغة. شغّل الأمر: python scripts/seed_data.py")
    return datetime.strptime(row["ts"], TS_FORMAT)


# ---------------------------------------------------------------- توليد بيانات العرض

def _hour_profile(hour: int) -> float:
    """منحنى يومي بذروتين: الظهر (13:00) والمساء (19:00)."""
    noon = math.exp(-((hour - 13) ** 2) / 3.0)
    evening = 1.15 * math.exp(-((hour - 19.3) ** 2) / 3.2)
    return 0.30 + noon + evening


def _demo_hours() -> list[datetime]:
    start_day = (DEMO_END - timedelta(days=DEMO_DAYS - 1)).replace(hour=0)
    hours = []
    for d in range(DEMO_DAYS):
        day = start_day + timedelta(days=d)
        for h in range(OPEN_HOUR, CLOSE_HOUR + 1):
            ts = day.replace(hour=h)
            if ts <= DEMO_END:
                hours.append(ts)
    return hours


def _exits_from_entries(entries: list[int], dwell: int, rng: random.Random) -> list[int]:
    """الخروج متأخر عن الدخول بمدة البقاء، ويخرج الجميع قبل الإغلاق."""
    exits = [0] * len(entries)
    for i, n in enumerate(entries):
        j = min(i + dwell, len(entries) - 1)
        stay_longer = int(n * rng.uniform(0.18, 0.28))
        exits[j] += n - stay_longer
        exits[min(j + 1, len(entries) - 1)] += stay_longer
    return exits


def _build_rows(rng: random.Random) -> dict[tuple[str, str], list[int]]:
    """يبني الداخلين والخارجين لكل (بوابة، ساعة)."""
    zone_of = {g: z for g, _, z in GATES}
    hours = _demo_hours()
    days = sorted({h.date() for h in hours})
    data: dict[tuple[str, str], list[int]] = {}
    for day in days:
        day_hours = [h for h in hours if h.date() == day]
        weekend = 1.35 if day.weekday() in (4, 5) else 1.0  # الجمعة والسبت
        is_last_day = day == DEMO_END.date()
        for gate, _, zone in GATES:
            entries = []
            for ts in day_hours:
                mean = GATE_BASE[gate] * _hour_profile(ts.hour) * weekend
                entries.append(max(0, int(round(rng.gauss(mean, mean * 0.08)))))
            if is_last_day and gate == "C":
                # فعالية كبرى مساء اليوم الأخير عبر البوابة C
                event = {16: 380, 17: 700, 18: 821, 19: 840, 20: 800}
                for i, ts in enumerate(day_hours):
                    if ts.hour in event:
                        entries[i] = event[ts.hour]
            full_day = [h for h in range(OPEN_HOUR, CLOSE_HOUR + 1)]
            padded = entries + [0] * (len(full_day) - len(entries))
            exits = _exits_from_entries(padded, DWELL_HOURS[zone], rng)[: len(entries)]
            for ts, e, x in zip(day_hours, entries, exits):
                data[(ts.strftime(TS_FORMAT), gate)] = [e, x]
    return data


def _today_net(data, gates: list[str], day: str) -> int:
    return sum(v[0] - v[1] for (ts, g), v in data.items() if g in gates and ts.startswith(day))


def _apply_demo_scenario(data) -> None:
    """يضبط لحظة العرض لتطابق السيناريو الموثق في التقرير (أرقام ثابتة قابلة للتكرار)."""
    today = DEMO_END.strftime("%Y-%m-%d")
    now_key = DEMO_END.strftime(TS_FORMAT)

    # 1) الإشغال وقت العرض: قاعة الفعاليات 1727، المول 2460، المطاعم 491
    #    (يُضبط بتوزيع الفرق على خروج ساعات اليوم بالتناسب مع الخروج الأصلي)
    targets = {"HALL": (["C"], 1727), "MALL": (["A", "B", "D"], 2460), "FOOD": (["E"], 491)}
    for gates, target in targets.values():
        keys = [k for k in data if k[1] in gates and k[0].startswith(today)]
        diff = _today_net(data, gates, today) - target  # موجب: نزيد الخروج، سالب: ننقصه
        total_exits = sum(data[k][1] for k in keys) or 1
        if diff < 0 and -diff > total_exits:
            raise ValueError("لا يمكن ضبط السيناريو: الخروج أقل من الفرق المطلوب")
        remaining = diff
        for i, k in enumerate(sorted(keys)):
            share = remaining if i == len(keys) - 1 else int(round(diff * data[k][1] / total_exits))
            share = max(share, -data[k][1])
            data[k][1] += share
            remaining -= share
        if remaining:  # بقايا التقريب
            for k in sorted(keys, key=lambda k: -data[k][1]):
                step = max(remaining, -data[k][1])
                data[k][1] += step
                remaining -= step
                if not remaining:
                    break

    # 2) البوابة C آخر ساعتين = 1640 (840 + 800) والساعتان قبلهما = 1521 ⇒ +7.8%
    assert data[(now_key, "C")][0] + data[(DEMO_END.replace(hour=19).strftime(TS_FORMAT), "C")][0] == 1640

    # 3) أوقات الذروة لآخر 7 أيام: متوسط إجمالي الداخلين 19:00=1621، 20:00=1577، 13:00=1501
    since = (DEMO_END - timedelta(days=7)).strftime(TS_FORMAT)
    peak_targets = {19: 1621, 20: 1577, 13: 1501}
    for hour, avg in peak_targets.items():
        keys = sorted({ts for (ts, g) in data if ts > since and int(ts[11:13]) == hour})
        total = sum(data[(ts, g)][0] for ts in keys for g in GATE_BASE)
        diff = avg * len(keys) - total
        # يوزَّع الفرق على البوابة A في الأيام السابقة (لا يمس لحظة العرض)
        past = [ts for ts in keys if not ts.startswith(today)]
        for i, ts in enumerate(past):
            share = diff // len(past) + (1 if i < diff % len(past) else 0)
            data[(ts, "A")][0] = max(0, data[(ts, "A")][0] + share)


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA_SQL)


def seed_demo_data(db_path: str | Path, seed: int = SEED) -> int:
    """ينشئ القاعدة ويملؤها ببيانات العرض الاصطناعية. يعيد عدد سجلات footfall."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    rng = random.Random(seed)
    data = _build_rows(rng)
    _apply_demo_scenario(data)
    with connect(path) as conn:
        create_schema(conn)
        conn.executemany("INSERT INTO zones VALUES (?, ?, ?)", ZONES)
        conn.executemany("INSERT INTO gates VALUES (?, ?, ?)", GATES)
        conn.executemany(
            "INSERT INTO footfall VALUES (?, ?, ?, ?)",
            [(ts, g, v[0], v[1]) for (ts, g), v in sorted(data.items())],
        )
        conn.commit()
        count = conn.execute("SELECT COUNT(*) FROM footfall").fetchone()[0]
    return count
