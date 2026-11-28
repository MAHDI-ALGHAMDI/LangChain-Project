"""37 اختبارًا آليًا للنظام تعمل بلا مفتاح API.

تشغيل:  python -m pytest tests -q
"""

from __future__ import annotations

import sqlite3
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from langchain_core.language_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage, BaseMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402
from langchain_core.runnables import RunnableLambda  # noqa: E402

from src.agent import FootfallAssistant, friendly_llm_error  # noqa: E402
from src.analytics import FootfallAnalytics, risk_level  # noqa: E402
from src.config import Settings  # noqa: E402
from src.database import connect_readonly, run_readonly_query, seed_demo_data, validate_readonly_sql  # noqa: E402
from src.errors import (  # noqa: E402
    DatabaseUnavailableError,
    InvalidInputError,
    MissingAPIKeyError,
    UnsafeQueryError,
    UnsupportedFileError,
)
from src.llm_factory import build_llm  # noqa: E402
from src.rag import LocalHashEmbeddings, RegulationsStore  # noqa: E402
from src.schemas import DashboardInsight  # noqa: E402


# ====================================================================== نموذج وهمي للاختبار فقط

class ScriptedChatModel(BaseChatModel):
    """نموذج وهمي مبرمج (للاختبار فقط): يستدعي أداة اللوائح ثم يجيب.

    يسجل الرسائل التي يستقبلها للتحقق من الذاكرة، ويمكن جعله يرمي خطأ لمحاكاة فشل المزوّد.
    """

    received: list = []
    fail_with: Any = None
    insight_risk: str = "low"  # نعطيه خطورة خاطئة عمدًا ليعيد الكود حسابها

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        if self.fail_with:
            raise self.fail_with
        self.received.append(list(messages))
        if messages and messages[-1].type == "tool":
            reply = AIMessage(
                "قاعة الفعاليات عند 90.9% (مرتفع). حسب المادة 2 من 01_الطاقة_الاستيعابية.md "
                "يجب تفويج الدخول وفتح البوابات البديلة."
            )
        else:
            reply = AIMessage(
                "",
                tool_calls=[{
                    "name": "search_safety_regulations",
                    "args": {"query": "ماذا أفعل عندما يتجاوز الإشغال 90%"},
                    "id": f"call_{len(self.received)}",
                    "type": "tool_call",
                }],
            )
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def with_structured_output(self, schema, **kwargs):
        risk = self.insight_risk
        return RunnableLambda(lambda _: DashboardInsight(
            zone="قاعة الفعاليات", occupancy_pct=50, risk_level=risk,
            recommendation="فعّل تفويج الدخول.", regulation_reference="المادة 2 - 01_الطاقة_الاستيعابية.md",
        ))


# ====================================================================== التجهيزات

@pytest.fixture(scope="session")
def db_path(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("db") / "footfall.db"
    seed_demo_data(path)
    return path


@pytest.fixture(scope="session")
def analytics(db_path) -> FootfallAnalytics:
    return FootfallAnalytics(db_path)


@pytest.fixture(scope="session")
def store(tmp_path_factory) -> RegulationsStore:
    settings = Settings(embedding_provider="local")
    s = RegulationsStore(
        regulations_dir=ROOT / "data" / "regulations",
        persist_dir=tmp_path_factory.mktemp("chroma"),
        embeddings=LocalHashEmbeddings(),
        embedding_name="local",
        settings=settings,
    )
    s.build(force=True)
    return s


def make_assistant(store, analytics, **model_kwargs) -> FootfallAssistant:
    model = ScriptedChatModel(received=[], **model_kwargs)
    return FootfallAssistant(settings=Settings(), llm=model, regulations=store, analytics=analytics)


# ====================================================================== قاعدة البيانات

def test_01_seed_creates_database(tmp_path):
    count = seed_demo_data(tmp_path / "f.db")
    assert count > 500
    assert count == 965


@pytest.mark.parametrize("sql", [
    "DROP TABLE footfall",
    "DELETE FROM footfall",
    "UPDATE footfall SET entries = 0",
    "PRAGMA table_info(footfall)",
    "SELECT * FROM zones; DROP TABLE zones",
    "",
    "ATTACH DATABASE 'x.db' AS x",
])
def test_02_unsafe_sql_rejected(sql):
    with pytest.raises(UnsafeQueryError):
        validate_readonly_sql(sql)


def test_03_readonly_connection_blocks_writes(db_path):
    with connect_readonly(db_path) as conn:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM footfall")
    assert run_readonly_query(db_path, "SELECT COUNT(*) AS n FROM footfall")[0]["n"] == 965


def test_04_missing_database(tmp_path):
    with pytest.raises(DatabaseUnavailableError) as info:
        run_readonly_query(tmp_path / "missing.db", "SELECT 1")
    assert "seed_data" in info.value.user_message


# ====================================================================== التحليل

def test_05_zone_occupancy(analytics):
    snap = analytics.zone_occupancy()
    hall = next(z for z in snap["zones"] if z["zone_id"] == "HALL")
    assert 90 <= hall["occupancy_pct"] < 100
    assert hall["risk_level"] == "high"
    assert hall["occupancy"] == 1727


def test_06_rank_gates(analytics):
    ranking = analytics.rank_gates(2)
    top = ranking["gates"][0]
    assert top["gate_id"] == "C"
    assert top["entries"] == 1640
    assert top["change_pct"] == 7.8


def test_07_peak_hours(analytics):
    peaks = analytics.peak_hours(7)["peaks"]
    assert len(peaks) == 3
    hours = {int(p["hour"][:2]) for p in peaks}
    assert hours <= set(range(12, 15)) | set(range(18, 22))  # الظهر أو المساء
    assert peaks[0]["hour"] == "19:00"


def test_08_invalid_inputs(analytics):
    with pytest.raises(InvalidInputError):
        analytics.rank_gates(0)
    with pytest.raises(InvalidInputError):
        analytics.rank_gates(100)
    with pytest.raises(InvalidInputError):
        analytics.peak_hours(7, gate="Z")
    with pytest.raises(InvalidInputError):
        analytics.peak_hours(0)


@pytest.mark.parametrize("pct, expected", [
    (10, "low"), (79.9, "low"), (80, "medium"), (90, "high"),
    (99.9, "high"), (100, "critical"), (130, "critical"),
])
def test_09_risk_thresholds(pct, expected):
    assert risk_level(pct) == expected


# ====================================================================== RAG

def test_10_rag_indexing(store):
    assert store.count() >= 10
    assert store.count() == 16


@pytest.mark.parametrize("question, expected_file", [
    ("ماذا أفعل عندما يتجاوز الإشغال 90%؟", "01_الطاقة_الاستيعابية.md"),
    ("كم مشرفًا نحتاج لكل زائر؟", "02_السلامة_والطوارئ.md"),
    ("ما اشتراطات مخارج الطوارئ؟", "02_السلامة_والطوارئ.md"),
    ("كيف نعيد توزيع الموظفين وقت الذروة؟", "03_دليل_التشغيل.md"),
])
def test_11_retrieval_accuracy(store, question, expected_file):
    results = store.search(question)
    assert expected_file in [d.metadata["source"] for d in results[:2]]
    if "90%" in question:  # المادة الصحيحة أولًا
        assert results[0].metadata["article"].startswith("المادة 2")


def test_12_empty_regulations_folder(tmp_path):
    empty = RegulationsStore(
        regulations_dir=tmp_path, persist_dir=tmp_path / "chroma",
        embeddings=LocalHashEmbeddings(), embedding_name="local", settings=Settings(),
    )
    with pytest.raises(UnsupportedFileError):
        empty.load_documents()


def test_13_local_embedding_is_stable():
    emb = LocalHashEmbeddings()
    v1 = emb.embed_query("إجراءات تجاوز الطاقة الاستيعابية")
    v2 = emb.embed_query("إجراءات تجاوز الطاقة الاستيعابية")
    assert v1 == v2
    assert len(v1) == 1024
    assert abs(sum(x * x for x in v1) - 1.0) < 1e-9


# ====================================================================== النموذج اللغوي

def test_14_missing_api_key():
    with pytest.raises(MissingAPIKeyError) as info:
        build_llm(Settings(llm_provider="groq", groq_api_key=""))
    assert "GROQ_API_KEY" in info.value.user_message


def test_15_unsupported_provider():
    with pytest.raises(InvalidInputError) as info:
        build_llm(Settings(llm_provider="foo"))
    message = info.value.user_message
    assert "groq" in message and "gemini" in message and "claude" in message


@pytest.mark.parametrize("error, expected", [
    (TimeoutError("Request timed out"), "مهلة"),
    (Exception("Error code: 429 - rate limit exceeded"), "حد الاستخدام"),
    (Exception("Error code: 401 - invalid api key"), "المفتاح"),
])
def test_16_provider_errors_translated(error, expected):
    message = friendly_llm_error(error)
    assert expected in message
    assert "Traceback" not in message


# ====================================================================== الوكيل

def test_17_agent_full_run_with_rag_and_memory(store, analytics):
    assistant = make_assistant(store, analytics)
    response = assistant.ask("هل تجاوزت قاعة الفعاليات 90%؟ وما الإجراء؟", session_id="s1")
    assert response.ok
    assert "search_safety_regulations" in response.tools_used
    assert response.sources and response.sources[0].source.endswith(".md")
    # الخطورة أُعيد حسابها من النسبة الحقيقية رغم أن النموذج أعاد low و50%
    assert response.insight.risk_level == "high"
    assert response.insight.occupancy_pct == 90.9
    # الذاكرة: السؤال الثاني يصل ومعه السؤال والإجابة السابقان
    assistant.ask("وماذا عن البوابة الثانية؟", session_id="s1")
    second_call = assistant.llm.received[-2]
    texts = [m.content for m in second_call if isinstance(m.content, str)]
    assert any("قاعة الفعاليات 90%" in t for t in texts)
    assert len(assistant.history["s1"]) == 4


@pytest.mark.parametrize("question", ["   ", "س" * 2000])
def test_18_user_input_validation(store, analytics, question):
    assistant = make_assistant(store, analytics)
    response = assistant.ask(question)
    assert response.error
    assert assistant.llm.received == []  # لم يُستدعَ النموذج أصلًا


def test_19_llm_failure_is_reported_not_raised(store, analytics):
    assistant = make_assistant(store, analytics, fail_with=Exception("Error code: 401 Unauthorized"))
    response = assistant.ask("ما البوابة الأكثر ازدحامًا؟")
    assert response.error
    assert "المفتاح" in response.answer
