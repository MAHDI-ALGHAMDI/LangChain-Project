"""أدوات LangChain الخمس التي يستدعيها الوكيل بنفسه حسب السؤال."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from langchain_core.tools import BaseTool, tool

from .analytics import FootfallAnalytics
from .database import run_readonly_query
from .errors import AssistantError
from .rag import RegulationsStore


def _json(data) -> str:
    return json.dumps(data, ensure_ascii=False, default=str)


def build_tools(regulations: RegulationsStore, analytics: FootfallAnalytics) -> list[BaseTool]:
    """يبني الأدوات مرتبطة بمصدري البيانات. كل أداة تلتقط أخطاءها وتعيدها نصًا للنموذج."""
    db_path: Path = analytics.db_path

    @tool
    def get_zone_occupancy() -> str:
        """الإشغال الحالي لكل منطقة (المول، قاعة الفعاليات، ساحة المطاعم): العدد، الطاقة القصوى،
        النسبة، ومستوى الخطورة، مع وقت «الآن» (آخر سجل في البيانات)."""
        try:
            return _json(analytics.zone_occupancy())
        except AssistantError as exc:
            return f"خطأ: {exc.user_message}"
        except Exception as exc:  # pragma: no cover
            return f"خطأ غير متوقع في حساب الإشغال: {exc}"

    @tool
    def rank_gates(hours: int = 2) -> str:
        """ترتيب البوابات حسب عدد الداخلين خلال آخر N ساعة (1 إلى 72) مع نسبة التغير
        مقارنة بالفترة التي قبلها مباشرة."""
        try:
            return _json(analytics.rank_gates(hours))
        except AssistantError as exc:
            return f"خطأ في المدخلات: {exc.user_message} صحّح القيمة وأعد المحاولة."
        except Exception as exc:  # pragma: no cover
            return f"خطأ غير متوقع في ترتيب البوابات: {exc}"

    @tool
    def find_peak_hours(days: int = 7, gate: Optional[str] = None) -> str:
        """أعلى 3 ساعات ازدحامًا (متوسط الداخلين لكل ساعة من اليوم) خلال آخر N يوم (1 إلى 60)،
        للمنشأة كلها أو لبوابة محددة (A, B, C, D, E)."""
        try:
            return _json(analytics.peak_hours(days, gate))
        except AssistantError as exc:
            return f"خطأ في المدخلات: {exc.user_message} صحّح القيمة وأعد المحاولة."
        except Exception as exc:  # pragma: no cover
            return f"خطأ غير متوقع في حساب الذروة: {exc}"

    @tool
    def query_footfall_database(sql: str) -> str:
        """ينفذ استعلام SQL للقراءة فقط (SELECT واحد) على قاعدة SQLite للأسئلة الخاصة
        بتاريخ أو بوابة محددة. يعيد حتى 100 صف بصيغة JSON. أوامر التعديل والحذف مرفوضة."""
        try:
            rows = run_readonly_query(db_path, sql)
            return _json({"rows": rows, "row_count": len(rows)})
        except AssistantError as exc:
            return f"خطأ: {exc.user_message}"
        except Exception as exc:
            return f"خطأ في تنفيذ الاستعلام: {exc}. صحّح الاستعلام وأعد المحاولة."

    @tool(response_format="content_and_artifact")
    def search_safety_regulations(query: str) -> tuple[str, list[dict]]:
        """يبحث (RAG) في لوائح السلامة والطاقة الاستيعابية ودليل التشغيل ويُرجع المقاطع الأقرب
        مع اسم الملف ورقم المادة. استخدمه لأي سؤال عن حد أو إجراء أو مسؤولية نظامية."""
        try:
            docs = regulations.search(query)
        except AssistantError as exc:
            return f"خطأ: {exc.user_message}", []
        except Exception as exc:
            return f"خطأ في البحث في اللوائح: {exc}", []
        sources = [
            {"source": d.metadata["source"], "article": d.metadata.get("article", ""), "text": d.page_content}
            for d in docs
        ]
        if not sources:
            return "لم يُعثر على مقاطع مطابقة في اللوائح.", []
        text = "\n\n".join(f"[{s['source']} | {s['article']}]\n{s['text']}" for s in sources)
        return text, sources  # النص للنموذج، والمصادر (artifact) للواجهة

    return [
        get_zone_occupancy,
        rank_gates,
        find_peak_hours,
        query_footfall_database,
        search_safety_regulations,
    ]
