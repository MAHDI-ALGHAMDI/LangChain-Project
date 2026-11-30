"""الفئة FootfallAssistant: الوكيل (ReAct) + الذاكرة + المخرجات المهيكلة + معالجة الأخطاء."""

from __future__ import annotations

import json
import logging
import traceback
from collections import defaultdict

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from .analytics import FootfallAnalytics, risk_level
from .config import Settings, get_settings
from .errors import AssistantError, InvalidInputError
from .llm_factory import build_llm
from .prompts import AGENT_SYSTEM_PROMPT, INSIGHT_PROMPT
from .rag import RegulationsStore
from .schemas import AssistantResponse, DashboardInsight, SourceChunk
from .tools import build_tools

DEFAULT_RECOMMENDATIONS = {
    "low": "الوضع طبيعي؛ استمر في المتابعة الدورية.",
    "medium": "ارفع الجاهزية ونبّه مشرفي المنطقة وتابع الإشغال كل 15 دقيقة.",
    "high": "فعّل تفويج الدخول وافتح البوابات البديلة ووجّه الزوار إلى المناطق الأقل ازدحامًا.",
    "critical": "أوقف الدخول مؤقتًا وفعّل خطة إدارة الحشود فورًا.",
}


def friendly_llm_error(exc: Exception) -> str:
    """يترجم أخطاء المزوّد المتنوعة إلى رسائل عربية مفهومة (لا يرى المستخدم Traceback)."""
    if isinstance(exc, AssistantError):
        return exc.user_message
    name = type(exc).__name__.lower()
    text = f"{name} {exc}".lower()
    if "decommissioned" in text or "model_not_found" in text or "does not exist" in text \
            or ("model" in text and "not found" in text):
        return ("النموذج المحدد غير متاح لدى المزوّد (ربما أُوقف). غيّر قيمة LLM_MODEL "
                "في الإعدادات، مثل: openai/gpt-oss-120b لمزوّد Groq.")
    if "recursion" in text:
        return "تجاوز المساعد الحد الأقصى لخطوات التفكير دون الوصول لإجابة. أعد صياغة السؤال بشكل أبسط."
    if "401" in text or "403" in text or "unauthorized" in text or "invalid api key" in text \
            or "authentication" in text or "permission" in text:
        return "مفتاح الـ API غير صالح أو لا يملك صلاحية. تحقق من المفتاح في ملف .env."
    if "429" in text or "rate limit" in text or "ratelimit" in text or "quota" in text or "resource_exhausted" in text:
        return "تم تجاوز حد الاستخدام لدى مزوّد النموذج. انتظر قليلًا ثم أعد المحاولة."
    if "timeout" in text or "timed out" in text:
        return "انتهت مهلة الاتصال بمزوّد النموذج. تحقق من الإنترنت ثم أعد المحاولة."
    if "connect" in text or "network" in text or "dns" in text:
        return "تعذر الاتصال بمزوّد النموذج. تحقق من اتصال الإنترنت."
    return "تعذر الحصول على إجابة من النموذج اللغوي حاليًا. أعد المحاولة بعد قليل."


def _message_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content.strip()
    parts = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "\n".join(p for p in parts if p).strip()


class FootfallAssistant:
    """واجهة النظام: ask(question) تعيد إجابة + بطاقة قرار + الأدوات والمصادر المستخدمة."""

    def __init__(
        self,
        settings: Settings | None = None,
        llm: BaseChatModel | None = None,
        regulations: RegulationsStore | None = None,
        analytics: FootfallAnalytics | None = None,
    ):
        self.settings = settings or get_settings()
        self.analytics = analytics or FootfallAnalytics(self.settings.db_path)
        self.regulations = regulations or RegulationsStore(settings=self.settings)
        self.history: dict[str, list[BaseMessage]] = defaultdict(list)
        self.init_error: str | None = None
        self.llm = llm
        if self.llm is None:
            try:
                self.llm = build_llm(self.settings)
            except AssistantError as exc:
                # لا ينهار التطبيق: اللوحة وRAG تعمل، والمحادثة تعرض الرسالة.
                self.init_error = exc.user_message
        self.agent = None
        self.insight_chain = None
        if self.llm is not None:
            self.tools = build_tools(self.regulations, self.analytics)
            self.agent = create_agent(self.llm, self.tools, system_prompt=AGENT_SYSTEM_PROMPT)
            self.insight_chain = INSIGHT_PROMPT | self.llm.with_structured_output(DashboardInsight)

    # ------------------------------------------------------------ الذاكرة
    def reset(self, session_id: str = "default") -> None:
        self.history.pop(session_id, None)

    def _memory(self, session_id: str) -> list[BaseMessage]:
        return self.history[session_id][-self.settings.memory_window:]

    # ------------------------------------------------------------ الواجهة الرئيسية
    def ask(self, question: str, session_id: str = "default") -> AssistantResponse:
        # 1) التحقق من المدخل قبل استدعاء النموذج
        try:
            question = self._validate(question)
        except InvalidInputError as exc:
            return AssistantResponse(answer=exc.user_message, error=exc.user_message)
        if self.agent is None:
            message = self.init_error or "النموذج اللغوي غير مهيأ."
            return AssistantResponse(answer=message, error=message)

        # 2) آخر 10 رسائل من ذاكرة الجلسة + السؤال الحالي
        inputs = {"messages": [*self._memory(session_id), HumanMessage(question)]}

        # 3) تشغيل الوكيل داخل try/except
        try:
            result = self.agent.invoke(inputs, config={"recursion_limit": self.settings.recursion_limit})
        except Exception as exc:
            # يُسجَّل الخطأ الكامل في السجل (Logs) للمطوّر، ويرى المستخدم رسالة عربية فقط
            logging.getLogger("footfall").error("LLM call failed:\n%s", traceback.format_exc())
            message = friendly_llm_error(exc)
            return AssistantResponse(answer=message, error=message)

        # 4) استخراج الإجابة والأدوات والمصادر
        new_messages = result["messages"][len(inputs["messages"]):]
        answer = ""
        for msg in reversed(new_messages):
            if isinstance(msg, AIMessage) and _message_text(msg):
                answer = _message_text(msg)
                break
        if not answer:
            answer = "لم أتمكن من صياغة إجابة. أعد صياغة السؤال من فضلك."
        tools_used, sources = self._collect_trace(new_messages)

        self.history[session_id].extend([HumanMessage(question), AIMessage(answer)])

        # 5) بطاقة القرار المهيكلة
        insight = self._build_insight(question, answer)
        return AssistantResponse(answer=answer, insight=insight, tools_used=tools_used, sources=sources)

    # ------------------------------------------------------------ أدوات داخلية
    def _validate(self, question: str) -> str:
        question = (question or "").strip()
        if not question:
            raise InvalidInputError("السؤال فارغ. اكتب سؤالك عن حركة الزوار أو اللوائح.")
        if len(question) > self.settings.max_question_length:
            raise InvalidInputError(
                f"السؤال طويل جدًا ({len(question)} حرفًا). الحد الأقصى {self.settings.max_question_length} حرف."
            )
        return question

    @staticmethod
    def _collect_trace(messages: list[BaseMessage]) -> tuple[list[str], list[SourceChunk]]:
        """يجمع أسماء الأدوات المستخدمة ومصادر اللوائح المسترجعة."""
        tools_used: list[str] = []
        sources: list[SourceChunk] = []
        seen = set()
        for msg in messages:
            if isinstance(msg, AIMessage):
                for call in msg.tool_calls or []:
                    if call["name"] not in tools_used:
                        tools_used.append(call["name"])
            elif isinstance(msg, ToolMessage) and msg.name == "search_safety_regulations":
                for item in msg.artifact or []:
                    key = (item.get("source"), item.get("article"), item.get("text"))
                    if key not in seen:
                        seen.add(key)
                        sources.append(SourceChunk(**item))
        return tools_used, sources

    def _build_insight(self, question: str, answer: str) -> DashboardInsight | None:
        try:
            snapshot = self.analytics.zone_occupancy()
        except AssistantError:
            return None
        try:
            insight = self.insight_chain.invoke({
                "question": question,
                "answer": answer,
                "snapshot": json.dumps(snapshot, ensure_ascii=False),
            })
            if isinstance(insight, dict):
                insight = DashboardInsight(**insight)
            if not isinstance(insight, DashboardInsight):
                raise ValueError("مخرجات غير مهيكلة")
        except Exception:
            return self._fallback_insight(snapshot)
        # نعيد حساب الخطورة من النسبة في الكود لتبقى متسقة مع اللائحة حتى لو أخطأ النموذج
        zone = next((z for z in snapshot["zones"] if z["zone"] in insight.zone or insight.zone in z["zone"]), None)
        if zone:
            insight.occupancy_pct = zone["occupancy_pct"]
        insight.risk_level = risk_level(insight.occupancy_pct)
        return insight

    @staticmethod
    def _fallback_insight(snapshot: dict) -> DashboardInsight | None:
        """بطاقة احتياطية (Rule-based) من بيانات الإشغال مباشرة عند فشل المخرجات المهيكلة."""
        if not snapshot.get("zones"):
            return None
        top = max(snapshot["zones"], key=lambda z: z["occupancy_pct"])
        level = risk_level(top["occupancy_pct"])
        return DashboardInsight(
            zone=top["zone"],
            occupancy_pct=top["occupancy_pct"],
            risk_level=level,
            recommendation=DEFAULT_RECOMMENDATIONS[level],
            regulation_reference="المادة 2 - 01_الطاقة_الاستيعابية.md",
        )
