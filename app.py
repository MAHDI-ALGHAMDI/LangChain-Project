"""واجهة Streamlit: المساعد التحليلي، لوحة المؤشرات، ولوائح السلامة (RAG).

التشغيل:  streamlit run app.py
"""

from __future__ import annotations

import threading
import uuid
import warnings

import pandas as pd
import plotly.express as px
import streamlit as st

warnings.filterwarnings("ignore")

from src.agent import FootfallAssistant  # noqa: E402
from src.analytics import FootfallAnalytics  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.database import seed_demo_data  # noqa: E402
from src.errors import AssistantError  # noqa: E402
from src.rag import RegulationsStore  # noqa: E402
from src.schemas import RISK_COLORS, RISK_LABELS_AR, AssistantResponse  # noqa: E402

st.set_page_config(page_title="المحلل الذكي لحركة الزوار", page_icon="👥", layout="wide")

st.markdown(
    """
    <style>
    html, body, [class*="css"], .stMarkdown, .stTextInput, .stChatMessage, .stButton, .stTabs,
    [data-testid="stSidebar"], [data-testid="stChatInput"] textarea { direction: rtl; text-align: right; }
    [data-testid="stSidebar"] { direction: rtl; }
    code, pre, .stJson { direction: ltr !important; text-align: left !important; }
    .kpi { border-radius: 12px; padding: 14px 16px; color: #fff; margin-bottom: 8px; }
    .kpi .t { font-size: 15px; opacity: .95; }
    .kpi .v { font-size: 30px; font-weight: 700; line-height: 1.3; }
    .kpi .s { font-size: 13px; opacity: .95; }
    .src { background: #f4f7fb; border-right: 4px solid #1f4e79; padding: 8px 12px; border-radius: 6px;
           margin-bottom: 8px; color: #1d2733; white-space: pre-wrap; }
    </style>
    """,
    unsafe_allow_html=True,
)

PRESET_QUESTIONS = [
    "ما هي البوابة الأكثر ازدحامًا خلال الساعتين الماضيتين وما معدل الزيادة؟",
    "هل تجاوزت أي منطقة الطاقة الاستيعابية؟ وما الإجراء المطلوب حسب اللائحة؟",
    "كم مشرفًا نحتاج الآن في قاعة الفعاليات؟",
    "ما أوقات الذروة للبوابة A خلال الأسبوع الماضي؟",
]


# ====================================================================== التهيئة (مرة واحدة)

@st.cache_resource(show_spinner="جارٍ تجهيز النظام…")
def load_system():
    settings = get_settings()
    if not settings.db_path.exists():  # أول تشغيل (مثل Colab أو السحابة): تُبنى القاعدة تلقائيًا
        seed_demo_data(settings.db_path)
    analytics = FootfallAnalytics(settings.db_path)
    regulations = RegulationsStore(settings=settings)
    if not regulations.is_ready:
        regulations.build()
    assistant = FootfallAssistant(settings=settings, regulations=regulations, analytics=analytics)
    return settings, analytics, regulations, assistant


@st.cache_resource
def llm_gate(max_concurrent: int) -> threading.BoundedSemaphore:
    """حد للأسئلة المتزامنة بين كل الزوار (يحمي المفتاح من تجاوز حد المزوّد)."""
    return threading.BoundedSemaphore(max(1, max_concurrent))


try:
    settings, analytics, regulations, assistant = load_system()
    system_error = None
except AssistantError as exc:
    system_error = exc.user_message
except Exception as exc:  # pragma: no cover
    system_error = f"تعذر تشغيل النظام: {exc}"

if system_error:
    st.title("المحلل الذكي لحركة الزوار وإدارة الحشود")
    st.error(system_error)
    st.info("لتهيئة البيانات شغّل:  python scripts/seed_data.py  ثم أعد تحميل الصفحة.")
    st.stop()

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.chat = []  # [(role, text | AssistantResponse)]
if "asked" not in st.session_state:
    st.session_state.asked = 0  # عدد أسئلة هذا الزائر (لا يُصفَّر بمحادثة جديدة)


def questions_left() -> int:
    return max(0, settings.demo_max_questions - st.session_state.asked)


# ====================================================================== عناصر عرض مساعدة

def kpi_card(title: str, value: str, subtitle: str, level: str) -> None:
    st.markdown(
        f"<div class='kpi' style='background:{RISK_COLORS[level]}'><div class='t'>{title}</div>"
        f"<div class='v'>{value}</div><div class='s'>{subtitle}</div></div>",
        unsafe_allow_html=True,
    )


def render_response(resp: AssistantResponse) -> None:
    if resp.error:
        st.error(resp.answer)
        return
    st.markdown(resp.answer)
    if resp.insight:
        ins = resp.insight
        c1, c2 = st.columns([1, 2])
        with c1:
            kpi_card(ins.zone, f"{ins.occupancy_pct:.1f}%", f"الخطورة: {RISK_LABELS_AR[ins.risk_level]}", ins.risk_level)
        with c2:
            st.markdown(f"**التوصية:** {ins.recommendation}")
            if ins.regulation_reference:
                st.markdown(f"**المرجع:** {ins.regulation_reference}")
        with st.expander("المخرجات المهيكلة (JSON)"):
            st.json(ins.model_dump())
    if resp.tools_used:
        st.caption("الأدوات المستخدمة: " + " · ".join(f"`{t}`" for t in resp.tools_used))
    if resp.sources:
        with st.expander(f"مصادر اللوائح المسترجعة ({len(resp.sources)})"):
            for s in resp.sources:
                st.markdown(f"<div class='src'><b>{s.source} — {s.article}</b>\n{s.text}</div>", unsafe_allow_html=True)


def ask(question: str) -> None:
    st.session_state.chat.append(("user", question))
    if settings.demo_mode and questions_left() == 0:
        msg = (f"انتهت أسئلتك في النسخة التجريبية ({settings.demo_max_questions} أسئلة لكل زائر). "
               "شكرًا لتجربتك! يمكنك متابعة لوحة المؤشرات وتبويب اللوائح.")
        st.session_state.chat.append(("assistant", AssistantResponse(answer=msg, error=msg)))
        return
    gate = llm_gate(settings.demo_max_concurrent if settings.demo_mode else 50)
    with st.spinner("المساعد يحلل البيانات…"):
        if not gate.acquire(timeout=90):
            msg = "النظام مشغول بأسئلة زوار آخرين الآن. أعد المحاولة بعد لحظات."
            st.session_state.chat.append(("assistant", AssistantResponse(answer=msg, error=msg)))
            return
        try:
            response = assistant.ask(question, session_id=st.session_state.session_id)
        finally:
            gate.release()
    if not response.error:  # الأخطاء (مثل تجاوز الحد) لا تُحسب من رصيد الزائر
        st.session_state.asked += 1
    st.session_state.chat.append(("assistant", response))


# ====================================================================== الشريط الجانبي

with st.sidebar:
    st.header("حالة النظام")
    if assistant.init_error:
        st.warning(assistant.init_error)
    else:
        st.success(f"النموذج: {settings.llm_provider} / {settings.model_name}")
    st.write(f"**التضمين:** {'Google gemini-embedding-001' if regulations.embedding_name == 'google' else 'محلي (LocalHashEmbeddings)'}")
    st.write(f"**قاعدة اللوائح:** {'جاهزة' if regulations.is_ready else 'غير جاهزة'} — {regulations.count()} مقطعًا")
    try:
        summary = analytics.summary()
        st.write(f"**آخر تحديث للبيانات:** {summary['now']}")
        st.write(f"**عدد السجلات:** {summary['records']}")
    except AssistantError as exc:
        st.error(exc.user_message)
    if settings.demo_mode:
        st.info(f"نسخة تجريبية — الأسئلة المتبقية لك: {questions_left()} من {settings.demo_max_questions}")
    st.divider()
    if st.button("🗨️ محادثة جديدة", use_container_width=True):
        assistant.reset(st.session_state.session_id)
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.chat = []
        st.rerun()
    st.subheader("أسئلة جاهزة")
    for i, q in enumerate(PRESET_QUESTIONS):
        if st.button(q, key=f"preset_{i}", use_container_width=True):
            ask(q)


# ====================================================================== التبويبات

st.title("المحلل الذكي لحركة الزوار وإدارة الحشود")
if settings.demo_mode:
    st.info("🧪 نسخة تجريبية للطلاب — البيانات اصطناعية واللوائح نموذجية لأغراض أكاديمية. "
            f"لكل زائر {settings.demo_max_questions} أسئلة للمساعد، ولوحة المؤشرات وتبويب اللوائح مفتوحة بلا حد.")
tab_chat, tab_dash, tab_rag = st.tabs(["💬 المساعد التحليلي", "📊 لوحة المؤشرات", "📚 لوائح السلامة (RAG)"])

with tab_chat:
    for role, content in st.session_state.chat:
        with st.chat_message(role):
            if role == "user":
                st.markdown(content)
            else:
                render_response(content)
    question = st.chat_input("اكتب سؤالك عن حركة الزوار أو اللوائح…")
    if question:
        ask(question)
        st.rerun()

with tab_dash:
    try:
        snap = analytics.zone_occupancy()
        st.caption(f"«الآن» = آخر سجل في البيانات: {snap['now']}")
        cols = st.columns(len(snap["zones"]))
        for col, z in zip(cols, snap["zones"]):
            with col:
                kpi_card(
                    z["zone"], f"{z['occupancy_pct']}%",
                    f"{z['occupancy']:,} / {z['max_capacity']:,} — {RISK_LABELS_AR[z['risk_level']]}",
                    z["risk_level"],
                )

        flow = pd.DataFrame(analytics.hourly_flow_today())
        if not flow.empty:
            long = flow.melt(id_vars=["hour", "zone"], value_vars=["entries", "exits"], var_name="type", value_name="count")
            long["type"] = long["type"].map({"entries": "دخول", "exits": "خروج"})
            fig = px.line(long, x="hour", y="count", color="zone", line_dash="type", markers=True,
                          labels={"hour": "الساعة", "count": "العدد", "zone": "المنطقة", "type": "النوع"},
                          title="التدفق الساعي اليوم")
            st.plotly_chart(fig, use_container_width=True)

        c1, c2 = st.columns([3, 2])
        with c1:
            hours = st.slider("عدد الساعات لترتيب البوابات", 1, 12, 2)
            ranking = analytics.rank_gates(hours)
            gates = pd.DataFrame(ranking["gates"])
            gates["التغير"] = gates["change_pct"].map(lambda v: "—" if v is None else f"{v:+.1f}%")
            fig2 = px.bar(gates, x="gate_id", y="entries", text="التغير",
                          labels={"gate_id": "البوابة", "entries": "الداخلون"},
                          title=f"ترتيب البوابات — آخر {hours} ساعة")
            st.plotly_chart(fig2, use_container_width=True)
        with c2:
            st.markdown("**أوقات الذروة (آخر 7 أيام)**")
            peaks = pd.DataFrame(analytics.peak_hours(7)["peaks"])
            st.dataframe(peaks.rename(columns={"hour": "الساعة", "avg_entries": "متوسط الداخلين", "days": "الأيام"}),
                         hide_index=True, use_container_width=True)
    except AssistantError as exc:
        st.error(exc.user_message)

with tab_rag:
    st.write("بحث دلالي مباشر في لوائح السلامة (ChromaDB) — يعمل مستقلًا عن النموذج اللغوي.")
    query = st.text_input("اكتب سؤالًا عن اللوائح", value="ماذا أفعل عندما يتجاوز الإشغال 90%؟")
    if query:
        try:
            for i, (doc, score) in enumerate(regulations.search_with_scores(query), start=1):
                st.markdown(
                    f"<div class='src'><b>{i}) {doc.metadata['source']} — {doc.metadata.get('article', '')}</b>"
                    f"  <span style='color:#6b7785'>(المسافة: {score:.3f})</span>\n{doc.page_content}</div>",
                    unsafe_allow_html=True,
                )
        except AssistantError as exc:
            st.error(exc.user_message)
