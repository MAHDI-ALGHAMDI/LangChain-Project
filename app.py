"""واجهة Streamlit: المساعد التحليلي، لوحة المؤشرات، ولوائح السلامة.

الشكل: «اللوحة التنفيذية الداكنة» — متجاوبة مع الجوال والتابلت واللابتوب والكمبيوتر.
الألوان الأساسية في .streamlit/config.toml، والتفاصيل في CSS أدناه.

التشغيل:  streamlit run app.py
"""

from __future__ import annotations

import html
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
from src.schemas import RISK_LABELS_AR, AssistantResponse  # noqa: E402

st.set_page_config(page_title="المحلل الذكي لحركة الزوار", page_icon="📡", layout="wide")

# ====================================================================== الألوان والتنسيق

# ألوان الخطورة على الخلفية الداكنة: (لون الرقم والشريط، خلفية الشارة)
RISK_THEME = {
    "low": ("#7ee0b0", "rgba(46,158,91,.18)"),
    "medium": ("#f5d565", "rgba(230,184,0,.18)"),
    "high": ("#f5a25d", "rgba(240,125,26,.20)"),
    "critical": ("#ff7b7b", "rgba(214,47,47,.22)"),
}
ZONE_COLORS = ["#5dcaa5", "#f5a25d", "#85b7eb"]
FONT = "'IBM Plex Sans Arabic', 'Tajawal', sans-serif"

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600&display=swap');

:root { --bg:#0e1525; --card:#172238; --card2:#1d2a44; --line:#26344f; --text:#e6edf5;
        --muted:#93a4bd; --accent:#5dcaa5; }

/* الخط والاتجاه العربي */
html, body, .stApp, .stMarkdown, button, input, textarea, [data-testid="stSidebar"] * {
  font-family: 'IBM Plex Sans Arabic', 'Tajawal', sans-serif !important; }
.stApp, [data-testid="stSidebar"], [data-testid="stChatInput"] textarea,
.stTabs, .stChatMessage, .stTextInput, .stSlider, .stExpander { direction: rtl; text-align: right; }
code, pre, .stJson, [data-testid="stJson"] { direction: ltr !important; text-align: left !important; }
[data-testid="stIconMaterial"], .material-symbols-rounded { font-family: 'Material Symbols Rounded' !important; }

/* الشريط الجانبي على اليمين */
[data-testid="stAppViewContainer"] { direction: ltr; }
[data-testid="stSidebar"], [data-testid="stMain"], .block-container { direction: rtl; }
@media (min-width: 768px) {
  [data-testid="stAppViewContainer"] { flex-direction: row-reverse; }
  [data-testid="stSidebar"][data-collapsed="true"] { display: none !important; }
}
[data-testid="stSidebar"] { border-left: 1px solid var(--line); border-right: none; }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; padding-bottom: 6rem; max-width: 1400px; }

/* الهيدر */
.app-head { display:flex; align-items:center; gap:14px; flex-wrap:wrap; background:var(--card);
  border:1px solid var(--line); border-radius:16px; padding:14px 18px; margin-bottom:14px; }
.app-logo { width:46px; height:46px; border-radius:12px; background:rgba(93,202,165,.14);
  display:flex; align-items:center; justify-content:center; flex-shrink:0; }
.app-title { font-size:22px; font-weight:600; color:var(--text); line-height:1.3; }
.app-sub { font-size:13.5px; color:var(--muted); }
.app-meta { margin-inline-start:auto; display:flex; gap:8px; flex-wrap:wrap; }
.pill { font-size:12.5px; padding:5px 11px; border-radius:999px; background:var(--card2);
  color:var(--muted); border:1px solid var(--line); white-space:nowrap; }
.pill.live { color:var(--accent); }
.pill.live::before { content:"●"; margin-left:6px; animation: blink 1.6s infinite; }
@keyframes blink { 50% { opacity:.35; } }

/* صف الملخص والبطاقات (شبكة متجاوبة) */
.grid { display:grid; gap:12px; margin:4px 0 16px; }
.grid.sum { grid-template-columns: repeat(3, minmax(0,1fr)); }
.grid.kpis { grid-template-columns: repeat(3, minmax(0,1fr)); }
.card { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:14px 16px; }
.sum-l { font-size:13px; color:var(--muted); }
.sum-v { font-size:24px; font-weight:600; color:var(--text); margin-top:2px; }
.sum-s { font-size:12.5px; color:var(--muted); }
.kpi-top { display:flex; justify-content:space-between; align-items:center; gap:8px; }
.kpi-name { font-size:15px; color:var(--text); font-weight:500; }
.badge { font-size:12px; padding:3px 10px; border-radius:999px; font-weight:500; white-space:nowrap; }
.kpi-val { font-size:34px; font-weight:600; line-height:1.25; margin:6px 0 2px; }
.kpi-cap { font-size:13px; color:var(--muted); }
.track { height:7px; background:var(--card2); border-radius:6px; margin-top:10px; overflow:hidden; }
.fill { height:100%; border-radius:6px; }

/* المحادثة */
.answer-insight { display:grid; grid-template-columns: minmax(0,1fr) minmax(0,2fr); gap:12px; margin:10px 0 6px; }
.rec-l { font-size:12.5px; color:var(--muted); margin-bottom:2px; }
.rec-t { font-size:15px; color:var(--text); line-height:1.7; }
.chips { display:flex; flex-wrap:wrap; gap:6px; margin:8px 0 2px; }
.chip { font-size:12px; padding:3px 10px; border-radius:999px; background:var(--card2);
  border:1px solid var(--line); color:var(--muted); direction:ltr; }
.chip.src { direction:rtl; color:#b9cbe4; }
[data-testid="stChatMessage"] { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:12px 14px; }

/* نتائج اللوائح */
.reg { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:12px 16px; margin-bottom:10px; }
.reg-h { display:flex; justify-content:space-between; gap:8px; flex-wrap:wrap; margin-bottom:6px; }
.reg-t { font-weight:600; color:var(--accent); font-size:15px; }
.reg-f { font-size:12px; color:var(--muted); }
.reg-b { color:var(--text); font-size:14.5px; line-height:1.8; white-space:pre-wrap; }

/* النسخة التجريبية */
.demo { font-size:13px; color:#c9d6e6; background:rgba(133,183,235,.10); border:1px solid rgba(133,183,235,.25);
  border-radius:12px; padding:8px 14px; margin-bottom:12px; }

/* الأزرار والتبويبات */
.stButton > button { border-radius:10px; border:1px solid var(--line); background:var(--card); text-align:right; }
.stButton > button:hover { border-color:var(--accent); color:var(--accent); }
.stTabs [data-baseweb="tab-list"] { gap:4px; }
.stTabs [data-baseweb="tab"] { font-size:15px; }

/* ===== التجاوب: تابلت ===== */
@media (max-width: 1024px) {
  .grid.kpis, .grid.sum { grid-template-columns: repeat(2, minmax(0,1fr)); }
  .kpi-val { font-size:30px; }
}
/* ===== التجاوب: جوال ===== */
@media (max-width: 640px) {
  .block-container { padding-left:.8rem; padding-right:.8rem; padding-top:3rem; }
  .grid.kpis, .grid.sum, .answer-insight { grid-template-columns: minmax(0,1fr); }
  .app-head { padding:12px 14px; gap:10px; }
  .app-logo { width:38px; height:38px; }
  .app-title { font-size:17px; }
  .app-sub { font-size:12.5px; }
  .app-meta { margin-inline-start:0; width:100%; }
  .sum-v { font-size:20px; }
  .kpi-val { font-size:28px; }
  .stTabs [data-baseweb="tab"] { font-size:13.5px; padding-left:6px; padding-right:6px; }
}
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

LOGO_SVG = """<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#5dcaa5" stroke-width="1.8"
stroke-linecap="round" stroke-linejoin="round"><circle cx="9" cy="7" r="3"/><path d="M3 21v-1a6 6 0 0 1 12 0v1"/>
<circle cx="17.5" cy="9" r="2.3"/><path d="M16 14.2a4.5 4.5 0 0 1 5.5 4.3V20"/></svg>"""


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

esc = html.escape


def badge(level: str) -> str:
    color, bg = RISK_THEME[level]
    return f"<span class='badge' style='color:{color};background:{bg}'>{RISK_LABELS_AR[level]}</span>"


def kpi_html(name: str, pct: float, caption: str, level: str) -> str:
    color, _ = RISK_THEME[level]
    width = max(2.0, min(pct, 100.0))
    return (
        f"<div class='card'><div class='kpi-top'><span class='kpi-name'>{esc(name)}</span>{badge(level)}</div>"
        f"<div class='kpi-val' style='color:{color}'>{pct:.1f}%</div>"
        f"<div class='kpi-cap'>{esc(caption)}</div>"
        f"<div class='track'><div class='fill' style='width:{width}%;background:{color}'></div></div></div>"
    )


def style_fig(fig, height: int = 340):
    """رسوم بيانية داكنة متناسقة مع الثيم."""
    fig.update_layout(
        template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color="#c9d6e6", size=13), title_font=dict(size=16, color="#e6edf5"),
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=-0.35, xanchor="center", x=0.5, title_text=""),
    )
    fig.update_xaxes(gridcolor="#26344f", zeroline=False)
    fig.update_yaxes(gridcolor="#26344f", zeroline=False)
    return fig


def render_response(resp: AssistantResponse) -> None:
    if resp.error:
        st.error(resp.answer)
        return
    st.markdown(resp.answer)
    if resp.insight:
        ins = resp.insight
        ref = (f"<div class='rec-l' style='margin-top:8px'>المرجع</div><div class='rec-t'>{esc(ins.regulation_reference)}</div>"
               if ins.regulation_reference else "")
        st.markdown(
            "<div class='answer-insight'>"
            + kpi_html(ins.zone, ins.occupancy_pct, "بطاقة القرار", ins.risk_level)
            + f"<div class='card'><div class='rec-l'>التوصية</div><div class='rec-t'>{esc(ins.recommendation)}</div>{ref}</div>"
            + "</div>",
            unsafe_allow_html=True,
        )
    chips = "".join(f"<span class='chip'>{esc(t)}</span>" for t in resp.tools_used)
    chips += "".join(
        f"<span class='chip src'>{esc(s.source.replace('.md', ''))} · {esc(s.article.split(':')[0])}</span>"
        for s in resp.sources
    )
    if chips:
        st.markdown(f"<div class='chips'>{chips}</div>", unsafe_allow_html=True)
    if resp.insight or resp.sources:
        with st.expander("التفاصيل: المخرجات المهيكلة ونصوص المصادر"):
            if resp.insight:
                st.json(resp.insight.model_dump())
            for s in resp.sources:
                st.markdown(
                    f"<div class='reg'><div class='reg-h'><span class='reg-t'>{esc(s.article)}</span>"
                    f"<span class='reg-f'>{esc(s.source)}</span></div><div class='reg-b'>{esc(s.text)}</div></div>",
                    unsafe_allow_html=True,
                )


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
    st.markdown("### حالة النظام")
    if assistant.init_error:
        st.warning(assistant.init_error)
    else:
        st.success(f"النموذج: {settings.model_name}")
    emb = "Google" if regulations.embedding_name == "google" else "محلي"
    st.markdown(
        f"<div class='card' style='font-size:13.5px;line-height:2'>"
        f"المزوّد: <b>{esc(settings.llm_provider)}</b><br>التضمين: <b>{emb}</b><br>"
        f"قاعدة اللوائح: <b>{regulations.count()} مقطعًا</b></div>",
        unsafe_allow_html=True,
    )
    st.write("")
    if st.button("محادثة جديدة", icon=":material/add_comment:", use_container_width=True):
        assistant.reset(st.session_state.session_id)
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.chat = []
        st.rerun()
    st.markdown("### أسئلة جاهزة")
    for i, q in enumerate(PRESET_QUESTIONS):
        if st.button(q, key=f"side_{i}", use_container_width=True):
            ask(q)


# ====================================================================== الهيدر

try:
    now_label = analytics.summary()["now"]
except AssistantError:
    now_label = "—"
demo_pill = (f"<span class='pill'>الأسئلة المتبقية: {questions_left()} / {settings.demo_max_questions}</span>"
             if settings.demo_mode else "")
st.markdown(
    f"""<div class="app-head">
  <div class="app-logo">{LOGO_SVG}</div>
  <div><div class="app-title">المحلل الذكي لحركة الزوار</div>
       <div class="app-sub">مساعد ذكي لإدارة الحشود والسلامة في المراكز التجارية والفعاليات</div></div>
  <div class="app-meta"><span class="pill live">مباشر</span><span class="pill">آخر تحديث: {now_label}</span>{demo_pill}</div>
</div>""",
    unsafe_allow_html=True,
)
if settings.demo_mode:
    st.markdown(
        f"<div class='demo'>نسخة تجريبية — البيانات اصطناعية واللوائح نموذجية لأغراض أكاديمية. "
        f"لكل زائر {settings.demo_max_questions} أسئلة للمساعد، ولوحة المؤشرات واللوائح بلا حد.</div>",
        unsafe_allow_html=True,
    )

tab_chat, tab_dash, tab_rag = st.tabs(["المساعد التحليلي", "لوحة المؤشرات", "لوائح السلامة"])

# ====================================================================== المساعد

with tab_chat:
    if not st.session_state.chat:
        st.markdown("<div class='rec-l' style='margin:4px 2px 8px'>جرّب أحد هذه الأسئلة:</div>", unsafe_allow_html=True)
        qcols = st.columns(2)
        for i, q in enumerate(PRESET_QUESTIONS):
            with qcols[i % 2]:
                if st.button(q, key=f"quick_{i}", use_container_width=True):
                    ask(q)
                    st.rerun()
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

# ====================================================================== لوحة المؤشرات

with tab_dash:
    try:
        snap = analytics.zone_occupancy()
        ranking2 = analytics.rank_gates(2)
        top_gate = ranking2["gates"][0]
        total_now = sum(z["occupancy"] for z in snap["zones"])
        over80 = sum(1 for z in snap["zones"] if z["occupancy_pct"] >= 80)
        change = top_gate["change_pct"]
        change_txt = "—" if change is None else f"{change:+.1f}%"
        st.markdown(
            "<div class='grid sum'>"
            f"<div class='card'><div class='sum-l'>إجمالي الزوار الآن</div><div class='sum-v'>{total_now:,}</div>"
            f"<div class='sum-s'>في المناطق الثلاث</div></div>"
            f"<div class='card'><div class='sum-l'>الأكثر ازدحامًا (آخر ساعتين)</div>"
            f"<div class='sum-v'>البوابة {esc(top_gate['gate_id'])}</div>"
            f"<div class='sum-s'>{top_gate['entries']:,} داخلًا · {change_txt}</div></div>"
            f"<div class='card'><div class='sum-l'>مناطق فوق 80%</div><div class='sum-v'>{over80} من {len(snap['zones'])}</div>"
            f"<div class='sum-s'>تحتاج متابعة</div></div>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<div class='grid kpis'>"
            + "".join(
                kpi_html(z["zone"], z["occupancy_pct"], f"{z['occupancy']:,} من {z['max_capacity']:,} شخص", z["risk_level"])
                for z in snap["zones"]
            )
            + "</div>",
            unsafe_allow_html=True,
        )

        flow = pd.DataFrame(analytics.hourly_flow_today())
        if not flow.empty:
            long = flow.melt(id_vars=["hour", "zone"], value_vars=["entries", "exits"], var_name="type", value_name="count")
            long["type"] = long["type"].map({"entries": "دخول", "exits": "خروج"})
            fig = px.line(long, x="hour", y="count", color="zone", line_dash="type", markers=True,
                          color_discrete_sequence=ZONE_COLORS,
                          labels={"hour": "الساعة", "count": "العدد", "zone": "المنطقة", "type": "النوع"},
                          title="التدفق الساعي اليوم")
            st.plotly_chart(style_fig(fig, 380), use_container_width=True, config={"displayModeBar": False})

        c1, c2 = st.columns([3, 2])
        with c1:
            hours = st.slider("عدد الساعات لترتيب البوابات", 1, 12, 2)
            ranking = analytics.rank_gates(hours)
            gates = pd.DataFrame(ranking["gates"])
            gates["التغير"] = gates["change_pct"].map(lambda v: "—" if v is None else f"{v:+.1f}%")
            fig2 = px.bar(gates, x="gate_id", y="entries", text="التغير",
                          color_discrete_sequence=["#5dcaa5"],
                          labels={"gate_id": "البوابة", "entries": "الداخلون"},
                          title=f"ترتيب البوابات — آخر {hours} ساعة")
            fig2.update_traces(marker_line_width=0, textposition="outside")
            st.plotly_chart(style_fig(fig2, 330), use_container_width=True, config={"displayModeBar": False})
        with c2:
            peaks = analytics.peak_hours(7)["peaks"]
            rows = "".join(
                f"<div style='display:flex;justify-content:space-between;padding:9px 0;border-bottom:1px solid var(--line)'>"
                f"<span style='color:var(--text);font-weight:500'>{p['hour']}</span>"
                f"<span style='color:var(--muted)'>{p['avg_entries']:,} داخلًا في المتوسط</span></div>"
                for p in peaks
            )
            st.markdown(
                f"<div class='card'><div class='kpi-name' style='margin-bottom:6px'>أوقات الذروة (آخر 7 أيام)</div>{rows}</div>",
                unsafe_allow_html=True,
            )
    except AssistantError as exc:
        st.error(exc.user_message)

# ====================================================================== اللوائح

with tab_rag:
    st.markdown(
        "<div class='rec-l' style='margin:4px 2px 8px'>بحث مباشر في لوائح السلامة (ChromaDB) — يعمل مستقلًا عن النموذج اللغوي.</div>",
        unsafe_allow_html=True,
    )
    query = st.text_input("اكتب سؤالًا عن اللوائح", value="ماذا أفعل عندما يتجاوز الإشغال 90%؟")
    if query:
        try:
            for i, (doc, score) in enumerate(regulations.search_with_scores(query), start=1):
                body = doc.page_content
                article = doc.metadata.get("article", "")
                if article and body.startswith(article):
                    body = body[len(article):].strip()
                st.markdown(
                    f"<div class='reg'><div class='reg-h'><span class='reg-t'>{i}. {esc(article)}</span>"
                    f"<span class='reg-f'>{esc(doc.metadata['source'])} · المسافة {score:.3f}</span></div>"
                    f"<div class='reg-b'>{esc(body)}</div></div>",
                    unsafe_allow_html=True,
                )
        except AssistantError as exc:
            st.error(exc.user_message)
