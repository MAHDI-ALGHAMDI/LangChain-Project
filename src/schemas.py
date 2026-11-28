"""مخططات Pydantic للمخرجات المهيكلة، وألوان ومسميات مستويات الخطورة."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

RiskLevel = Literal["low", "medium", "high", "critical"]

RISK_COLORS = {
    "low": "#2e9e5b",       # أخضر
    "medium": "#e6b800",    # أصفر
    "high": "#f07d1a",      # برتقالي
    "critical": "#d62f2f",  # أحمر
}

RISK_LABELS_AR = {
    "low": "منخفض",
    "medium": "متوسط",
    "high": "مرتفع",
    "critical": "حرج",
}


class DashboardInsight(BaseModel):
    """بطاقة القرار التي تظهر في لوحة المؤشرات."""

    zone: str = Field(description="اسم المنطقة الأهم (الأعلى خطورة أو محل السؤال) كما ورد في البيانات")
    occupancy_pct: float = Field(ge=0, description="نسبة الإشغال الحالية من الطاقة القصوى (رقم من البيانات فقط)")
    risk_level: RiskLevel = Field(
        description="مستوى الخطورة: low أقل من 80، medium من 80، high من 90، critical من 100 فأكثر"
    )
    recommendation: str = Field(description="توصية ميدانية قصيرة وقابلة للتنفيذ باللغة العربية")
    regulation_reference: str = Field(
        default="", description="المادة والملف المستند إليهما إن وُجدا، مثل: المادة 2 - 01_الطاقة_الاستيعابية.md"
    )


class SourceChunk(BaseModel):
    source: str
    article: str = ""
    text: str = ""


class AssistantResponse(BaseModel):
    """الناتج الكامل الذي تعرضه الواجهة لكل سؤال."""

    answer: str
    insight: Optional[DashboardInsight] = None
    tools_used: list[str] = Field(default_factory=list)
    sources: list[SourceChunk] = Field(default_factory=list)
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None
