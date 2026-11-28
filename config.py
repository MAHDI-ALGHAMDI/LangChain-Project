"""قراءة إعدادات النظام من ملف .env (لا توجد أي مفاتيح داخل الكود)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# يُقرأ ملف .env مرة واحدة عند الاستيراد، ولا يطغى على متغيرات البيئة الموجودة.
load_dotenv(PROJECT_ROOT / ".env", override=False)

DEFAULT_MODELS = {
    "groq": "llama-3.3-70b-versatile",
    "gemini": "gemini-2.5-flash",
    "claude": "claude-sonnet-4-5",
}

API_KEY_NAMES = {
    "groq": "GROQ_API_KEY",
    "gemini": "GOOGLE_API_KEY",
    "claude": "ANTHROPIC_API_KEY",
}


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


@dataclass
class Settings:
    # النموذج اللغوي
    llm_provider: str = "groq"
    llm_model: str = ""
    groq_api_key: str = ""
    google_api_key: str = ""
    anthropic_api_key: str = ""
    temperature: float = 0.0
    timeout: int = 60
    max_retries: int = 2

    # التضمين وRAG
    embedding_provider: str = "auto"  # auto | local | google
    retrieval_k: int = 4
    chunk_size: int = 600
    chunk_overlap: int = 80

    # الوكيل والذاكرة
    memory_window: int = 10
    recursion_limit: int = 14
    max_question_length: int = 1000

    # النسخة التجريبية (لتجربة الطلاب): تحد من عدد الأسئلة وتحمي المفتاح من الضغط
    demo_mode: bool = False
    demo_max_questions: int = 5
    demo_max_concurrent: int = 2

    # المسارات
    db_path: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "footfall.db")
    regulations_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "regulations")
    chroma_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "chroma")

    @property
    def model_name(self) -> str:
        return self.llm_model or DEFAULT_MODELS.get(self.llm_provider, "")

    def api_key_for(self, provider: str | None = None) -> str:
        provider = provider or self.llm_provider
        return {
            "groq": self.groq_api_key,
            "gemini": self.google_api_key,
            "claude": self.anthropic_api_key,
        }.get(provider, "")


def get_settings() -> Settings:
    """يبني الإعدادات من متغيرات البيئة الحالية."""
    return Settings(
        llm_provider=_env("LLM_PROVIDER", "groq").lower(),
        llm_model=_env("LLM_MODEL"),
        groq_api_key=_env("GROQ_API_KEY"),
        google_api_key=_env("GOOGLE_API_KEY"),
        anthropic_api_key=_env("ANTHROPIC_API_KEY"),
        embedding_provider=_env("EMBEDDING_PROVIDER", "auto").lower(),
        demo_mode=_env("DEMO_MODE", "0").lower() in {"1", "true", "yes", "on"},
        demo_max_questions=int(_env("DEMO_MAX_QUESTIONS", "5") or 5),
        demo_max_concurrent=int(_env("DEMO_MAX_CONCURRENT", "2") or 2),
    )
