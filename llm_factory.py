"""مصنع النماذج: ينشئ نموذج المحادثة حسب المزوّد المحدد في .env مع التحقق من المفتاح."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from .config import API_KEY_NAMES, DEFAULT_MODELS, Settings, get_settings
from .errors import InvalidInputError, MissingAPIKeyError

SUPPORTED_PROVIDERS = tuple(DEFAULT_MODELS)


def build_llm(settings: Settings | None = None) -> BaseChatModel:
    settings = settings or get_settings()
    provider = settings.llm_provider
    if provider not in SUPPORTED_PROVIDERS:
        raise InvalidInputError(
            f"المزوّد «{provider}» غير مدعوم. المزوّدات المتاحة: {', '.join(SUPPORTED_PROVIDERS)}."
        )
    key = settings.api_key_for(provider)
    if not key:
        raise MissingAPIKeyError(
            f"مفتاح {API_KEY_NAMES[provider]} غير موجود. أضفه في ملف .env ثم أعد تشغيل التطبيق."
        )
    common = {"temperature": settings.temperature, "max_retries": settings.max_retries}
    model = settings.model_name

    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=model, api_key=key, timeout=settings.timeout, **common)
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model, google_api_key=key, timeout=settings.timeout, **common)
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(model=model, api_key=key, timeout=settings.timeout, **common)
