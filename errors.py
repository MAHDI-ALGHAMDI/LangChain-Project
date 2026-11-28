"""استثناءات النظام. لكل استثناء رسالة عربية صالحة للعرض للمستخدم مباشرة."""


class AssistantError(Exception):
    """الأساس لكل أخطاء النظام."""

    default_message = "حدث خطأ غير متوقع في النظام."

    def __init__(self, message: str | None = None):
        self.message = message or self.default_message
        super().__init__(self.message)

    @property
    def user_message(self) -> str:
        return self.message


class MissingAPIKeyError(AssistantError):
    default_message = "مفتاح الـ API غير موجود. أضف المفتاح في ملف .env ثم أعد تشغيل التطبيق."


class DatabaseUnavailableError(AssistantError):
    default_message = "قاعدة البيانات غير متاحة. شغّل الأمر: python scripts/seed_data.py"


class UnsafeQueryError(AssistantError):
    default_message = "الاستعلام مرفوض: يُسمح باستعلام قراءة واحد فقط (SELECT)."


class UnsupportedFileError(AssistantError):
    default_message = "لا توجد ملفات لوائح صالحة (.md) في المجلد المحدد."


class InvalidInputError(AssistantError):
    default_message = "المدخل غير صحيح."


class LLMResponseError(AssistantError):
    default_message = "لم يُرجع النموذج اللغوي إجابة بالشكل المطلوب."
