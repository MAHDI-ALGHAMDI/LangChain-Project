"""تهيئة قاعدة البيانات SQLite وفهرس اللوائح في ChromaDB.

الاستخدام:  python scripts/seed_data.py
"""

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from src.analytics import FootfallAnalytics  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.database import seed_demo_data  # noqa: E402
from src.errors import AssistantError  # noqa: E402
from src.rag import RegulationsStore  # noqa: E402


def main() -> int:
    settings = get_settings()
    try:
        count = seed_demo_data(settings.db_path)
        print(f"✔ قاعدة البيانات: {count} سجلًا ساعيًا ← {settings.db_path}")
        snap = FootfallAnalytics(settings.db_path).zone_occupancy()
        print(f"  «الآن» في البيانات: {snap['now']}")
        for z in snap["zones"]:
            print(f"  - {z['zone']}: {z['occupancy']}/{z['max_capacity']} = {z['occupancy_pct']}% ({z['risk_level']})")

        store = RegulationsStore(settings=settings)
        chunks = store.build(force=True)
        print(f"✔ فهرس اللوائح: {chunks} مقطعًا (التضمين: {store.embedding_name}) ← {settings.chroma_dir}")
    except AssistantError as exc:
        print(f"✘ {exc.user_message}")
        return 1
    print("تم. شغّل الواجهة بالأمر: streamlit run app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
