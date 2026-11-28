"""نظام RAG كامل: تحميل ← تقسيم ← تضمين ← تخزين (ChromaDB) ← استرجاع."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
from pathlib import Path

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")  # إيقاف إحصاءات Chroma

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from .config import Settings, get_settings
from .errors import MissingAPIKeyError, UnsupportedFileError

logging.getLogger("chromadb").setLevel(logging.ERROR)

# ====================================================================== التضمين المحلي

_TASHKEEL = re.compile(r"[ؗ-ًؚ-ْٰـ]")  # التشكيل والتطويل
_TOKEN = re.compile(r"[ء-ي0-9A-Za-z%]+")

ARABIC_STOPWORDS = {
    "في", "من", "الى", "إلى", "على", "عن", "مع", "او", "أو", "ثم", "هو", "هي", "هذا", "هذه",
    "ذلك", "تلك", "التي", "الذي", "الذين", "ما", "ماذا", "متى", "كيف", "كم", "هل", "اين", "أين",
    "لا", "لم", "لن", "قد", "كل", "عند", "بعد", "قبل", "حتى", "اذا", "إذا", "كان", "كانت", "يكون",
    "تكون", "يجب", "او", "بين", "عبر", "حسب", "لكل", "غير", "ان", "أن", "إن", "انا", "نحن",
    "اي", "أي", "به", "بها", "له", "لها", "فيه", "فيها", "منه", "منها", "عليه", "عليها", "و",
    "يتم", "تم", "افعل", "نفعل", "اريد", "نريد", "the", "a", "of", "and", "to", "in",
}

_PREFIXES = ("وال", "بال", "فال", "كال", "لل", "ال")


def normalize_arabic(text: str) -> str:
    text = _TASHKEEL.sub("", text)
    text = re.sub("[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    return text.lower()


def _strip_prefix(token: str) -> str:
    for prefix in _PREFIXES:
        if token.startswith(prefix) and len(token) - len(prefix) >= 2:
            return token[len(prefix):]
    if token.startswith("و") and len(token) > 3:  # واو العطف
        return token[1:]
    return token


def tokenize(text: str) -> list[str]:
    tokens = []
    for raw in _TOKEN.findall(normalize_arabic(text)):
        if raw in ARABIC_STOPWORDS:
            continue
        token = _strip_prefix(raw)
        if token and token not in ARABIC_STOPWORDS:
            tokens.append(token)
    return tokens


class LocalHashEmbeddings(Embeddings):
    """تضمين محلي بلا إنترنت ولا مفتاح، يدعم العربية.

    - يزيل التشكيل وأداة التعريف «ال» وكلمات التوقف.
    - يستخدم الكلمات (وزن 1) والمقاطع الحرفية الثلاثية (وزن 0.25).
    - Hashing Trick إلى متجه بطول ثابت (1024) مُطبَّع (طوله = 1).
    """

    def __init__(self, dim: int = 1024, word_weight: float = 1.0, ngram_weight: float = 0.25):
        self.dim = dim
        self.word_weight = word_weight
        self.ngram_weight = ngram_weight

    def _index(self, feature: str) -> tuple[int, float]:
        digest = hashlib.md5(feature.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % self.dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        return idx, sign

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in tokenize(text):
            i, s = self._index("w:" + token)
            vec[i] += s * self.word_weight
            padded = f"#{token}#"
            for k in range(len(padded) - 2):
                i, s = self._index("g:" + padded[k:k + 3])
                vec[i] += s * self.ngram_weight
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0:
            return vec
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def build_embeddings(settings: Settings) -> tuple[Embeddings, str]:
    """Google gemini-embedding-001 إن وُجد المفتاح (أو طُلب صراحة)، وإلا التضمين المحلي."""
    mode = settings.embedding_provider
    if mode == "google" or (mode == "auto" and settings.google_api_key):
        if not settings.google_api_key:
            raise MissingAPIKeyError("مفتاح GOOGLE_API_KEY غير موجود في ملف .env (مطلوب لتضمين Google).")
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        emb = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001", google_api_key=settings.google_api_key
        )
        return emb, "google"
    return LocalHashEmbeddings(), "local"


# ====================================================================== مستودع اللوائح

class RegulationsStore:
    """يغلف خط RAG كاملًا ويوفر search() و as_retriever()."""

    HEADERS = [("#", "document"), ("##", "article")]

    def __init__(
        self,
        regulations_dir: str | Path | None = None,
        persist_dir: str | Path | None = None,
        embeddings: Embeddings | None = None,
        embedding_name: str | None = None,
        settings: Settings | None = None,
    ):
        self.settings = settings or get_settings()
        self.regulations_dir = Path(regulations_dir or self.settings.regulations_dir)
        self.persist_dir = Path(persist_dir or self.settings.chroma_dir)
        if embeddings is None:
            embeddings, embedding_name = build_embeddings(self.settings)
        self.embeddings = embeddings
        self.embedding_name = embedding_name or "custom"
        self.collection_name = f"regulations_{self.embedding_name}"  # مجموعة لكل نموذج تضمين
        self._store = None

    # ------------------------------------------------------------ 1) التحميل
    def load_documents(self) -> list[Document]:
        if not self.regulations_dir.exists():
            raise UnsupportedFileError(f"مجلد اللوائح غير موجود: {self.regulations_dir}")
        files = sorted(self.regulations_dir.glob("*.md"))
        if not files:
            raise UnsupportedFileError("مجلد اللوائح لا يحتوي على أي ملف .md.")
        docs = []
        for path in files:
            try:
                text = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError) as exc:
                raise UnsupportedFileError(f"تعذر قراءة الملف {path.name}: {exc}") from exc
            if text.strip():
                docs.append(Document(page_content=text, metadata={"source": path.name}))
        if not docs:
            raise UnsupportedFileError("ملفات اللوائح فارغة.")
        return docs

    # ------------------------------------------------------------ 2) التقسيم
    def split_documents(self, docs: list[Document]) -> list[Document]:
        header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=self.HEADERS, strip_headers=True)
        length_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            separators=["\n\n", "\n", "- ", "، ", ". ", " ", ""],
        )
        chunks: list[Document] = []
        for doc in docs:
            for section in header_splitter.split_text(doc.page_content):
                meta = {
                    "source": doc.metadata["source"],
                    "document": section.metadata.get("document", ""),
                    "article": section.metadata.get("article", ""),
                }
                if not section.page_content.strip():
                    continue
                for piece in length_splitter.split_text(section.page_content):
                    content = f"{meta['article']}\n{piece}" if meta["article"] else piece
                    chunks.append(Document(page_content=content, metadata=dict(meta)))
        return chunks

    # ------------------------------------------------------------ 3+4) التضمين والتخزين
    def _vectorstore(self):
        if self._store is None:
            from langchain_chroma import Chroma

            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=str(self.persist_dir),
            )
        return self._store

    @staticmethod
    def _chunk_id(doc: Document) -> str:
        key = f"{doc.metadata['source']}|{doc.metadata.get('article', '')}|{doc.page_content}"
        return hashlib.md5(key.encode("utf-8")).hexdigest()

    def build(self, force: bool = False) -> int:
        """يبني الفهرس (إن لم يكن موجودًا) ويعيد عدد المقاطع."""
        store = self._vectorstore()
        if force:
            store.reset_collection()
        elif self.count() > 0:
            return self.count()
        chunks = self.split_documents(self.load_documents())
        ids = [self._chunk_id(c) for c in chunks]
        unique = dict(zip(ids, chunks))  # معرفات ثابتة تمنع التكرار
        store.add_documents(list(unique.values()), ids=list(unique.keys()))
        return self.count()

    def count(self) -> int:
        try:
            return self._vectorstore()._collection.count()
        except Exception:
            return 0

    @property
    def is_ready(self) -> bool:
        return self.count() > 0

    # ------------------------------------------------------------ 5) الاسترجاع
    def search(self, query: str, k: int | None = None) -> list[Document]:
        if not query or not query.strip():
            return []
        if not self.is_ready:
            self.build()
        return self._vectorstore().similarity_search(query, k=k or self.settings.retrieval_k)

    def search_with_scores(self, query: str, k: int | None = None) -> list[tuple[Document, float]]:
        if not query or not query.strip():
            return []
        if not self.is_ready:
            self.build()
        return self._vectorstore().similarity_search_with_score(query, k=k or self.settings.retrieval_k)

    def as_retriever(self, k: int | None = None):
        return self._vectorstore().as_retriever(search_kwargs={"k": k or self.settings.retrieval_k})
