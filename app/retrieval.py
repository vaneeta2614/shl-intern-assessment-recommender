"""
Loads the scraped SHL catalog and provides keyword-based retrieval
(TF-IDF + cosine similarity) over it.

Why TF-IDF instead of embeddings: it's zero-cost, zero-dependency-risk
(no external embedding API needed), deterministic, and fast enough for a
~380-row catalog on every request. It also makes candidate retrieval
auditable — every recommendation the LLM sees is byte-for-byte from our
own JSON, so hallucinated names/URLs cannot enter the pool in the first
place; they can only be filtered out downstream, which is a second line
of defense (see agent.py validate_recommendations).
"""
import json
import os
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path(__file__).parent.parent / "data"
FULL_CATALOG = DATA_DIR / "catalog.json"
SEED_CATALOG = DATA_DIR / "catalog_seed.json"


def _catalog_path() -> Path:
    override = os.environ.get("CATALOG_PATH")
    if override:
        return Path(override)
    if FULL_CATALOG.exists():
        return FULL_CATALOG
    return SEED_CATALOG


class Catalog:
    def __init__(self, path: Path | None = None):
        self.path = path or _catalog_path()
        self.items = json.loads(self.path.read_text())
        self._by_url = {i["url"]: i for i in self.items}
        self._by_name_lower = {i["name"].lower(): i for i in self.items}
        self._docs = [self._doc_text(i) for i in self.items]
        self._vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self._matrix = self._vectorizer.fit_transform(self._docs) if self._docs else None

    @staticmethod
    def _doc_text(item: dict) -> str:
        parts = [
            item.get("name", ""),
            item.get("description", ""),
            " ".join(item.get("test_type_names", [])),
            item.get("job_levels", ""),
            item.get("languages", ""),
        ]
        return " \n".join(p for p in parts if p)

    def __len__(self):
        return len(self.items)

    def get_by_url(self, url: str) -> dict | None:
        return self._by_url.get(url)

    def get_by_name(self, name: str) -> dict | None:
        return self._by_name_lower.get(name.lower())

    def is_valid(self, name: str, url: str) -> bool:
        item = self._by_url.get(url)
        return item is not None and item["name"].lower() == name.lower()

    def search(self, query: str, top_k: int = 15) -> list[dict]:
        if not query.strip() or self._matrix is None:
            return self.items[:top_k]
        q_vec = self._vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self._matrix)[0]
        ranked_idx = sims.argsort()[::-1][:top_k]
        return [self.items[i] for i in ranked_idx if sims[i] > 0] or self.items[:top_k]

    def filter_by_type(self, items: list[dict], type_letters: list[str]) -> list[dict]:
        if not type_letters:
            return items
        wanted = {t.upper() for t in type_letters}
        return [i for i in items if wanted & set(i.get("test_type", []))]


_catalog_singleton: Catalog | None = None


def get_catalog() -> Catalog:
    global _catalog_singleton
    if _catalog_singleton is None:
        _catalog_singleton = Catalog()
    return _catalog_singleton
