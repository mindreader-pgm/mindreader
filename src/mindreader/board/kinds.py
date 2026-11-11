"""Value kinds and column types for boards extracted from web pages.

A *kind* is what a single value looks like (an e-mail address, a phone number, free text).
A column *type* is the board-level name the converter gives a column, from the majority kind,
its label, or a small lexicon. The need model never sees these names: it uses only the column
identity and display order, so a type is a label for people and for merging list and detail
pages, not a model input.
"""

from __future__ import annotations

import re
from collections import Counter

EMAIL = re.compile(r"^[\w.+-]+@[\w-]+(\.[\w-]+)+$")
# one phone number: optional country/area code, then 3-4 and 4 digits ((02) 880-7254, 1577-7011)
PHONE = re.compile(r"^(tel\.?|phone|전화)?\s*:?\s*(\+\d{1,3}[\s-]?)?(\(?0?\d{1,3}\)?[\s.\-]?)?"
                   r"\d{3,4}[\s.\-]\d{4}$", re.IGNORECASE)
OFFICE = re.compile(r"(\d+\s*동\s*\d+[\d\-]*\s*호|\b(room|rm\.?|bldg\.?|building)\s*\d+"
                    r"|^[A-Z]{0,2}\d{1,3}-[A-Z]?\d{2,4}[A-Z]?$)", re.IGNORECASE)  # MIT 32-G516
URL = re.compile(r"^(https?://|www\.)\S+$", re.IGNORECASE)
DATE = re.compile(r"^\d{4}\s*[./\-년]\s*\d{1,2}(\s*[./\-월]\s*\d{1,2}\s*일?)?\.?"
                  r"(\s+\d{1,2}:\d{2}(:\d{2})?)?$")
PRICE = re.compile(r"(₩|\$|€|£|\bKRW\b|\d\s*원\b)")
RATING = re.compile(r"(★|☆|^\d(\.\d)?\s*/\s*5$|^\d(\.\d)?\s*(점|stars?)$)", re.IGNORECASE)
NUMBER = re.compile(r"^[\d,.\s%]+$")
PERCENT = re.compile(r"^[-−]?\d+(\.\d+)?\s*%$")
REVIEWS = re.compile(r"^((후기|리뷰|상품평|평가|reviews?|ratings?)\s*\(?\s*[\d,.]+\s*[천만kK]?\+?\s*\)?\s*(개|건)?|"
                     r"\(\s*[\d,]+\s*\)|[\d,.]+\s*[천만kK]?\+?\s*(개|건)?\s*(후기|리뷰|reviews?|ratings?))$",
                     re.IGNORECASE)
PLACEHOLDER = {"-", "—", "–", "n/a", "na", "none", "없음", "."}

# kinds that keep their identity in column keys; everything else is free text
STRUCTURAL = {"email", "phone", "office", "url", "image", "date", "price", "rating", "percent",
              "reviews"}

LEXICON = {  # column type -> words in a column's label or values (ko / en); first match wins
    "advisor": ("지도교수", "advisor", "supervisor"),
    "research": ("연구 분야", "연구분야", "research", "관심 분야", "interests"),
    "education": ("학력", "education"),
    "career": ("경력", "career", "experience", "employment"),
    "awards": ("수상", "award", "honor"),
    "duty": ("담당", "업무", "duties", "responsibilit"),
    "office": ("office", "room", "사무실", "교수연구실", "연구실 위치", "랩실", "위치"),
    "lab": ("연구실", "laboratory", " lab", "lab ", "랩"),
    "position": ("교수", "professor", "강사", "lecturer", "조교", "연구원", "researcher",
                 "직원", "staff", "주임", "학과장", "dean", "chair"),
    "shipping": ("배송", "도착", "delivery", "shipping", "로켓", "출고"),
    "popularity": ("보는 중", "구매 중", "구매중", "판매 ", "sold", "viewing", "찜"),
    "stock": ("재고", "품절", "in stock", "out of stock", "sold out"),
}
# types that only a label can name; a value never suggests them
LABEL_TYPES = {"research", "education", "career", "awards", "advisor", "duty", "office"}


def norm(s: str | None) -> str:
    return " ".join((s or "").split())


def value_kind(text: str, href: str | None = None, tag: str = "") -> str:
    t = norm(text)
    h = (href or "").lower()
    if tag == "img":
        return "image"
    if h.startswith("mailto:") or EMAIL.match(t):
        return "email"
    if DATE.match(t):
        return "date"
    if h.startswith("tel:") or all(PHONE.match(x) for x in re.split(r"\s*[/,]\s*", t) if x):
        return "phone"
    if OFFICE.search(t) and len(t) <= 60:
        return "office"
    if URL.match(t):
        return "url"
    if PRICE.search(t) and any(c.isdigit() for c in t) and len(t) <= 30:
        return "price"
    if RATING.search(t) and len(t) <= 20:
        return "rating"
    if PERCENT.match(t):
        return "percent"
    if REVIEWS.match(t):
        return "reviews"
    if NUMBER.match(t):
        return "number"
    return "text"


def coarse(kind: str) -> str:
    return kind if kind in STRUCTURAL else "text"


def lexicon_type(words: str, from_label: bool) -> str | None:
    """Type named by a label (any type) or suggested by a value (value types only)."""
    w = f" {norm(words).lower()} "
    for typ, keys in LEXICON.items():
        if not from_label and typ in LABEL_TYPES:
            continue
        if any(k in w for k in keys):
            return typ
    return None


def column_type(kinds: list[str], texts: list[str], label: str | None, is_title: bool) -> str:
    """Board-level type of a column from its values' kinds, its label and a small lexicon."""
    if is_title:
        return "name"
    if label:
        typ = lexicon_type(label, from_label=True)
        if typ:
            return typ
    top, n = Counter(kinds).most_common(1)[0] if kinds else ("text", 0)
    if top in STRUCTURAL and n >= 0.5 * len(kinds):
        return top
    hits = Counter(lexicon_type(t, from_label=False) for t in texts if t)
    hits.pop(None, None)
    if hits:
        typ, m = hits.most_common(1)[0]
        if m >= 0.5 * len(texts):
            return typ
    if top == "number" and texts and all(re.fullmatch(r"[0-5]\.\d", t) for t in texts):
        return "rating"  # 4.8, 3.5: scores out of five without a star
    return "number" if top == "number" else "text"
