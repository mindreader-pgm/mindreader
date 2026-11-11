"""Boards from page annotations: the site states what its items and attributes are.

A page can say what a board is in two ways, and both are read:

* schema.org microdata: `itemscope` on each item and `itemprop="price"` on its fields.
  This is the standard way sites describe content to search engines at the element level.
  JSON-LD gives values but not the elements that show them, so it cannot tell which cell a
  user looked at.
* MindReader attributes, a minimal equivalent:
  - `data-mr-item="<list>"` on each item; optionally `data-mr-key="<id or path>"`;
  - `data-mr-field="<attribute>"` on each field element; optionally `data-mr-type="price"`;
  - `data-mr-profile="<key>"` on the root of one item's own page. Its fields carry
    `data-mr-field` too.

Real sites do not carry such markup yet. For the demo, `sites.json` plays the site provider:
per-site XPath rules (verified against the hand-labelled gold in scripts/board/gold.json) add the
`data-mr-*` attributes the provider would have written. Pages with no annotation fall back to
the heuristic converter (extract.py).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urljoin

from lxml import etree

from .kinds import PLACEHOLDER, norm, value_kind

SITES = Path(__file__).with_name("sites.json")
NS = {"re": "http://exslt.org/regular-expressions"}

# schema.org property -> MindReader column type
SCHEMA_TYPES = {
    "name": "name", "headline": "name", "title": "name", "email": "email", "telephone": "phone",
    "price": "price", "lowPrice": "price", "ratingValue": "rating", "reviewCount": "reviews",
    "jobTitle": "position", "workLocation": "office", "address": "office", "url": "url",
    "image": "image", "brand": "text", "author": "text", "datePublished": "date",
    "description": "text", "knowsAbout": "research", "affiliation": "lab",
}
NOT_A_NEED = {"name", "image"}


def _eid(el) -> str:
    from .extract import ID_ATTR

    return el.get(ID_ATTR, "")


def _text(el) -> str:
    if el.tag == "img":
        return norm(el.get("alt"))
    if el.tag == "meta":
        return norm(el.get("content"))
    return norm(" ".join(el.itertext()))


def load_sites(path: Path | None = None) -> list[dict]:
    return json.loads((path or SITES).read_text(encoding="utf-8"))["sites"]


def apply_site_rules(root, url: str | None, sites: list[dict] | None = None) -> str | None:
    """Write the data-mr-* markup a site provider would have written. Returns the rule name."""
    if not url:
        return None
    for site in sites if sites is not None else load_sites():
        if not re.search(site["url"], url):
            continue
        for li, lst in enumerate(site.get("lists", [])):
            name = lst.get("name", f"{site['name']}:{li}")
            for item in root.xpath(lst["items"], namespaces=NS):
                if not isinstance(item, etree._Element) or item.get("data-mr-item"):
                    continue
                item.set("data-mr-item", name)
                _mark_fields(item, lst["fields"])
        if "profile" in site:
            body = root.find("body") if root.find("body") is not None else root
            body.set("data-mr-profile", "")
            _mark_fields(root, site["profile"]["fields"])
            if site["profile"].get("title"):
                for t in root.xpath(site["profile"]["title"], namespaces=NS)[:1]:
                    if isinstance(t, etree._Element):
                        t.set("data-mr-title", "")
        return site["name"]
    return None


def _mark_fields(scope, fields: dict):
    for fname, spec in fields.items():
        for el in scope.xpath(spec["xpath"], namespaces=NS):
            if isinstance(el, etree._Element) and not el.get("data-mr-field"):
                el.set("data-mr-field", fname)
                el.set("data-mr-type", spec.get("type", "text"))


def has_annotations(root) -> bool:
    return bool(root.xpath("//*[@data-mr-item or @data-mr-profile or @itemscope][1]"))


def extract_annotated(root, url: str | None = None):
    """Boards from data-mr-* or microdata markup; None if the page has none."""
    from .extract import Board, Cell, Column, Item, _url_key

    groups: dict[str, list] = {}
    for el in root.xpath("//*[@data-mr-item]"):
        groups.setdefault("mr:" + el.get("data-mr-item"), []).append(el)
    for el in root.xpath("//*[@itemscope][not(@itemprop)]"):  # top-level microdata items
        if el.xpath("ancestor::*[@itemscope]") or el.xpath("ancestor-or-self::*[@data-mr-item]"):
            continue
        groups.setdefault(f"md:{el.get('itemtype', '')}:{_eid(el.getparent())}", []).append(el)
    boards = []
    for gid, items in groups.items():
        microdata = gid.startswith("md:")
        rows, order = [], []
        for it in items:
            fields = _fields(it, microdata)
            rows.append(fields)
            for f in fields:
                if f not in order:
                    order.append(f)
        if len(items) < 2 or not order:
            continue
        columns, cols_idx = [], {}
        for j, f in enumerate(order):
            els = [e for r in rows for e in r.get(f, [])]
            typ = _field_type(f, els, microdata)
            cover = sum(f in r for r in rows) / len(rows)
            columns.append(Column(f"mr:{f}", typ, f, None, j, round(cover, 3)))
            cols_idx[f] = j
        out = []
        for it, fields in zip(items, rows, strict=True):
            cells = {}
            for f, els in fields.items():
                kept = [e for e in els if _text(e) and _text(e).lower() not in PLACEHOLDER]
                texts = [_text(e) for e in kept]
                if texts:
                    links = [_abs(_link(e), url) for e in kept]
                    href = next((h for h in links if h), None)
                    cells[cols_idx[f]] = Cell([_eid(e) for e in els], " / ".join(texts), href,
                                              texts, links)
            key = it.get("data-mr-key") or _own_link(it, items)
            title_j = next((j for j, c in enumerate(columns) if c.type == "name" and j in cells),
                           None)
            title = cells[title_j].text if title_j is not None else (
                next(iter(cells.values())).text if cells else "")
            out.append(Item(_eid(it), _url_key(key) if key and not key.startswith("#") else
                            (key or f"#{_eid(it)}"), title, cells))
        parent = items[0].getparent()
        boards.append(Board("list", _eid(parent), out, columns,
                            float(len(out) * len(columns)), list(items), parent))
    prof = root.xpath("//*[@data-mr-profile]")
    if prof:
        p = prof[0]
        fields = {}
        for el in root.xpath("//*[@data-mr-field][not(ancestor::*[@data-mr-item])]"):
            fields.setdefault(el.get("data-mr-field"), []).append(el)
        columns, cells = [], {}
        for j, (f, els) in enumerate(fields.items()):
            kept = [e for e in els if _text(e)]
            texts = [_text(e) for e in kept]
            if not texts:
                continue
            j = len(columns)
            columns.append(Column(f"mr:{f}", _field_type(f, els, False), f, None, j, 1.0))
            links = [_abs(_link(e), url) for e in kept]
            cells[j] = Cell([_eid(e) for e in els], " / ".join(texts)[:2000],
                            next((h for h in links if h), None), texts, links)
        title_el = root.xpath("//*[@data-mr-title]")
        title = _text(title_el[0]) if title_el else ""
        key = p.get("data-mr-profile") or (_url_key(url) if url else "#page")
        if columns:
            boards.append(Board("profile", _eid(p), [Item(_eid(p), key, title, cells)], columns,
                                float(len(columns)), [], p))
    return boards or None


def _fields(item, microdata: bool) -> dict[str, list]:
    out: dict[str, list] = {}
    if microdata:
        for el in item.xpath(".//*[@itemprop]"):
            # properties of nested items (offers/price) belong to this item too
            for prop in el.get("itemprop").split():
                if el.get("itemscope") is None:
                    out.setdefault(prop, []).append(el)
    else:
        for el in item.xpath(".//*[@data-mr-field]"):
            if el.xpath("ancestor::*[@data-mr-item][1]")[0] is item:
                out.setdefault(el.get("data-mr-field"), []).append(el)
    return out


def _field_type(name: str, els: list, microdata: bool) -> str:
    declared = Counter(e.get("data-mr-type") for e in els if e.get("data-mr-type"))
    if declared:
        return declared.most_common(1)[0][0]
    if microdata and name in SCHEMA_TYPES:
        return SCHEMA_TYPES[name]
    kinds = Counter(value_kind(_text(e), _link(e), e.tag) for e in els)
    return kinds.most_common(1)[0][0] if kinds else "text"


def _abs(href: str | None, base: str | None) -> str | None:
    """An absolute link for display, or None for scripts and in-page anchors."""
    if not href or href.startswith(("javascript:", "#")):
        return None
    return href if href.startswith(("mailto:", "tel:")) or not base else urljoin(base, href)


def _link(el) -> str | None:
    for a in [el, *el.iterancestors()]:
        if a.tag == "a" and a.get("href"):
            return a.get("href")
        if a.get("data-mr-item") is not None or a.get("itemscope") is not None:
            break
    a = el.find(".//a[@href]")
    return a.get("href") if a is not None else None


def _own_link(item, items) -> str | None:
    """The first link in the item that no other item shares (its own page)."""
    def hrefs(it):
        return [a.get("href") for a in it.iter("a") if a.get("href")
                and not a.get("href").startswith(("mailto:", "tel:", "javascript:", "#"))]

    shared = Counter(h for it in items for h in set(hrefs(it)))
    return next((h for h in hrefs(item) if shared[h] == 1), None)
