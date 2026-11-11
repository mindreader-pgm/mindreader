"""Web page -> boards: parallel items x attribute columns (Mouselab-style) for the need model.

Two extractors:

* `extract_lists`: repeated records (a list of professors, a table of labs, product cards).
  Sibling elements with the same tag whose value layouts mostly agree are the items. A value
  is a piece of text, an image with alt text, or a mailto/tel link. Values are aligned into
  columns by their structural path inside the record (tag, first class, nth-of-type) and their
  coarse kind (email, phone, office, ... or text). Paths that never co-occur in one record are
  merged, so a missing field does not shift the others. Innermost valid lists win.
* `extract_profile`: one item's detail page. It reads labelled sections (a heading or <dt>
  and the content up to the next heading) and contact values (email, phone, office, url) that
  are outside any list.

Every element carries an id (`data-mr-id`), so that a browser extension can map events back to
cells. A page without ids (an offline snapshot) is numbered in document order. Text inside
<nav>, <header>, <footer> and <aside> is page chrome and is ignored.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import pairwise
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse

import lxml.html
from lxml import etree

from .annotate import apply_site_rules, extract_annotated, has_annotations
from .kinds import PLACEHOLDER, URL, coarse, column_type, lexicon_type, norm, value_kind

ID_ATTR = "data-mr-id"
DROP = ("script", "style", "noscript", "svg", "template", "iframe", "head", "link", "meta")
CHROME = {"nav", "header", "footer", "aside"}
CLIMB = {"a", "p", "li", "dd", "dt", "td", "th", "h1", "h2", "h3", "h4", "h5", "h6", "label",
         "button", "strong", "b", "em", "small", "span"}
HEADINGS = ("h1", "h2", "h3", "h4", "h5", "h6")
INLINE = {"span", "a", "b", "strong", "em", "i", "small", "sup", "sub", "br", "abbr", "code", "mark",
          "time", "u", "s"}
VARIANT = ("hidden", "odd:", "even:", "hover:", "group-", "first:", "last:", "focus:", "active:")
MIN_ITEMS = 3
MIN_COVER = 0.3  # a column appears in at least this share of the items
GOOD_COVER = 0.6  # a board needs >= 2 columns this common
MIN_SIM = 0.34  # Jaccard of a record's layout with the group's common layout
LABEL_RE = re.compile(r"^([^:：]{1,15})\s*[:：]\s*(\S.*)$")
ROW_BOARD = 12  # boards this small with one layout are rows of one grid (merged)
# query parameters that identify an item; everything else (tracking, search terms) is dropped
ID_PARAMS = {"id", "pid", "pcode", "itemid", "productid", "productno", "prdno", "goodsno",
             "goodsid", "itemno", "no", "idx", "seq"}
PROFILE_KINDS = ("email", "phone", "office", "url", "price", "percent", "rating", "reviews")


@dataclass
class Column:
    key: str  # stable identity inside the board
    type: str  # name / email / phone / office / lab / position / research / text ...
    name: str  # display name: the label if the page has one, else the type
    label: str | None
    pos: int  # display order inside an item
    coverage: float


@dataclass
class Cell:
    eids: list[str]
    text: str  # the values joined with " / "
    href: str | None = None
    parts: list[str] | None = None  # the values one by one (education entries, research areas)
    links: list[str | None] | None = None  # each value's link (absolute), if it is one


@dataclass
class Item:
    eid: str
    key: str  # detail-page path if the item links to one, else "#<eid>"
    title: str
    cells: dict[int, Cell]


@dataclass
class Board:
    kind: str  # "list" or "profile"
    eid: str  # container element
    items: list[Item]
    columns: list[Column]
    score: float = 0.0
    _records: list = field(default_factory=list, repr=False)  # lxml elements (not serialized)
    _el: object = field(default=None, repr=False)

    def to_json(self) -> dict:
        return {"kind": self.kind, "eid": self.eid, "score": self.score,
                "columns": [c.__dict__ for c in self.columns],
                "items": [{"eid": it.eid, "key": it.key, "title": it.title,
                           "cells": {str(j): c.__dict__ for j, c in it.cells.items()}}
                          for it in self.items]}

    def summary(self, n: int = 3) -> str:
        cols = ", ".join(f"{c.name}[{c.type}] {c.coverage:.0%}" for c in self.columns)
        head = (f"{self.kind} board: {len(self.items)} items x {len(self.columns)} columns "
                f"(container {self.eid}): {cols}")
        lines = [head]
        for it in self.items[:n]:
            lines.append("   " + " | ".join(
                f"{self.columns[j].name}={c.text[:30]}" for j, c in sorted(it.cells.items())))
        return "\n".join(lines)


@dataclass
class _Value:
    el: object
    eid: str
    text: str
    href: str | None
    kind: str
    path: tuple
    order: int
    label: str | None = None


def parse(html: str):
    """lxml root with ids on every element and scripts/styles removed."""
    _ENUM_CACHE.clear()
    root = lxml.html.document_fromstring(html)
    if root.find(f".//*[@{ID_ATTR}]") is None:
        for i, el in enumerate(root.iter(etree.Element)):
            el.set(ID_ATTR, str(i))
    for el in list(root.iter(etree.Comment)):
        el.drop_tree()
    for el in list(root.iter(*DROP)):
        el.drop_tree()
    return root


def _eid(el) -> str:
    return el.get(ID_ATTR, "")


def _chrome_ids(root) -> set[str]:
    out = set()
    for el in root.iter(etree.Element):
        if el.tag in CHROME or el.get("role") in ("navigation", "banner", "contentinfo"):
            out.update(_eid(d) for d in el.iter(etree.Element))
    return out


def _cls(el) -> str:
    for c in (el.get("class") or "").split():
        if not any(v in c for v in VARIANT):
            return c
    return ""


_ENUM_CACHE: dict[int, bool] = {}


def _is_enum(par) -> bool:
    """A container of repeated short siblings of one kind (tags, research areas, authors): its
    children are positions in one multi-valued field, not separate fields. Table rows and
    containers whose children differ in class (cse.snu.ac.kr's lab table cells) are not."""
    k = id(par)
    if k not in _ENUM_CACHE:
        kids = [c for c in par if isinstance(c.tag, str) and c.tag not in ("br", "wbr")]
        # two plain siblings are as likely a label/value pair ("구매옵션" | "M"); two links
        # (tags, research areas) or three or more siblings are a list
        linked = all(c.tag == "a" or c.find(".//a") is not None for c in kids)
        _ENUM_CACHE[k] = (
            (len(kids) >= 3 or (len(kids) == 2 and linked))
            and par.tag not in ("tr", "tbody", "thead", "table")
            and len({(c.tag, _cls(c)) for c in kids}) == 1 and kids[0].tag not in ("td", "th")
            and all(0 < len(_text(c)) <= 60 for c in kids))
    return _ENUM_CACHE[k]


def _short_items(par) -> bool:
    """<li>s that are list entries (keywords, sizes) rather than rows of one card's fields
    (Aladin: a title row, an author row, a price row)."""
    lis = [c for c in par if c.tag == "li"]
    return len(lis) >= 2 and all(len(_text(c)) <= 60 for c in lis)


def _step(el) -> tuple:
    par = el.getparent()
    nth = 1  # 0 = a position inside a list (one multi-valued field)
    if par is not None:
        if _is_enum(par) or (el.tag == "li" and _short_items(par)):
            nth = 0
        else:
            nth = [c for c in par if c.tag == el.tag].index(el) + 1
    return (el.tag, _cls(el), nth)


def _path(el, rec) -> tuple:
    steps = []
    while el is not None and el is not rec:
        steps.append(_step(el))
        el = el.getparent()
    return tuple(reversed(steps))


def _strip(path: tuple) -> tuple:
    return tuple((t, c) for t, c, _ in path)


def _enum(path: tuple) -> tuple:
    """Paths already carry nth = 0 for positions inside a list (see _step)."""
    return path


def _href(el, rec, base: str | None, descend: bool = True) -> str | None:
    for a in [el, *el.iterancestors()]:
        if a.tag == "a" and a.get("href"):
            h = a.get("href")
            return urljoin(base, h) if base and not h.startswith(("mailto:", "tel:")) else h
        if a is rec:
            break
    links = [a for a in el.iter("a") if a.get("href")] if descend else []
    if len(links) == 1:
        h = links[0].get("href")
        return urljoin(base, h) if base and not h.startswith(("mailto:", "tel:")) else h
    return None


def _inline_only(el) -> bool:
    return all(d.tag in INLINE for d in el.iterdescendants(etree.Element)) and \
        sum(1 for _ in el.iter("a")) <= 1


def _text(el) -> str:
    """Visible text; pieces in separate tags are joined with a space ("S" "100원" -> "S 100원")."""
    return norm(el.get("alt")) if el.tag == "img" else norm(" ".join(el.itertext()))


def _values(rec, base: str | None, skip: set[str] = frozenset()) -> list[_Value]:
    """Value elements inside `rec`, in document order, labelled, placeholders removed."""
    seen, out = set(), []
    for order, el in enumerate(rec.iter(etree.Element)):
        if _eid(el) in skip:
            continue
        if el.tag == "img":
            if not norm(el.get("alt")):
                continue
        elif not norm((el.text or "") + " ".join((c.tail or "") for c in el)):
            continue
        cur = el
        while cur is not rec and cur.getparent() is not None and cur.getparent() is not rec:
            par = cur.getparent()
            same = _text(par) == _text(cur)
            if par.tag in CLIMB and cur.tag != "img" and (same or _inline_only(par)):
                cur = par
            else:
                break
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        txt = _text(cur)
        if cur.tag != "img" and not _inline_only(cur):
            # e.g. Stanford: <div><h3>name</h3> Assistant Professor …</div> -> the bare text
            own = norm((cur.text or "") + " ".join((c.tail or "") for c in cur))
            if own:
                txt = own
        href = _href(cur, rec, base, descend=txt == _text(cur))  # bare text: not the child's link
        out.append(_Value(cur, _eid(cur), txt, href, value_kind(txt, href, cur.tag),
                          _path(cur, rec), order))
    return _attach_labels(out, th_label=rec.tag != "tr")


def _attach_labels(vals: list[_Value], th_label: bool = True) -> list[_Value]:
    out, pending = [], None
    label_tags = ("dt", "th") if th_label else ("dt",)
    for v in vals:
        t = v.text
        if v.el.tag in label_tags or (t.endswith((":", "：")) and len(t) <= 25):
            pending = t.rstrip(":： ").strip() or None
            continue
        m = LABEL_RE.match(t)
        if m and not URL.match(t) and re.search(r"[^\W\d_]", m.group(1)):
            v.label, v.text = m.group(1).strip(), m.group(2).strip()
            v.kind = value_kind(v.text, v.href, v.el.tag)
        elif pending:
            v.label = pending
        pending = None
        # placeholders ("-") and bare punctuation ("(", ")", "/") carry no value
        if v.text.lower() not in PLACEHOLDER and re.search(r"[^\W_]", v.text):
            out.append(v)
    return out


def _table_headers(rec) -> list[str]:
    if rec.tag != "tr":
        return []
    table = next((a for a in rec.iterancestors() if a.tag == "table"), None)
    if table is None:
        return []
    for tr in table.iter("tr"):
        ths = [c for c in tr if c.tag == "th"]
        if ths and len(ths) == len([c for c in tr if c.tag in ("th", "td")]):
            return [norm(c.text_content()) for c in ths]
    return []


def _build_list(par, recs, base, skip) -> Board | None:
    rows = [_values(r, base, skip) for r in recs]
    sigs = [{(_strip(v.path), coarse(v.kind)) for v in vals} for vals in rows]
    cnt = Counter(k for s in sigs for k in s)
    core = {k for k, c in cnt.items() if c >= 0.5 * len(recs)}
    if len(core) < 2:
        return None
    keep = [i for i, s in enumerate(sigs) if s and len(s & core) / len(s | core) >= MIN_SIM]
    if len(keep) < MIN_ITEMS:
        return None
    recs, rows = [recs[i] for i in keep], [rows[i] for i in keep]
    n = len(recs)

    def key(v):
        return (_enum(v.path), coarse(v.kind))

    occ = defaultdict(set)
    for i, vals in enumerate(rows):
        for v in vals:
            occ[key(v)].add(i)
    groups = defaultdict(list)
    for k in occ:  # same path up to the last step's class, same kind
        sp = _strip(k[0])
        groups[(sp[:-1] + ((sp[-1][0],),) if sp else sp, k[1])].append(k)
    canon = {}
    for keys in groups.values():  # merge layouts of the same field that never co-occur
        keys.sort(key=lambda k: (-len(occ[k]), k[0]))
        merged = []
        for k in keys:
            for m in merged:
                if not occ[k] & m[1]:
                    m[1].update(occ[k])
                    canon[k] = m[0]
                    break
            else:
                merged.append((k, set(occ[k])))
                canon[k] = k
    cols = defaultdict(list)  # canonical key -> [(record index, value)]
    for i, vals in enumerate(rows):
        for v in vals:
            cols[canon[key(v)]].append((i, v))
    cols = {k: vs for k, vs in cols.items() if len({i for i, _ in vs}) >= MIN_COVER * n}
    cols = _constant_labels(cols, n)
    if sum(len({i for i, _ in vs}) >= GOOD_COVER * n for vs in cols.values()) < 2:
        return None
    if _is_spec_table(recs):
        return None

    # the title: the first text value linking to the record's own page, i.e. where the record's
    # first link goes (a product photo and its name open the item; the brand link after the
    # photo goes elsewhere)
    def page_href(v):
        return v.href and not v.href.startswith(("mailto:", "tel:", "javascript:", "#"))

    shared = Counter(h for vals in rows for h in {v.href for v in vals if page_href(v)})
    first_link = Counter()
    for vals in rows:
        hrefs = [v.href for v in vals if page_href(v)]
        if not hrefs:
            continue
        # the first link, unless other records link there too (a shared event banner, a
        # brand, a country); then the first link unique to this record
        own = hrefs[0] if shared[hrefs[0]] == 1 else next(
            (h for h in hrefs if shared[h] == 1), hrefs[0])
        for v in vals:
            if v.href == own and v.kind == "text":
                if key(v) in canon and canon[key(v)] in cols:
                    first_link[canon[key(v)]] += 1
                break
    title_key = None
    if first_link:
        k, c = first_link.most_common(1)[0]
        title_key = k if c >= GOOD_COVER * n else None
    if title_key is None:  # no links: the first short, nearly unique, near-complete text column
        for k in sorted(cols, key=lambda k: sum(v.order for _, v in cols[k]) / len(cols[k])):
            vs = [v for _, v in cols[k]]
            texts = [v.text for v in vs]
            if (k[1] == "text" and len(vs) >= 0.9 * n and len(set(texts)) >= 0.8 * len(texts)
                    and sum(map(len, texts)) / len(texts) <= 40):
                title_key = k
                break

    headers = _table_headers(recs[0])
    ordered = sorted(cols, key=lambda k: sum(v.order for _, v in cols[k]) / len(cols[k]))
    columns, names = [], Counter()
    for pos, k in enumerate(ordered):
        vs = [v for _, v in cols[k]]
        label = Counter(v.label for v in vs if v.label).most_common(1)
        label = label[0][0] if label and label[0][1] >= 0.5 * len(vs) else None
        if not label and headers:
            td = next((a for a in [vs[0].el, *vs[0].el.iterancestors()]
                       if a.getparent() is not None and a.getparent().tag == "tr"), None)
            if td is not None:
                idx = [c for c in td.getparent() if c.tag in ("td", "th")].index(td)
                label = headers[idx] if idx < len(headers) else None
        typ = column_type([v.kind for v in vs], [v.text for v in vs], label, k == title_key)
        name = label or typ
        names[name] += 1
        if names[name] > 1:
            name = f"{name} {names[name]}"
        cover = len({i for i, _ in cols[k]}) / n
        columns.append(Column(f"{k[1]}:{'/'.join(f'{t}.{c}[{j}]' for t, c, j in k[0])}",
                              typ, name, label, pos, round(cover, 3)))
    items = []
    for i, rec in enumerate(recs):
        cells = {}
        for j, k in enumerate(ordered):
            vs = [v for r, v in cols[k] if r == i]
            if vs:
                cells[j] = Cell([v.eid for v in vs], " / ".join(v.text for v in vs), vs[0].href,
                                [v.text for v in vs], [v.href for v in vs])
        title_cell = cells.get(ordered.index(title_key)) if title_key else None
        if title_cell is not None and title_cell.href:
            ikey = _url_key(title_cell.href)
        else:
            ikey = f"#{_eid(rec)}"
        title = title_cell.text if title_cell else next(iter(cells.values())).text
        items.append(Item(_eid(rec), ikey, title, cells))
    n_good = sum(c.coverage >= GOOD_COVER for c in columns)
    if _is_sections(cols, n) or _is_menu(items):
        return None
    return Board("list", _eid(par), items, columns, float(n * n_good), list(recs), par)


def _constant_labels(cols: dict, n: int) -> dict:
    """A column reading the same in every item is no attribute to compare.

    Next to a field it is that field's label (review cards: "상품명" | name, "구매옵션" | M);
    on a button it is a control ("더보기", "댓글"). Both are removed; labels move onto the field.
    """
    def mean_order(k):
        return sum(v.order for _, v in cols[k]) / len(cols[k])

    ordered = sorted(cols, key=mean_order)
    drop = set()
    for a, b in pairwise(ordered):
        va = [v for _, v in cols[a]]
        texts = {v.text for v in va}
        if (a[1] != "text" or len(texts) != 1 or len(va) < GOOD_COVER * n or len(va[0].text) > 15
                or any(v.href for v in va)):  # a label is not a link (a shared brand is)
            continue
        nxt = dict(cols[b])
        pairs = [(v, nxt.get(i)) for i, v in cols[a]]
        sib = sum(w is not None and v.el.getparent() is w.el.getparent() for v, w in pairs)
        if sib >= 0.8 * len(pairs):
            for _, w in cols[b]:
                w.label = w.label or va[0].text
            drop.add(a)
    for k, vs in cols.items():
        if all(v.el.tag == "button" for _, v in vs) and len({v.text for _, v in vs}) == 1:
            drop.add(k)
    return {k: vs for k, vs in cols.items() if k not in drop}


def _is_spec_table(recs) -> bool:
    """Rows of "<th>name</th><td>value</td>" are one item's attributes, not a list of items."""
    if recs[0].tag != "tr" or _table_headers(recs[0]):
        return False
    kv = 0
    for r in recs:  # <th>k</th><td>v</td>, or pairs: <th>k1</th><td>v1</td><th>k2</th><td>v2</td>
        cells = [c for c in r if c.tag in ("th", "td")]
        tags = [c.tag for c in cells]
        kv += bool(cells) and (
            (tags[0] == "th" and all(t == "td" for t in tags[1:]) and len(cells) <= 4)
            or (len(tags) % 2 == 0 and tags == ["th", "td"] * (len(tags) // 2)))
    return kv >= 0.8 * len(recs)


def _is_sections(cols: dict, n: int) -> bool:
    """Headed sections (a heading + an enumerated list each) are a page layout, not items."""
    good = [vs for vs in cols.values() if len({i for i, _ in vs}) >= GOOD_COVER * n]
    if len(good) != 2:
        return False
    head = [vs for vs in good if all(v.el.tag in HEADINGS for _, v in vs)]
    if len(head) != 1:
        return False
    other = good[0] if good[1] is head[0] else good[1]
    per = Counter(i for i, _ in other)
    return sum(c >= 2 for c in per.values()) >= 0.5 * n


def _is_menu(items: list[Item]) -> bool:
    """Navigation menus outside <nav>: nearly every cell is a link, each to a different page.

    A card that is one big link (Coupang's product units) has many linked cells but a single
    destination, so it is not a menu."""
    def page_link(c):
        return bool(c.href) and not c.href.startswith(("mailto:", "tel:"))

    cells = [c for it in items for c in it.cells.values()]
    links = [c for c in cells if page_link(c)]
    if not cells or len(links) < 0.9 * len(cells):
        return False
    ratio = [len({c.href for c in it.cells.values() if page_link(c)})
             / max(1, sum(page_link(c) for c in it.cells.values())) for it in items]
    return sum(ratio) / len(ratio) > 0.5


def _url_key(href: str) -> str:
    """Item identity from a link: the path, plus id-like query parameters unless the path
    already ends in an id. Tracking and search parameters are dropped."""
    p = urlparse(href)
    path = p.path.rstrip("/") or "/"
    if path.rsplit("/", 1)[-1].isdigit():
        return path
    keep = [(k, v) for k, v in parse_qsl(p.query) if k.lower() in ID_PARAMS]
    return path + (f"?{urlencode(keep)}" if keep else "")


def is_detail_url(url: str | None) -> bool:
    """A page addressed by an item id (/people/faculty/1, /products/6908822, ?pcode=...)."""
    if not url:
        return False
    p = urlparse(url)
    return p.path.rstrip("/").rsplit("/", 1)[-1].isdigit() or any(
        k.lower() in ID_PARAMS for k, _ in parse_qsl(p.query))


def extract_lists(root, base: str | None = None) -> list[Board]:
    skip = _chrome_ids(root)
    cands = []
    for par in root.iter(etree.Element):
        if _eid(par) in skip:
            continue
        by = defaultdict(list)
        for c in par:
            if isinstance(c.tag, str):
                by[c.tag].append(c)
        for recs in by.values():
            if len(recs) >= MIN_ITEMS:
                sub = _split_slides(recs)  # slides of two cards each: the cards are the items
                b = _build_list(par, sub or recs, base, skip)
                if b is None and sub:
                    b = _build_list(par, recs, base, skip)
                if b is not None:
                    cands.append(b)
    keep = _select(cands)
    keep = _merge_rows(keep, root, base, skip)
    return sorted(keep, key=lambda b: -b.score)


def _split_slides(recs) -> list | None:
    """Carousel slides that each hold 2+ cards of one kind (Musinsa's home page): the cards,
    not the slides, are the items. A card must carry >= 3 text values (a table cell or a
    single link does not), and the cards must hold most of their slide's text."""
    cards, hits = [], 0
    for r in recs:
        kids = [c for c in r if isinstance(c.tag, str)]
        kinds = Counter((c.tag, _cls(c)) for c in kids)
        if not kinds:
            continue
        kind, k = kinds.most_common(1)[0]
        same = [c for c in kids if (c.tag, _cls(c)) == kind]
        tot = _n_text(r)
        if (k >= 2 and kind[0] not in ("td", "th", "li") and all(_n_text(c) >= 3 for c in same)
                and tot and sum(_n_text(c) for c in same) >= 0.8 * tot):
            hits += 1
            cards.extend(same)
    return cards if hits >= 0.8 * len(recs) and len(cards) >= MIN_ITEMS else None


def _n_text(el, within: set[str] | None = None) -> int:
    n = 0
    for d in el.iter(etree.Element):
        if within is not None and _eid(d) not in within:
            continue
        if norm((d.text or "") + " ".join((c.tail or "") for c in d)):
            n += 1
    return n


def _select(cands: list[Board]) -> list[Board]:
    """Nested lists: an item that holds a small list of its own (a product's size options) is
    still the item, while a wrapper of inner lists (a section holding rows of cards) is not.
    An outer record is an item when it has fields of its own: >= 3 text values outside the
    inner lists, in most of the records that contain one."""
    # the same cards can be found twice (a row of cards, and the cards of all rows via
    # _split_slides): keep the larger list
    dedup, seen = [], []
    for b in sorted(cands, key=lambda b: -len(b._records)):
        ids = {_eid(r) for r in b._records}
        if not any(len(ids & o) >= 0.5 * len(ids) for o in seen):
            dedup.append(b)
            seen.append(ids)
    cands = dedup
    rec_ids = [{_eid(r) for r in b._records} for b in cands]
    anc = [{_eid(a) for a in b._el.iterancestors()} | {b.eid} for b in cands]
    nested = [[j for j in range(len(cands)) if j != i and rec_ids[i] & anc[j]]
              for i in range(len(cands))]
    owner = []
    for i, b in enumerate(cands):
        if not nested[i]:
            owner.append(False)
            continue
        inner = {_eid(d) for j in nested[i] for r in cands[j]._records for d in r.iter()}
        holders = {a for j in nested[i] for a in anc[j]}
        own = [_n_text(r) - _n_text(r, inner) for r in b._records if _eid(r) in holders]
        owner.append(bool(own) and sum(o >= 3 for o in own) >= 0.5 * len(own))
    keep = []
    for i, b in enumerate(cands):
        if nested[i] and not owner[i]:
            continue  # a wrapper of lists
        if any(owner[o] and i in nested[o] for o in range(len(cands))):
            continue  # a field of an outer item
        keep.append(b)
    return keep


def _is_title(el) -> bool:
    """Section titles are headings (11st: <h3 class="c-p-headline__title">). A campaign
    banner's "…__Title" span inside Musinsa's grid is not one."""
    return el.tag in HEADINGS and 0 < len(_text(el)) <= 80


def _runs_without_titles(cluster, root, gorder) -> list[list]:
    """Split boards (in document order) wherever a section title stands between two of them:
    rows of one grid have none; 11st's titled sections ("오늘의 인기상품", …) do."""
    titles = sorted(gorder[_eid(e)] for e in root.iter(etree.Element) if _is_title(e))
    span = {}
    for b in cluster:
        ids = [gorder[_eid(d)] for r in b._records for d in r.iter(etree.Element)]
        span[id(b)] = (min(ids), max(ids))
    cluster = sorted(cluster, key=lambda b: span[id(b)][0])
    runs = [[cluster[0]]]
    for prev, b in pairwise(cluster):
        lo, hi = span[id(prev)][1], span[id(b)][0]
        if any(lo < t < hi for t in titles):
            runs.append([b])
        else:
            runs[-1].append(b)
    return runs


def _merge_rows(boards: list[Board], root, base, skip) -> list[Board]:
    """Grids rendered as rows of a few cards: same container layout and columns -> one list."""
    gorder = {_eid(el): i for i, el in enumerate(root.iter(etree.Element))}
    groups = defaultdict(list)
    for b in boards:
        if len(b.items) <= ROW_BOARD:
            # first class only: CSS-in-JS appends per-variant hashes (… iHQQiX / … bmQMHs)
            groups[(b._el.tag, _cls(b._el), b._records[0].tag)].append(b)
    merged_ids, out = set(), []
    for bs in groups.values():
        def core(b):  # the columns most cards have; rare ones vary from row to row
            return {c.key for c in b.columns if c.coverage >= GOOD_COVER}

        while len(bs) > 1:
            head, rest = bs[0], bs[1:]
            cluster, keys = [head], core(head)
            for b in rest:  # overlap with the cluster so far
                kb = core(b)
                if kb and len(keys & kb) >= 0.6 * min(len(keys), len(kb)):
                    cluster.append(b)
                    keys |= kb
            bs = [b for b in rest if b not in cluster]
            if len(cluster) == 1:
                continue
            for run in _runs_without_titles(cluster, root, gorder):
                if len(run) < 2:
                    continue
                recs = sorted((r for b in run for r in b._records), key=lambda r: gorder[_eid(r)])
                others = [{_eid(a) for a in b._el.iterancestors()} | {b.eid} for b in run[1:]]
                lca = next(a for a in [run[0]._el, *run[0]._el.iterancestors()]
                           if all(_eid(a) in o for o in others))
                m = _build_list(lca, recs, base, skip)
                if m is not None:
                    out.append(m)
                    merged_ids.update(id(b) for b in run)
    return [b for b in boards if id(b) not in merged_ids] + out


def extract_profile(root, url: str | None = None, lists: list[Board] | None = None
                    ) -> Board | None:
    """One item's attributes on its own page: labelled sections plus contact values."""
    skip = _chrome_ids(root)
    if lists is None:
        lists = extract_lists(root, url)
    if not is_detail_url(url) and any(
            len(b.items) >= 8 and sum(c.coverage >= GOOD_COVER for c in b.columns) >= 3
            for b in lists):
        return None  # a list page, not one item's page (an item's page may carry carousels)
    for b in lists:  # values inside list records belong to the lists
        for r in b._records:
            skip.update(_eid(d) for d in r.iter(etree.Element))
    body = root.find("body") if root.find("body") is not None else root
    heads = [h for h in body.iter(*HEADINGS) if _eid(h) not in skip and norm(h.text_content())]
    title_el = None  # the single top-level heading names the item; it is not a section
    if heads:
        top = min(h.tag for h in heads)
        tops = [h for h in heads if h.tag == top]
        if len(tops) == 1 and (len(heads) > 1 or top == "h1"):
            title_el = tops[0]
    secs, covered = [], set()
    for h in body.iter(*HEADINGS, "dt", "th"):
        if _eid(h) in skip or h is title_el or _eid(h) in covered:
            continue
        label = norm(h.text_content())
        if not 1 <= len(label) <= 30:
            continue
        content = []
        if h.tag == "th":  # spec table row: <th>소재</th><td>면 100%</td>[<th>…</th><td>…</td>]
            content = []
            for c in h.itersiblings():
                if c.tag != "td":
                    break
                content.append(c)
            if not content:
                continue
        else:
            for sib in h.itersiblings():
                if sib.tag in (*HEADINGS, "dt") or any(True for _ in sib.iter(*HEADINGS)):
                    break
                content.append(sib)
        vals = [v for c in content for v in _values(c, url, skip)]
        if not vals:
            continue
        secs.append((label, h, vals))
        for c in content:
            covered.update(_eid(d) for d in c.iter(etree.Element))
        covered.add(_eid(h))
    contact, kinds_seen = [], set()
    for v in _values(body, url, skip | covered):
        if v.kind in PROFILE_KINDS and v.kind not in kinds_seen:
            kinds_seen.add(v.kind)
            contact.append(v)
    gorder = {_eid(el): i for i, el in enumerate(root.iter(etree.Element))}
    entries = [(gorder[v.eid], v.kind, v.kind, None, [v]) for v in contact]
    for label, h, vals in secs:
        typ = lexicon_type(label, from_label=True) or "text"
        entries.append((gorder[_eid(h)], typ, label, label, vals))
    if len(entries) < 2:
        return None
    entries.sort(key=lambda e: e[0])
    columns, cells, names = [], {}, Counter()
    for j, (_, typ, name, label, vals) in enumerate(entries):
        names[name] += 1
        if names[name] > 1:
            name = f"{name} {names[name]}"
        columns.append(Column(f"profile:{name}", typ, name, label, j, 1.0))
        cells[j] = Cell([v.eid for v in vals], " / ".join(v.text for v in vals)[:2000],
                        vals[0].href, [v.text for v in vals], [v.href for v in vals])
    title = norm(title_el.text_content()) if title_el is not None else ""
    key = _url_key(url) if url else "#page"
    return Board("profile", _eid(body), [Item(_eid(body), key, title, cells)], columns,
                 float(len(columns)), [], body)


def extract(html: str, url: str | None = None, annotations: bool = True) -> list[Board]:
    """All boards of a page: lists (best first), then the profile if the page has one.

    With `annotations` (the default), a page that states its boards (schema.org microdata or
    data-mr-* markup, written for the demo sites by sites.json) is read from that markup.
    Other pages, and every page with annotations=False, go through the heuristics below."""
    root = parse(html)
    if annotations:
        apply_site_rules(root, url)
        if has_annotations(root):
            boards = extract_annotated(root, url)
            if boards:
                return boards
    lists = extract_lists(root, url)
    prof = extract_profile(root, url, lists)
    return lists + ([prof] if prof is not None else [])
