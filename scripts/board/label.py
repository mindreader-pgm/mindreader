"""Labelling helper for the board evaluation set (scripts/board/gold.json).

It parses the page but does not run the converter.

    uv run python -I scripts/board/label.py PAGE.html ITEMS_XPATH [name=REL_XPATH ...] [--n 3]
    uv run python -I scripts/board/label.py PAGE.html --grep TEXT    # where does TEXT live?

Prints how many elements ITEMS_XPATH selects and, for the first items, the text each field's
relative XPath selects (several nodes are joined with " / ").
"""

import argparse
from pathlib import Path

from mindreader.board.extract import parse
from mindreader.board.kinds import norm

NS = {"re": "http://exslt.org/regular-expressions"}  # re:test(., "...") in XPaths


def text_of(nodes) -> str:
    out = []
    if not isinstance(nodes, list):
        return norm(str(nodes))
    for n in nodes:
        out.append(norm(n) if isinstance(n, str) else norm(" ".join(n.itertext()))
                   or norm(n.get("alt")))
    return " / ".join(x for x in out if x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("page", type=Path)
    ap.add_argument("items", nargs="?")
    ap.add_argument("fields", nargs="*")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--grep")
    args = ap.parse_args()
    root = parse(args.page.read_text(encoding="utf-8", errors="replace"))
    if args.grep:
        hits = [e for e in root.iter() if isinstance(e.tag, str)
                and args.grep in ((e.text or "") + (e.get("alt") or ""))]
        for e in hits[:5]:
            chain = [f"{a.tag}.{(a.get('class') or '').split(' ')[0][:30]}"
                     for a in [e, *list(e.iterancestors())[:7]]]
            print(" < ".join(chain))
        print(f"{len(hits)} elements contain {args.grep!r}")
        return
    items = root.xpath(args.items, namespaces=NS)
    print(f"{len(items)} items")
    fields = [f.split("=", 1) for f in args.fields]
    for it in items[: args.n]:
        print("  -", " | ".join(f"{k}={text_of(it.xpath(x, namespaces=NS))[:50]}" for k, x in fields))
    for k, x in fields:
        filled = sum(bool(text_of(it.xpath(x, namespaces=NS))) for it in items)
        print(f"  {k}: filled in {filled}/{len(items)}")


if __name__ == "__main__":
    main()
