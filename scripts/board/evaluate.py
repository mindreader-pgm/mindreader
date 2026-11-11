"""Evaluate the page -> board converter against hand-labelled gold boards (scripts/board/gold.json).

    uv run python -I scripts/board/evaluate.py                  # dev pages
    uv run python -I scripts/board/evaluate.py --split heldout --confirm-heldout   # once
    uv run python -I scripts/board/evaluate.py --page coupang_campaign -v

Gold items are found with site-specific XPaths in the raw HTML, independently of the converter.

Items. Each gold list is matched to the converter's list board with the best F1. A converter
item matches a gold item when its record element is the gold item's element, inside it, or
around it, and that holds for exactly one gold item.

Fields. Fields are scored on the matched items whose gold value is non-empty.
- Value accuracy is the share of items whose converter cell contains the gold value, or is
  contained in it with at least half its length, ignoring whitespace. It is taken in the
  board's best column for that field.
- Type accuracy asks whether that column's type is the gold type. A gold "text" field
  accepts any column type that is not a structural kind.

Profiles. Each gold profile field is looked up in the page's profile board in the same way.

The heldout splits need --confirm-heldout, and a whole-split run is refused if its output file
already exists.
"""

import argparse
import json
import re
from pathlib import Path

from lxml import etree

from mindreader.board.extract import ID_ATTR, extract, parse
from mindreader.board.kinds import PLACEHOLDER, STRUCTURAL, norm
from mindreader.board.session import Session

ROOT = Path(__file__).resolve().parents[2]
GOLD = Path(__file__).with_name("gold.json")
WEB = ROOT / "data" / "raw" / "web"
OUT = ROOT / "outputs"
NS = {"re": "http://exslt.org/regular-expressions"}
ORACLE = False  # --oracle: read the page annotations (sites.json rules) instead of heuristics


def text_of(res) -> str:
    if not isinstance(res, list):
        return norm(str(res))
    out = []
    for n in res:
        t = norm(n) if isinstance(n, str) else (norm(" ".join(n.itertext())) or norm(n.get("alt")))
        if t and t.lower() not in PLACEHOLDER:
            out.append(t)
    return " / ".join(out)


def squash(s: str) -> str:
    return re.sub(r"\s+", "", s or "").lower()


NUMERIC = {"price", "percent", "reviews", "rating", "number", "phone", "popularity"}


def same_value(gold: str, cell: str, gold_type: str = "text") -> bool:
    g, c = squash(gold), squash(cell)
    if not g or not c:
        return False
    if gold_type in NUMERIC:  # "후기 83개" and "(83)" are the same count
        dg, dc = re.sub(r"\D", "", g), re.sub(r"\D", "", c)
        if dg and dg == dc:
            return True
    return g in c or (c in g and len(c) >= 0.5 * len(g))


def field_score(pairs, gold_vals, board, gold_type):
    """Best column for one field: (value accuracy, column index or None, n scored).

    Ties (a photo's alt text also holds the name) go to the column of the gold type, then to
    the column whose cells equal the gold value most often."""
    idx = [k for k, (_, g) in enumerate(pairs) if gold_vals[g]]
    if not idx:
        return None, None, 0
    best, best_j = None, None
    for j, col in enumerate(board.columns):
        cells = [pairs[k][0].cells[j].text if j in pairs[k][0].cells else "" for k in idx]
        golds = [gold_vals[pairs[k][1]] for k in idx]
        hits = sum(same_value(g, c, gold_type) for g, c in zip(golds, cells, strict=True))
        exact = sum(squash(g) == squash(c) for g, c in zip(golds, cells, strict=True))
        key = (hits, type_ok(gold_type, col.type), exact)
        if best is None or key > best:
            best, best_j = key, j
    return best[0] / len(idx), best_j, len(idx)


def type_ok(gold_type: str, col_type: str) -> bool:
    if gold_type == "text":
        return col_type not in STRUCTURAL
    return gold_type == col_type


def match_items(board, gold_els, anc):
    """Pairs (converter item, gold element index), one-to-one."""
    gold_ids = [g.get(ID_ATTR) for g in gold_els]
    pos = {e: k for k, e in enumerate(gold_ids)}
    pairs, used = [], set()
    for it in board.items:
        r = it.eid
        cand = {pos[g] for g in gold_ids if g == r or g in anc.get(r, ()) or r in anc.get(g, ())}
        if len(cand) == 1:
            k = cand.pop()
            if k not in used:
                used.add(k)
                pairs.append((it, k))
    return pairs


def eval_page(pid, spec, verbose=False) -> dict:
    html = (WEB / spec["file"]).read_text(encoding="utf-8", errors="replace")
    root = parse(html)  # the same document-order ids as extract() assigns
    anc = {}
    for el in root.iter(etree.Element):
        anc[el.get(ID_ATTR)] = {a.get(ID_ATTR) for a in el.iterancestors()}
    boards = extract(html, spec.get("url"), annotations=ORACLE)
    lists = [b for b in boards if b.kind == "list"]
    profiles = [b for b in boards if b.kind == "profile"]
    res = {"page": pid, "split": spec["split"], "n_boards": len(boards),
           "lists": [], "profile": None, "spurious_profile": bool(profiles) and
           "profile" not in spec,
           # what a session that arrived on this page from nowhere would keep
           "spurious_after_session": "profile" not in spec and any(
               b.kind == "profile" for b in Session(None).keep_boards(boards))}
    for li, gl in enumerate(spec.get("lists", [])):
        gold_els = root.xpath(gl["items"], namespaces=NS)
        best = None
        for rank, b in enumerate(lists):
            pairs = match_items(b, gold_els, anc)
            p = len(pairs) / max(1, len(b.items))
            r = len(pairs) / max(1, len(gold_els))
            f1 = 2 * p * r / (p + r) if p + r else 0.0
            if best is None or f1 > best["f1"]:
                best = {"f1": f1, "precision": p, "recall": r, "rank": rank, "board": b,
                        "pairs": pairs}
        out = {"list": li, "gold_items": len(gold_els), "f1": 0.0, "precision": 0.0,
               "recall": 0.0, "rank": None, "fields": {}}
        if best is not None and best["f1"] > 0:
            b, pairs = best["board"], best["pairs"]
            out |= {k: best[k] for k in ("f1", "precision", "recall", "rank")}
            out["board_items"] = len(b.items)
            for name, fs in gl["fields"].items():
                vals = [text_of(g.xpath(fs["xpath"], namespaces=NS)) for g in gold_els]
                acc, j, n = field_score(pairs, vals, b, fs["type"])
                if acc is None:
                    continue
                col = b.columns[j]
                out["fields"][name] = {"acc": acc, "n": n, "col": col.name, "col_type": col.type,
                                       "type_ok": acc >= 0.5 and type_ok(fs["type"], col.type),
                                       "gold_type": fs["type"]}
        else:
            for name in gl["fields"]:
                out["fields"][name] = {"acc": 0.0, "n": len(gold_els), "col": None,
                                       "col_type": None, "type_ok": False,
                                       "gold_type": gl["fields"][name]["type"]}
        res["lists"].append(out)
    if "profile" in spec:
        prof = profiles[0] if profiles else None
        pf = {"found": prof is not None, "fields": {}}
        for name, fs in spec["profile"]["fields"].items():
            g = text_of(root.xpath(fs["xpath"], namespaces=NS))
            if not g:
                continue
            hit = None
            if prof is not None:
                cands = [prof.columns[j] for j, c in prof.items[0].cells.items()
                         if same_value(g, c.text, fs["type"])]
                cands.sort(key=lambda c: not type_ok(fs["type"], c.type))
                hit = cands[0] if cands else None
            pf["fields"][name] = {"acc": float(hit is not None), "col": hit.name if hit else None,
                                  "col_type": hit.type if hit else None,
                                  "type_ok": hit is not None and type_ok(fs["type"], hit.type),
                                  "gold_type": fs["type"]}
        res["profile"] = pf
    if verbose:
        print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return res


def summarize(results) -> dict:
    lists = [li for r in results for li in r["lists"]]
    lf = [f for li in lists for f in li["fields"].values()]
    pf = [f for r in results if r["profile"] for f in r["profile"]["fields"].values()]

    def mean(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    return {"pages": len(results), "gold_lists": len(lists),
            "list_f1": mean([li["f1"] for li in lists]),
            "list_found": mean([li["f1"] >= 0.8 for li in lists]),
            "list_top1": mean([li["rank"] == 0 and li["f1"] >= 0.8 for li in lists]),
            "field_value_acc": mean([f["acc"] for f in lf]),
            "field_type_acc": mean([f["type_ok"] for f in lf]),
            "profile_pages": sum(r["profile"] is not None for r in results),
            "profile_value_acc": mean([f["acc"] for f in pf]),
            "profile_type_acc": mean([f["type_ok"] for f in pf]),
            "spurious_profiles": sum(r["spurious_profile"] for r in results),
            "spurious_after_session": sum(r["spurious_after_session"] for r in results)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "heldout", "heldout2", "all"])
    ap.add_argument("--confirm-heldout", action="store_true")
    ap.add_argument("--page")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--oracle", action="store_true",
                    help="score the annotation path (sites.json), not the heuristic converter")
    args = ap.parse_args()
    global ORACLE
    ORACLE = args.oracle
    gold = json.loads(GOLD.read_text(encoding="utf-8"))["pages"]
    dest = OUT / f"board_eval_{args.split}{'_oracle' if args.oracle else ''}.json"
    if args.split.startswith("heldout") and not args.page and (not args.confirm_heldout or dest.exists()):
        raise SystemExit("held-out pages are scored once: pass --confirm-heldout "
                         f"(refused if {dest.name} exists)")
    pages = {k: v for k, v in gold.items()
             if (args.page == k) or (not args.page and args.split in ("all", v["split"]))}
    if args.page and gold[args.page]["split"].startswith("heldout") and not args.confirm_heldout:
        raise SystemExit("held-out page: pass --confirm-heldout")
    results = []
    print(f"{'page':20s} {'list F1 (P/R) rank':28s} {'value':>6s} {'type':>5s}  weak fields")
    for pid, spec in pages.items():
        if not (WEB / spec["file"]).exists():
            print(f"{pid:20s} (page not saved)")
            continue
        r = eval_page(pid, spec, args.verbose)
        results.append(r)
        for li in r["lists"]:
            fs = li["fields"].values()
            va = sum(f["acc"] for f in fs) / max(1, len(fs))
            ta = sum(f["type_ok"] for f in fs) / max(1, len(fs))
            weak = [f"{n}({f['acc']:.0%}{'' if f['type_ok'] else ',type ' + str(f['col_type'])})"
                    for n, f in li["fields"].items() if f["acc"] < 0.9 or not f["type_ok"]]
            print(f"{pid if li['list'] == 0 else '':20s} "
                  f"{li['f1']:.2f} ({li['precision']:.2f}/{li['recall']:.2f}) r{li['rank']}"
                  f" {li['gold_items']}->{li.get('board_items', 0):<6} {va:6.0%} {ta:5.0%}  "
                  + " ".join(weak))
        if r["profile"]:
            p = r["profile"]
            fs = p["fields"].values()
            va = sum(f["acc"] for f in fs) / max(1, len(fs))
            ta = sum(f["type_ok"] for f in fs) / max(1, len(fs))
            weak = [f"{n}({'miss' if not f['acc'] else 'type ' + str(f['col_type'])})"
                    for n, f in p["fields"].items() if not f["acc"] or not f["type_ok"]]
            print(f"{pid if not r['lists'] else '':20s} {'profile' if p['found'] else 'NO PROFILE':28s}"
                  f" {va:6.0%} {ta:5.0%}  " + " ".join(weak))
        if r["spurious_profile"]:
            print(f"{'':20s} (a profile was extracted on a page without one; "
                  f"{'kept' if r['spurious_after_session'] else 'dropped'} by the session rule)")
    s = summarize(results)
    print("\nsummary:", json.dumps({k: round(v, 3) if isinstance(v, float) else v
                                    for k, v in s.items()}, ensure_ascii=False))
    if not args.page:
        OUT.mkdir(exist_ok=True)
        dest.write_text(json.dumps({"summary": s, "pages": results}, ensure_ascii=False,
                                   indent=1, default=str))
        print(f"wrote {dest}")


if __name__ == "__main__":
    main()
