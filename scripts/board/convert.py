"""Offline converter: saved web pages -> boards (parallel items x attribute columns).

    uv run python -I scripts/board/convert.py PAGE.html [PAGE.html ...] [--url URL] [--out DIR]
    uv run python -I scripts/board/convert.py --check     # saved cse.snu.ac.kr pages vs. hand counts

Each page is printed as a summary and written as JSON (outputs/boards/<name>.json by default).
`--url` is the page's address, used to resolve links into item keys. Without it, a file named
like `ko_people_faculty.html` is taken to be https://cse.snu.ac.kr/ko/people/faculty.
"""

import argparse
import json
from pathlib import Path

from mindreader.board.extract import extract

ROOT = Path(__file__).resolve().parents[2]

SNAP = ROOT / "data" / "raw" / "web" / "cse_snu"

# Expected boards of the saved pages: page -> (kind, items, column types).
# Item counts were checked against the raw HTML independently of the converter:
# faculty 48 <article> = 44 regular + 4 invited, 48 mailto links, 36 lab links (82% of 44);
# emeritus 25 articles with 13 e-mails (52%); staff 9 articles; labs 38 table rows. The staff
# duty field has no label on the page, so its type is plain "text". On the lab page the contact
# block precedes the four research-topic sections. The saved pages are not in the repository.
EXPECT = {
    "ko_people_faculty": [("list", 44, ["image", "name", "position", "lab", "phone", "email"]),
                          ("list", 4, ["image", "name", "position", "email"])],
    "en_people_faculty": [("list", 44, ["image", "name", "position", "lab", "phone", "email"]),
                          ("list", 4, ["image", "name", "position", "email"])],
    "ko_people_emeritus-faculty": [("list", 25, ["image", "name", "position", "email"])],
    "ko_people_staff": [("list", 9, ["image", "name", "text", "office", "phone", "email"])],
    "ko_research_labs": [("list", 38, ["name", "advisor", "office", "phone", "text"])],
    "ko_people_faculty_1": [("profile", 1, ["office", "phone", "email", "url", "education",
                                            "research", "career"])],
    "ko_research_labs_1": [("profile", 1, ["office", "phone", "text", "text", "text", "text"])],
}

# Other sites (generality): the best board only, as (items, column types). Counts checked in
# the raw HTML: 20 product_pod articles, 10 quotes, 51 rows in the first wikitable (50 +
# header), 50 distinct names in KAIST's first faculty list.
OTHER = ROOT / "data" / "raw" / "web" / "other"
EXPECT_OTHER = {
    "books": ("https://books.toscrape.com/", 20, ["image", "name", "price", "stock"]),
    "quotes": ("https://quotes.toscrape.com/", 10, ["text", "name", "text"]),  # tags: one field
    "wiki_companies": ("https://en.wikipedia.org/wiki/List_of_largest_companies_by_revenue", 50,
                       ["number", "name", "text", "number", "image", "number", "number", "text",
                        "image", "text", "text"]),
    "kaist_faculty": ("https://cs.kaist.ac.kr/people/faculty", 50,
                      ["name", "position", "office", "text"]),  # 교수연구실 = office
}
# Shopping pages as rendered in Chrome (the live pages change daily). Musinsa's ranking grid is
# drawn as rows of 6 and virtualised: 48 distinct product links in the saved DOM, all 48 in
# one board. The search grid has 61 product links; the board holds 60 (one card missed).
SHOP = ROOT / "data" / "raw" / "web" / "shop"
EXPECT_SHOP = {
    "musinsa": ("https://www.musinsa.com/main/musinsa/ranking?gf=A&storeCode=musinsa", 48,
                ["image", "number", "popularity", "text", "name", "percent", "price",
                 "popularity", "image", "shipping"]),
    # captured from the user's own Chrome (server --save-dom; Coupang blocks automated
    # browsers): 60 ProductUnit cards in the raw HTML (59 distinct ids; one product twice)
    "coupang_campaign": ("https://www.coupang.com/np/campaigns/82", 60,
                         ["image", "name", "percent", "price", "price", "price", "text",
                          "shipping", "text", "text", "reviews", "reviews", "image", "price"]),
    "musinsa_search": ("https://www.musinsa.com/search/goods?keyword=x", 60,
                       ["image", "text", "text", "name", "percent", "price", "text", "rating",
                        "reviews", "text", "text", "text"]),
}
# the product page's own attributes (its six <dt> labels in the raw HTML, plus price, reviews)
EXPECT_PROFILE = {
    "musinsa_product": ("https://www.musinsa.com/products/6908822",
                        ["품번", "성별", "시즌", "조회수", "누적판매", "시험성적서", "reviews",
                         "price"]),
}


def guess_url(path: Path) -> str | None:
    lang, _, rest = path.stem.partition("_")
    if lang not in ("ko", "en"):
        return None
    return f"https://cse.snu.ac.kr/{lang}/" + rest.replace("_", "/")


def check() -> int:
    bad = 0
    for stem, want in EXPECT.items():
        f = SNAP / f"{stem}.html"
        if not f.exists():
            print(f"  skip {stem}: not saved")
            continue
        got = [(b.kind, len(b.items), [c.type for c in b.columns])
               for b in extract(f.read_text(encoding="utf-8"), guess_url(f))]
        ok = got == want
        bad += not ok
        print(f"  {'ok ' if ok else 'BAD'} {stem}: {got if not ok else len(got)} boards")
        if not ok:
            print(f"      expected {want}")
    print(f"{len(EXPECT) - bad}/{len(EXPECT)} cse.snu.ac.kr pages match the hand counts")
    bad_o = 0
    for stem, (url, n, types) in (EXPECT_OTHER | EXPECT_SHOP).items():
        f = (OTHER if stem in EXPECT_OTHER else SHOP) / f"{stem}.html"
        if not f.exists():
            print(f"  skip {stem}: not saved")
            continue
        b = extract(f.read_text(encoding="utf-8"), url)[0]
        got = (len(b.items), [c.type for c in b.columns])
        ok = got == (n, types)
        bad_o += not ok
        print(f"  {'ok ' if ok else 'BAD'} {stem}: best board {got[0]} items x {len(got[1])}"
              + ("" if ok else f"; got {got}, expected {(n, types)}"))
    for stem, (url, names) in EXPECT_PROFILE.items():
        f = SHOP / f"{stem}.html"
        if not f.exists():
            continue
        prof = [b for b in extract(f.read_text(encoding="utf-8"), url) if b.kind == "profile"]
        got = [c.name for c in prof[0].columns] if prof else None
        ok = got == names
        bad_o += not ok
        print(f"  {'ok ' if ok else 'BAD'} {stem}: profile {got}")
    n_o = len(EXPECT_OTHER) + len(EXPECT_SHOP) + len(EXPECT_PROFILE)
    print(f"{n_o - bad_o}/{n_o} other and shopping pages match")
    return bad + bad_o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pages", nargs="*", type=Path)
    ap.add_argument("--url")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "boards")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        raise SystemExit(1 if check() else 0)
    args.out.mkdir(parents=True, exist_ok=True)
    for p in args.pages:
        url = args.url or guess_url(p)
        boards = extract(p.read_text(encoding="utf-8", errors="replace"), url)
        print(f"== {p.name} ({url or 'no url'}): {len(boards)} boards")
        for b in boards:
            print(b.summary())
        dest = args.out / f"{p.stem}.json"
        dest.write_text(json.dumps({"url": url, "boards": [b.to_json() for b in boards]},
                                   ensure_ascii=False, indent=1))
        print(f"   wrote {dest}")


if __name__ == "__main__":
    main()
