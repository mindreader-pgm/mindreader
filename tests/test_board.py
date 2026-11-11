"""Web page -> board converter and live session (synthetic pages; no network)."""

import numpy as np
from server import create_app

from mindreader.board.extract import ID_ATTR, extract
from mindreader.board.kinds import value_kind
from mindreader.board.session import Session
from mindreader.infosearch.models import ModeModel

NAV = """<nav><ul><li><a href="/a">A</a></li><li><a href="/b">B</a></li>
<li><a href="/c">C</a></li><li><a href="/d">D</a></li></ul></nav>"""


def card(i, lab=True, phone=True):
    return f"""<article class="card"><a href="/people/{i}"><span class="nm">Prof {i}</span>
    <p><span>Professor</span></p></a><div class="info">
    {f'<a href="/labs/{i}"><p>Lab {i} 연구실</p></a>' if lab else ''}
    {f'<p>(02) 880-{1000 + i}</p>' if phone else ''}
    <a href="mailto:p{i}@snu.ac.kr"><p>p{i}@snu.ac.kr</p></a></div></article>"""


def page(body):
    return f"<html><head><title>t</title><script>var x=1;</script></head><body>{body}</body></html>"


def test_value_kinds():
    assert value_kind("prof@snu.ac.kr") == "email"
    assert value_kind("(02) 880-7254") == "phone"
    assert value_kind("301동 502호") == "office"
    assert value_kind("http://lab.snu.ac.kr/~prof") == "url"
    assert value_kind("딥러닝, 기계 학습") == "text"
    assert value_kind("x", href="mailto:a@b.c") == "email"


def test_cards_with_missing_fields_stay_aligned():
    html = page(NAV + "<main><div class='grid'>" + card(1) + card(2, lab=False)
                + card(3, phone=False) + card(4) + "</div></main>")
    boards = extract(html, "https://x.edu/people")
    lists = [b for b in boards if b.kind == "list"]
    assert len(lists) == 1  # the nav menu is page chrome, not a board
    b = lists[0]
    types = [c.type for c in b.columns]
    assert types == ["name", "position", "lab", "phone", "email"]
    cov = {c.type: c.coverage for c in b.columns}
    assert cov["email"] == 1.0 and cov["lab"] == 0.75 and cov["phone"] == 0.75
    email = types.index("email")
    assert [it.cells[email].text for it in b.items] == [f"p{i}@snu.ac.kr" for i in (1, 2, 3, 4)]
    assert [it.key for it in b.items] == [f"/people/{i}" for i in (1, 2, 3, 4)]
    assert types.index("lab") not in b.items[1].cells


def test_table_headers_label_columns():
    rows = "".join(f"<tr><td><a href='/labs/{i}'>Lab {i}</a></td><td>Kim {i}</td>"
                   f"<td>301동 {500 + i}호</td></tr>" for i in range(4))
    html = page(f"<table><tr><th>Name</th><th>Advisor</th><th>Room</th></tr>{rows}</table>")
    b = extract(html)[0]
    assert [c.name for c in b.columns] == ["Name", "Advisor", "Room"]
    assert [c.type for c in b.columns] == ["name", "advisor", "office"]
    assert len(b.items) == 4


def test_inline_label_and_enumerated_list():
    recs = "".join(f"""<li class="row"><span class="t"><a href="/l/{i}">Lab {i}</a></span>
        <span class="a"><span class="sm:hidden">지도교수: </span><a href="/p/{i}">Kim {i}</a></span>
        <ul class="kw"><li>graph</li><li>tensor {i}</li></ul></li>""" for i in range(3))
    b = extract(page(f"<ul class='labs'>{recs}</ul>"))[0]
    assert len(b.items) == 3
    adv = next(c for c in b.columns if c.type == "advisor")
    assert adv.label == "지도교수"
    kw = [c for c in b.columns if c.type == "text"]
    assert len(kw) == 1  # the two keywords are one multi-valued cell, not two columns
    j = b.columns.index(kw[0])
    assert b.items[0].cells[j].text == "graph / tensor 0"


def test_profile_sections_are_not_items():
    sec = "".join(f"<article><h3>{h}</h3><ul><li><p>{h} a</p></li><li><p>{h} b</p></li></ul>"
                  "</article>" for h in ("학력", "연구 분야", "경력"))
    html = page(f"""<main><h2>강유</h2><div><p>301동 502호</p><p>(02) 880-7254</p>
        <a href="mailto:prof@snu.ac.kr">prof@snu.ac.kr</a></div>{sec}</main>""")
    boards = extract(html, "https://x.edu/people/1/")
    assert [b.kind for b in boards] == ["profile"]
    b = boards[0]
    assert [c.type for c in b.columns] == ["office", "phone", "email", "education", "research",
                                          "career"]
    it = b.items[0]
    assert it.key == "/people/1" and it.title == "강유"
    assert it.cells[4].text == "연구 분야 a / 연구 분야 b"


def test_ids_from_the_page_are_kept():
    html = page("<div class='grid'>" + card(1) + card(2) + card(3) + "</div>")
    html = html.replace("<article", f"<article {ID_ATTR}='x'", 1)
    b = extract(html)[0]
    assert b.items[0].eid == "x"


def test_session_merges_pages_and_predicts():
    lst = extract(page("<div class='grid'>" + card(1) + card(2) + card(3) + "</div>"),
                  "https://x.edu/people")
    prof = extract(page("""<main><h2>Prof 1</h2><a href="mailto:p1@snu.ac.kr">p1@snu.ac.kr</a>
        <article><h3>연구 분야</h3><ul><li>graphs</li><li>tensors</li></ul></article></main>"""),
                   "https://x.edu/people/1")
    s = Session(ModeModel())  # untrained: uniform over the attributes seen so far
    names = s.add_boards(lst)
    assert names[0] == [None, "position", "lab", "phone", "email"]
    s.add_boards(prof)
    assert s.attrs == ["position", "lab", "phone", "email", "research"]
    assert len(s.items) == 3  # the profile is the first list item, not a new one
    assert s.observe("/people/1", "email") and not s.observe("/people/1", "email", "hover")
    assert not s.observe("/people/2", None, "click")  # title click: logged, not an acquisition
    assert s.observe("/people/2", "email")
    pred = s.predict()
    assert len(pred) == 5 and np.isclose(sum(p for _, p in pred), 1.0)
    assert np.allclose([p for _, p in pred], 0.2)
    tr = s.trial(extra_step=False)
    assert tr.clicks.tolist() == [[0, 3], [1, 3]] and tr.n_alts == 3


def test_server_extract_observe_roundtrip():
    client = create_app(ModeModel(), log_dir=None).test_client()
    html = page("<div class='grid'>" + card(1) + card(2) + card(3) + "</div>")
    r = client.post("/extract", json={"session": "t", "url": "https://x.edu/people", "html": html})
    body = r.get_json()
    assert r.status_code == 200 and body["attrs"][0] == [None, "position", "lab", "phone", "email"]
    assert body["state"]["n_acquisitions"] == 0
    r = client.post("/observe", json={"session": "t", "item": "/people/2", "attr": "email",
                                      "event": "hover"}).get_json()
    assert r["added"] and r["state"]["n_acquisitions"] == 1
    assert r["state"]["recent"][-1]["title"] == "Prof 2"
    other = client.post("/state", json={"session": "u"}).get_json()["state"]
    assert other["n_acquisitions"] == 0 and other["attrs"] == []  # sessions are separate
    assert client.get("/health").get_json()["ok"]


def product(i, opts=0):
    options = "".join(f"<li><span class='sz'>{s}</span><span class='p'>{100 + j}원</span></li>"
                      for j, s in enumerate(["S", "M", "L"][:opts]))
    return f"""<div class="item"><a href="/products/{i}?src=rank&utm_source=x"><img alt="p{i}"></a>
      <a class="brand" href="/brands/b{i % 2}">Brand {i % 2}</a>
      <a class="nm" href="/products/{i}?src=rank"><p>Product {i}</p></a>
      <span class="dc">{10 + i}%</span><span class="pr">{1000 * i:,}원</span>
      <span class="rv">후기 {i * 3}개</span>{f'<ul class="opt">{options}</ul>' if opts else ''}</div>"""


def test_grid_rows_merge_into_one_list():
    rows = "".join("<div class='row'>" + "".join(product(4 * r + c) for c in range(1, 5))
                   + "</div>" for r in range(3))
    boards = [b for b in extract(page(f"<main><div class='grid'>{rows}</div></main>"),
                                 "https://shop.test/ranking") if b.kind == "list"]
    assert len(boards) == 1 and len(boards[0].items) == 12
    b = boards[0]
    assert [c.type for c in b.columns] == ["image", "text", "name", "percent", "price", "reviews"]
    assert b.items[0].title == "Product 1" and b.items[0].key == "/products/1"  # not the brand


def test_items_with_their_own_small_lists_stay_items():
    html = page("<div class='list'>" + "".join(product(i, opts=3) for i in range(1, 6)) + "</div>")
    boards = [b for b in extract(html, "https://shop.test/search?q=x") if b.kind == "list"]
    assert len(boards) == 1 and len(boards[0].items) == 5  # products, not their size options
    texts = [c.text for c in boards[0].items[0].cells.values()]
    assert "S 100원 / M 101원 / L 102원" in texts  # the options are one multi-valued field


def test_constant_text_next_to_a_field_is_its_label():
    cards = "".join(f"""<div class="rv"><span class="u">user{i}</span>
        <div class="kv"><span>구매옵션</span><span>{'SML'[i % 3]}</span></div>
        <div class="kv2"><span>체형</span><span>{160 + i}cm</span></div>
        <p class="body">review text {i}</p><button>댓글</button></div>""" for i in range(4))
    b = extract(page(f"<section>{cards}</section>"))[0]
    names = [c.name for c in b.columns]
    assert "구매옵션" in names and "체형" in names
    assert all("댓글" not in c.text for it in b.items for c in it.cells.values())


def test_spec_table_is_a_profile_not_a_list():
    spec = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in
                   [("소재", "면 100%"), ("제조국", "한국"), ("세탁", "손세탁"), ("품번", "AB-1")])
    html = page(f"""<main><h1>Product 7</h1><span class="pr">39,000원</span><span>후기 12개</span>
        <table class="spec">{spec}</table></main>""")
    boards = extract(html, "https://shop.test/products/7?utm_campaign=z")
    assert [b.kind for b in boards] == ["profile"]
    prof = boards[0]
    assert prof.items[0].key == "/products/7" and prof.items[0].title == "Product 7"
    assert [c.name for c in prof.columns] == ["price", "reviews", "소재", "제조국", "세탁", "품번"]


def test_url_keys_drop_tracking_parameters():
    from mindreader.board.extract import _url_key, is_detail_url

    assert _url_key("https://a.test/products/123?utm_source=x&src=rank") == "/products/123"
    assert _url_key("https://a.test/info/?pcode=55&keyword=laptop&cate=1") == "/info?pcode=55"
    assert _url_key("/people/faculty/1/") == "/people/faculty/1"
    assert is_detail_url("https://a.test/vp/products/987?itemId=1")
    assert not is_detail_url("https://a.test/main/ranking?gf=A&storeCode=musinsa")


def test_server_saves_dom_when_asked(tmp_path):
    client = create_app(ModeModel(), log_dir=None, save_dom=tmp_path).test_client()
    client.post("/extract", json={"session": "t", "url": "https://shop.test/products/1?a=b",
                                  "html": page("<p>x</p>")})
    files = list(tmp_path.glob("*.html"))
    assert len(files) == 1 and files[0].name.endswith("_shop.test_products_1.html")
    assert files[0].read_text().startswith("<!-- https://shop.test/products/1?a=b -->")


def test_session_keeps_a_profile_only_for_known_items_on_list_pages():
    grid = "<ul class='g'>" + "".join(f"<li class='u'>{product(i)}</li>" for i in range(1, 10)) + "</ul>"
    side = """<aside class="x"></aside><div class="f"><dl><dt>카테고리</dt><dd>식품 / 뷰티</dd>
        <dt>브랜드</dt><dd>A / B</dd></dl></div>"""
    html = page(f"<main>{side}{grid}</main>")
    boards = extract(html, "https://shop.test/np/campaigns/82")  # an id-like path
    assert [b.kind for b in boards] == ["list", "profile"]  # the converter alone is fooled
    s = Session(ModeModel())
    assert [b.kind for b in s.keep_boards(boards)] == ["list"]  # nobody linked to this page
    s.add_boards(extract(page("<div class='l'>" + "".join(
        f"<div class='c'><a href='/np/campaigns/{i}'>Campaign {i}</a><p>{i}0% off</p>"
        f"<p>ends {i}일</p></div>" for i in (81, 82, 83)) + "</div>"), "https://shop.test/"))
    assert [b.kind for b in s.keep_boards(boards)] == ["list", "profile"]  # now it is an item


def test_whole_card_links_are_not_menus_and_dates_are_not_phones():
    cards = "".join(f"""<li class="unit"><a href="/vp/products/{i}?itemId=9"><img alt="p{i}">
        <div class="nm">Item {i}</div><div class="pr">{1000 + i:,}원</div>
        <div class="dt">2026.11.{10 + i}</div><div class="rv">({i * 7})</div></a></li>"""
                    for i in range(1, 6))
    b = extract(page(f"<ul class='list'>{cards}</ul>"), "https://shop.test/np/search?q=x")[0]
    assert len(b.items) == 5 and b.items[0].key == "/vp/products/1"
    assert [c.type for c in b.columns] == ["image", "name", "price", "date", "reviews"]


def test_microdata_items_are_read_as_a_board():
    cards = "".join(f"""<div itemscope itemtype="https://schema.org/Product">
        <a href="/p/{i}"><span itemprop="name">Item {i}</span></a>
        <div itemprop="offers" itemscope itemtype="https://schema.org/Offer">
          <span itemprop="price">{1000 * i}</span></div>
        <span itemprop="reviewCount">{i * 3}</span></div>""" for i in range(1, 4))
    boards = extract(page(f"<main><div class='grid'>{cards}</div></main>"), "https://s.test/x")
    assert [b.kind for b in boards] == ["list"]
    b = boards[0]
    assert [(c.name, c.type) for c in b.columns] == [("name", "name"), ("price", "price"),
                                                      ("reviewCount", "reviews")]
    assert [it.key for it in b.items] == ["/p/1", "/p/2", "/p/3"]
    assert b.items[1].cells[1].text == "2000"


def test_data_mr_markup_and_site_rules():
    from mindreader.board.annotate import apply_site_rules, extract_annotated
    from mindreader.board.extract import parse

    html = page("<div class='grid'>" + card(1) + card(2, lab=False) + card(3) + "</div>")
    rule = [{"name": "demo", "url": r"^https://x\.edu/people$", "lists": [{
        "name": "faculty", "items": "//article",
        "fields": {"name": {"type": "name", "xpath": ".//span[@class='nm']"},
                   "lab": {"type": "lab", "xpath": ".//a[contains(@href,'/labs/')]"},
                   "email": {"type": "email", "xpath": ".//a[starts-with(@href,'mailto:')]"}}}]}]
    root = parse(html)
    assert apply_site_rules(root, "https://x.edu/other", rule) is None
    assert apply_site_rules(root, "https://x.edu/people", rule) == "demo"
    b = extract_annotated(root, "https://x.edu/people")[0]
    assert [(c.name, c.type) for c in b.columns] == [("name", "name"), ("lab", "lab"),
                                                      ("email", "email")]
    assert [it.key for it in b.items] == ["/people/1", "/people/2", "/people/3"]
    assert 1 not in b.items[1].cells  # no lab: an empty cell, not a shifted one
    assert b.items[1].cells[2].text == "p2@snu.ac.kr"
    s = Session(ModeModel())
    assert s.add_boards([b])[0] == [None, "lab", "email"]


def test_annotations_can_be_switched_off():
    cards = "".join(f'<div itemscope><span itemprop="name">A{i}</span>'
                    f'<span itemprop="price">{i}원</span></div>' for i in range(3))
    html = page(f"<div>{cards}</div>")
    assert extract(html)[0].columns[0].key == "mr:name"
    assert not extract(html, annotations=False) or \
        extract(html, annotations=False)[0].columns[0].key != "mr:name"


def test_cells_carry_absolute_links_per_value():
    html = page("""<main><h2>Prof 1</h2><a href="mailto:p1@x.edu">p1@x.edu</a>
        <a href="http://lab.x.edu/~p1">http://lab.x.edu/~p1</a>
        <article><h3>연구 분야</h3><ul><li><a href="/areas/ml">ML</a></li><li>Graphs</li></ul></article>
        </main>""")
    prof = next(b for b in extract(html, "https://x.edu/people/1") if b.kind == "profile")
    by = {c.name: prof.items[0].cells[j] for j, c in enumerate(prof.columns)}
    assert by["email"].links == ["mailto:p1@x.edu"]
    assert by["url"].links == ["http://lab.x.edu/~p1"]
    assert by["연구 분야"].parts == ["ML", "Graphs"]
    assert by["연구 분야"].links == ["https://x.edu/areas/ml", None]
