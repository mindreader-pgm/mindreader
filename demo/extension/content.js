// MindReader content script.
//
// 1. Stamps every element with data-mr-id and sends the DOM to the local server, which turns
//    the page into boards: parallel items x attribute columns.
// 2. Maps the user's looks at cells (a click, a copy, or the pointer resting on a cell for
//    DWELL_MS) to (item, attribute) acquisitions and sends them to the server's need model.
// 3. Promotes the predicted attribute in the page itself:
//    - already on the cards (e-mail on a faculty card): the cell is tinted in every card and
//      the card's other fields are dimmed;
//    - only on the items' own pages (research areas): a line is inserted under each card's
//      name, with values from the fetched detail pages.
//    A compact panel shows what is promoted; expanded, it shows the model's predictive.
(() => {
  if (window.__mindreaderLoaded) return;
  window.__mindreaderLoaded = true;

  const ID = "data-mr-id";
  const DWELL_MS = 1000; // the pointer must rest on one cell this long to count as a look
  const STILL_PX = 12; // ... moving less than this; passing over cells on the way does not count
  const TOP = 2;
  const MIN_P = 0.25; // promote an attribute only when the model gives it at least this much
  const MAX_PREFETCH = 60;
  const AUTO_FETCH = true; // false: wait for the "불러오기" button instead
  const LABELS = {
    email: "이메일", phone: "전화", office: "사무실·연구실 위치", lab: "연구실", position: "직위",
    research: "연구 분야", education: "학력", career: "경력", url: "홈페이지", advisor: "지도교수",
    duty: "담당 업무", awards: "수상", date: "날짜", price: "가격", rating: "평점",
    percent: "할인율·비율", reviews: "후기 수", shipping: "배송", popularity: "인기(조회·판매)",
    stock: "재고", number: "숫자", brand: "브랜드", author: "저자", discount: "할인율",
    tags: "태그", quote: "인용문", industry: "업종", revenue: "매출", profit: "이익",
  };
  // unnamed columns ("text 2", "number") are shown with an example value from the page
  function label(a) {
    if (LABELS[a] && !/^number$/.test(a)) return LABELS[a];
    if (!/^(text|number)( \d+)?$/.test(a)) return a;
    for (let bi = 0; bi < boards.length; bi++) {
      const j = (attrNames[bi] || []).indexOf(a);
      if (j < 0) continue;
      const it = boards[bi].items.find((x) => x.cells[j]);
      if (it) return `정보 "${it.cells[j].text.slice(0, 14)}${it.cells[j].text.length > 14 ? "…" : ""}"`;
    }
    return a;
  }

  let nextId = 0;
  let boards = [];
  let attrNames = [];
  let cellOf = new Map(); // element id -> {bi, item, title, attr, col}
  let state = null;
  let enabled = true;
  let collapsed = true; // the page itself carries the promotion; the panel is a summary
  let dimmed = [];
  const UI = "data-mr-ui"; // nodes this script inserts into the page
  let scanning = false;
  let lastUrl = location.href;
  let scannedUrl = null;
  let lastCount = 0;
  let hoverTimer = null;
  let hoverCell = null;
  let highlighted = [];
  let lastBoardKeys = null; // column keys of the list the user last looked at
  let status = "연결 중…";
  // item key -> {attr: [values]}, kept for the tab (sessionStorage) so pages are fetched once
  // values are [{t: text, h: link or null}]; older entries were plain strings
  const STORE = "mindreader-profiles-v3";
  const valText = (x) => (x && typeof x === "object" ? x.t : x);
  const asText = (v) => (Array.isArray(v) ? v.map(valText).join(" / ") : v);
  // only web and mail links are shown as links (never javascript: or data:)
  const safeLink = (h) => (typeof h === "string" && /^(https?:|mailto:)/i.test(h) ? h : null);
  const profiles = new Map((() => {
    try { return JSON.parse(sessionStorage.getItem(STORE) || "[]"); } catch (e) { return []; }
  })());
  function saveProfiles() {
    try { sessionStorage.setItem(STORE, JSON.stringify([...profiles])); } catch (e) { /* full or blocked */ }
  }
  let fetching = false;
  const tried = new Set(); // detail pages already fetched (or failed)

  // Server calls
  function api(path, body) {
    if (typeof window.__mindreaderApi === "function") return window.__mindreaderApi(path, body);
    return new Promise((resolve) => {
      try {
        chrome.runtime.sendMessage({ type: "api", path, body }, (r) => {
          const err = chrome.runtime.lastError;
          resolve(r || { error: err ? err.message : "no response" });
        });
      } catch (e) {
        resolve({ error: String(e) });
      }
    });
  }

  // Panel (shadow DOM)
  const host = document.createElement("div");
  host.id = "mindreader-host";
  host.style.cssText = "all: initial; position: fixed; z-index: 2147483647; right: 16px; bottom: 16px;";
  const shadow = host.attachShadow({ mode: "open" });
  shadow.innerHTML = `<style>
    .panel { font: 13px/1.45 -apple-system, "Apple SD Gothic Neo", "Noto Sans KR", sans-serif;
      width: 340px; max-height: 70vh; overflow: auto; background: #fff; color: #1f2328;
      border: 1px solid #d0d7de; border-radius: 10px; box-shadow: 0 6px 24px rgba(0,0,0,.18); }
    .hd { display: flex; align-items: center; gap: 8px; padding: 8px 10px; border-bottom: 1px solid #eaeef2;
      position: sticky; top: 0; background: #fff; }
    .hd b { flex: 1; } .hd button { border: 1px solid #d0d7de; background: #f6f8fa; border-radius: 6px;
      font-size: 12px; padding: 2px 8px; cursor: pointer; }
    .st { color: #656d76; font-size: 11px; padding: 4px 10px; }
    .sec { padding: 6px 10px 8px; border-top: 1px solid #eaeef2; }
    .sec h4 { margin: 0 0 4px; font-size: 12px; color: #656d76; font-weight: 600; }
    .pr { display: grid; grid-template-columns: 110px 1fr 40px; gap: 6px; align-items: center; margin: 2px 0; }
    .bar { height: 8px; background: #eaeef2; border-radius: 4px; overflow: hidden; }
    .bar i { display: block; height: 100%; background: #f97316; }
    .pr.top span:first-child { font-weight: 700; }
    .pct { text-align: right; color: #656d76; font-variant-numeric: tabular-nums; }
    .rows { max-height: 220px; overflow: auto; }
    .row { display: grid; grid-template-columns: 90px 1fr; gap: 6px; padding: 2px 4px; border-radius: 4px; cursor: pointer; }
    .row:hover { background: #fff4ec; } .row .t { color: #656d76; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .row .v { word-break: break-all; }
    .muted { color: #8c959f; } .ev { color: #656d76; font-size: 12px; }
    .fetch { margin-top: 4px; border: 1px solid #f97316; color: #c2410c; background: #fff7ed; border-radius: 6px;
      font-size: 12px; padding: 2px 8px; cursor: pointer; }
    .min .body { display: none; } .min.panel { width: auto; max-width: 340px; }
    .sum { font-size: 12px; color: #c2410c; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .hd .fetch { white-space: nowrap; margin-top: 0; }
  </style>
  <div class="panel"><div class="hd"><b>MindReader</b><span class="sum"></span>
    <button class="fetch" data-act="hfetch" style="display:none">불러오기</button>
    <button data-act="min">+</button></div>
    <div class="body"><div class="st"></div><div class="content"></div></div></div>`;
  const $panel = shadow.querySelector(".panel");
  const $status = shadow.querySelector(".st");
  const $content = shadow.querySelector(".content");
  const $sum = shadow.querySelector(".sum");
  const $hfetch = shadow.querySelector('[data-act="hfetch"]');
  $hfetch.addEventListener("click", () => { $hfetch.disabled = true; prefetch(); });
  shadow.querySelector('[data-act="min"]').addEventListener("click", () => {
    collapsed = !collapsed;
    render();
  });
  document.documentElement.appendChild(host);

  function esc(s) {
    return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  }

  // Page -> boards
  function stamp() {
    for (const el of document.getElementsByTagName("*")) {
      if (el === host || el.hasAttribute(UI)) continue;
      if (!el.hasAttribute(ID)) el.setAttribute(ID, "m" + nextId++);
    }
  }

  function remember(board, bi, names) {
    const it = board.items[0];
    const vals = profiles.get(it.key) || {};
    for (const [j, cell] of Object.entries(it.cells)) {
      const a = names[bi][+j];
      if (!a) continue;
      const parts = cell.parts && cell.parts.length ? cell.parts : [cell.text];
      vals[a] = parts.map((t, i) => ({ t, h: safeLink(cell.links ? cell.links[i] : cell.href) }));
    }
    profiles.set(it.key, vals);
    saveProfiles();
  }

  // Virtualised grids (e.g. Musinsa) drop rows that scrolled out of view. Keep the items an
  // earlier scan of the same page saw, so promotion still covers every product seen so far.
  function carryOver(prevBoards, prevAttrs) {
    // match each earlier list to the current list with the same card layout (column keys);
    // each earlier list feeds at most one current list
    const used = new Set();
    boards.forEach((b, bi) => {
      if (b.kind !== "list") return;
      const keys = new Set(b.columns.map((c) => c.key));
      let best = -1;
      let bestScore = 0;
      prevBoards.forEach((o, oi) => {
        if (o.kind !== "list" || used.has(oi)) return;
        const ok = o.columns.map((c) => c.key);
        const inter = ok.filter((k) => keys.has(k)).length;
        const sc = inter / Math.max(1, Math.min(ok.length, keys.size));
        if (sc > bestScore) { bestScore = sc; best = oi; }
      });
      if (best < 0 || bestScore < 0.6) return;
      used.add(best);
      const names = attrNames[bi];
      const have = new Set(b.items.map((it) => it.key));
      for (const it of prevBoards[best].items) {
        if (have.has(it.key) || it.key.startsWith("#")) continue; // "#<id>" keys need the element
        const cells = {};
        for (const [j, cell] of Object.entries(it.cells)) {
          const a = prevAttrs[best][+j];
          const nj = a ? names.indexOf(a) : -1;
          if (nj >= 0) cells[nj] = cell;
        }
        b.items.push({ ...it, cells, gone: true });
        have.add(it.key);
      }
    });
  }

  async function scan() {
    if (scanning || !enabled) return;
    scanning = true;
    try {
      stamp();
      lastCount = document.getElementsByTagName("*").length;
      const page = document.documentElement.cloneNode(true); // without what this script added
      page.querySelectorAll(`[${UI}], #mindreader-host`).forEach((n) => n.remove());
      const r = await api("/extract", { url: location.href, html: page.outerHTML });
      if (!r || r.error) {
        status = "서버에 연결되지 않음 (demo/server.py 실행 필요)";
        render();
        return;
      }
      const prevBoards = scannedUrl === location.href ? boards : [];
      const prevAttrs = scannedUrl === location.href ? attrNames : [];
      scannedUrl = location.href;
      boards = r.boards;
      attrNames = r.attrs;
      carryOver(prevBoards, prevAttrs);
      cellOf = new Map();
      boards.forEach((b, bi) => {
        if (b.kind === "profile") remember(b, bi, attrNames);
        for (const it of b.items) {
          for (const [j, cell] of Object.entries(it.cells)) {
            const info = { bi, item: it.key, title: it.title, attr: attrNames[bi][+j], col: +j };
            for (const eid of cell.eids) cellOf.set(eid, info);
          }
        }
      });
      state = r.state;
      status = boards.length
        ? "보드: " + boards.map((b) => `${b.kind === "list" ? "목록" : "상세"} ${b.items.length}×${b.columns.length}`).join(", ")
        : "이 페이지에서 병렬 항목을 찾지 못함";
      render();
    } finally {
      scanning = false;
    }
  }

  // Events -> acquisitions
  function cellFrom(node) {
    let el = node && node.nodeType === 1 ? node : node && node.parentElement;
    for (; el; el = el.parentElement) {
      if (el === host) return null;
      // a promoted line this script inserted: looking at it is looking at that cell
      if (el.hasAttribute && el.hasAttribute(UI) && el.dataset.mrAttr) {
        return { item: el.dataset.mrItem, attr: el.dataset.mrAttr, title: el.dataset.mrTitle || "" };
      }
      const id = el.getAttribute && el.getAttribute(ID);
      if (id && cellOf.has(id)) return cellOf.get(id);
    }
    return null;
  }

  async function observe(info, event) {
    if (!enabled) return;
    if (info.bi !== undefined && boards[info.bi] && boards[info.bi].kind === "list") {
      lastBoardKeys = boards[info.bi].columns.map((c) => c.key).join("|");
    }
    const r = await api("/observe", { item: info.item, attr: info.attr, event, url: location.href });
    if (r && r.state) {
      state = r.state;
      render();
    }
  }

  document.addEventListener("click", (e) => {
    const c = cellFrom(e.target);
    if (c) observe(c, "click");
  }, true);
  document.addEventListener("copy", () => {
    const sel = document.getSelection();
    const c = sel && cellFrom(sel.anchorNode);
    if (c) observe(c, "copy");
  }, true);
  let restX = 0;
  let restY = 0;
  function armHover(c, x, y) {
    clearTimeout(hoverTimer);
    hoverCell = c;
    restX = x;
    restY = y;
    if (c && c.attr) hoverTimer = setTimeout(() => observe(c, "hover"), DWELL_MS);
  }
  document.addEventListener("mouseover", (e) => {
    const c = cellFrom(e.target);
    if (c !== hoverCell) armHover(c, e.clientX, e.clientY);
  }, true);
  document.addEventListener("mousemove", (e) => {
    // restart the clock whenever the pointer moves on, even inside the same cell
    if (hoverCell && Math.hypot(e.clientX - restX, e.clientY - restY) > STILL_PX) {
      armHover(hoverCell, e.clientX, e.clientY);
    }
  }, { capture: true, passive: true });

  // Promotion
  function valuesOnPage(attr) {
    // the attribute's value for every item of a list that has it: the list the user last looked
    // at first (a page can hold several carousels), else the page's largest such list
    const order = boards.map((_, bi) => bi);
    const last = order.find((bi) => boards[bi].columns.map((c) => c.key).join("|") === lastBoardKeys);
    if (last !== undefined) order.unshift(order.splice(order.indexOf(last), 1)[0]);
    for (const bi of order) {
      const b = boards[bi];
      if (b.kind !== "list") continue;
      const j = attrNames[bi].indexOf(attr);
      if (j < 0) continue;
      return b.items.map((it) => ({ it, cell: it.cells[j], text: it.cells[j] ? it.cells[j].text : null }));
    }
    return null;
  }

  function fromProfiles(attr) {
    const t = listForPromotion();
    if (!t) return null;
    const b = t.b;
    const rows = b.items.map((it) => ({ it, cell: null, text: asText((profiles.get(it.key) || {})[attr]) ?? null }));
    return rows.some((r) => r.text !== null) || rows.some((r) => r.it.key.startsWith("/")) ? rows : null;
  }

  async function prefetch() {
    const t = listForPromotion();
    if (!t || fetching) return;
    const b = t.b;
    fetching = true;
    const keys = b.items.map((it) => it.key).filter((k) => k.startsWith("/") && !profiles.has(k) && !tried.has(k)).slice(0, MAX_PREFETCH);
    keys.forEach((k) => tried.add(k));
    let done = 0;
    const work = keys.slice();
    async function worker() {
      while (work.length) {
        const key = work.shift();
        try {
          const url = new URL(key, location.origin).href;
          const html = await (await fetch(url, { credentials: "same-origin" })).text();
          const r = await api("/extract", { url, html, prefetch: true });
          if (r && r.boards) r.boards.forEach((pb, bi) => pb.kind === "profile" && remember(pb, bi, r.attrs));
        } catch (e) { /* skip this page */ }
        done += 1;
        status = `상세 페이지 ${done}/${keys.length} 불러옴`;
        render();
      }
    }
    await Promise.all([worker(), worker(), worker()]);
    fetching = false;
    const r = await api("/state", {});
    if (r && r.state) state = r.state;
    render();
  }

  function highlight(attr) {
    for (const el of highlighted) {
      el.style.outline = el.dataset.mrOutline || "";
      el.style.outlineOffset = "";
      el.style.backgroundColor = el.dataset.mrBg || "";
    }
    highlighted = [];
    const rows = attr && valuesOnPage(attr);
    if (!rows) return;
    for (const { cell } of rows) {
      if (!cell) continue;
      for (const eid of cell.eids) {
        let el = document.querySelector(`[${ID}="${eid}"]`);
        if (!el) continue;
        // an inline wrapper around a block (<a><p>..</p></a>) draws no outline: use the block
        while (el.children.length === 1 && getComputedStyle(el).display === "inline") el = el.children[0];
        el.dataset.mrOutline = el.style.outline;
        el.dataset.mrBg = el.style.backgroundColor;
        el.style.outline = "2px solid #f97316";
        el.style.outlineOffset = "1px";
        // cards often clip overflow, which hides most of an outline: tint the cell as well
        el.style.backgroundColor = "rgba(249, 115, 22, 0.16)";
        highlighted.push(el);
      }
    }
  }

  const byId = (eid) => document.querySelector(`[${ID}="${eid}"]`);

  function listForPromotion() {
    // the list the user last looked at, else the page's first list
    let bi = boards.findIndex((b) => b.kind === "list"
      && b.columns.map((c) => c.key).join("|") === lastBoardKeys);
    if (bi < 0) bi = boards.findIndex((b) => b.kind === "list");
    return bi < 0 ? null : { b: boards[bi], bi };
  }

  function clearInline() {
    document.querySelectorAll(`[${UI}]`).forEach((n) => n.remove());
    for (const el of dimmed) el.style.opacity = el.dataset.mrOpacity || "";
    dimmed = [];
  }

  function inlineAnchor(rec, titleEl) {
    // below the item's name: climb out of links and inline wrappers, stay inside the card
    let a = titleEl;
    if (!a || !rec.contains(a)) return null;
    while (a.parentElement && a.parentElement !== rec
           && (a.parentElement.tagName === "A"
               || getComputedStyle(a.parentElement).display.startsWith("inline"))) {
      a = a.parentElement;
    }
    return a;
  }

  function inlineRender(promote) {
    clearInline();
    const target = listForPromotion();
    if (!enabled || !promote.length || !target) return 0;
    const attr = promote[0];
    const { b, bi } = target;
    const names = attrNames[bi];
    const j = names.indexOf(attr);
    const titleJ = b.columns.findIndex((c) => c.type === "name");
    let n = 0;
    for (const it of b.items) {
      if (it.gone) continue;
      const rec = byId(it.eid);
      if (!rec) continue;
      if (j >= 0) {
        // the attribute is on the card: keep it (tinted by highlight) and dim the other fields
        for (const [k, cell] of Object.entries(it.cells)) {
          if (+k === j || +k === titleJ || !names[+k]) continue;
          for (const eid of cell.eids) {
            const el = byId(eid);
            if (!el) continue;
            el.dataset.mrOpacity = el.style.opacity;
            el.style.opacity = "0.4";
            dimmed.push(el);
          }
        }
        n += 1;
        continue;
      }
      const v = (profiles.get(it.key) || {})[attr];
      if (!v) continue;
      const titleEl = titleJ >= 0 && it.cells[titleJ] ? byId(it.cells[titleJ].eids[0]) : null;
      const line = document.createElement("div");
      line.setAttribute(UI, "");
      line.dataset.mrItem = it.key;
      line.dataset.mrAttr = attr;
      line.dataset.mrTitle = it.title;
      // label, then every value on its own bulleted line, as on the item's own page; nothing
      // is cut off
      const values = Array.isArray(v) ? v : [v];
      line.style.cssText = "all: initial; display: block; box-sizing: border-box; margin: 6px 0;"
        + " padding: 5px 8px 6px; border-left: 3px solid #f97316; background: #fff7ed;"
        + " border-radius: 3px; width: 100%; max-width: 100%; align-self: stretch; color: #7c2d12;"
        + " font: 12px/1.5 -apple-system, 'Apple SD Gothic Neo', 'Noto Sans KR', sans-serif;";
      const head = document.createElement("div");
      head.style.cssText = "all: initial; display: block; font: inherit; font-weight: 700;"
        + " color: #c2410c; margin-bottom: 2px;";
      head.textContent = label(attr);
      line.append(head);
      const valueNode = (x) => {
        const h = safeLink(x && typeof x === "object" ? x.h : null);
        const el = document.createElement(h ? "a" : "span");
        el.style.cssText = "all: initial; font: inherit; color: inherit; word-break: keep-all;"
          + " overflow-wrap: anywhere; min-width: 0;"
          + (h ? " color: #b45309; text-decoration: underline; cursor: pointer;" : "");
        el.textContent = valText(x);
        if (h) {
          el.href = h;
          if (!h.startsWith("mailto:")) {
            el.target = "_blank";
            el.rel = "noopener noreferrer";
          }
        }
        return el;
      };
      if (values.length === 1) {
        const t = document.createElement("div");
        t.style.cssText = "all: initial; display: block; font: inherit; color: inherit;";
        t.append(valueNode(values[0]));
        line.append(t);
      } else {
        const ul = document.createElement("ul");
        ul.style.cssText = "all: initial; display: block; margin: 0; padding: 0; list-style: none;"
          + " font: inherit; color: inherit;";
        for (const x of values) {
          const li = document.createElement("li");
          li.style.cssText = "all: initial; display: flex; gap: 6px; font: inherit; color: inherit;"
            + " margin: 1px 0;";
          const dot = document.createElement("span");
          dot.style.cssText = "all: initial; flex: none; width: 4px; height: 4px; margin-top: 8px;"
            + " border-radius: 50%; background: #9a3412;";
          const tx = valueNode(x);
          // whole words wrap (a word is split only if it alone is wider than the card)
          if (tx.tagName === "SPAN") tx.style.overflowWrap = "break-word";
          li.append(dot, tx);
          ul.append(li);
        }
        line.append(ul);
      }
      const anchor = inlineAnchor(rec, titleEl);
      if (anchor) anchor.after(line);
      else rec.prepend(line);
      n += 1;
    }
    return n;
  }

  function render() {
    host.style.display = enabled ? "" : "none";
    $panel.classList.toggle("min", collapsed);
    $status.textContent = status;
    if (!state) {
      $content.innerHTML = "";
      $sum.textContent = "";
      return;
    }
    const pred = state.prediction.slice(0, 5);
    let html = `<div class="sec"><h4>다음에 찾을 정보 (관찰 ${state.n_acquisitions}회)</h4>`;
    pred.forEach((p, i) => {
      html += `<div class="pr${i < TOP ? " top" : ""}"><span>${esc(label(p.attr))}</span>
        <span class="bar"><i style="width:${(100 * p.p).toFixed(1)}%"></i></span>
        <span class="pct">${(100 * p.p).toFixed(0)}%</span></div>`;
    });
    html += "</div>";
    // nothing is promoted before the user has looked at anything (the prior alone is a guess)
    const promote = state.n_acquisitions === 0 ? []
      : state.prediction.filter((p) => p.p >= MIN_P).slice(0, TOP).map((p) => p.attr);
    if (!promote.length) {
      html += `<div class="sec"><div class="muted">${state.n_acquisitions === 0
        ? "아직 본 칸이 없어 페이지를 그대로 둡니다"
        : `아직 확신이 없어 페이지를 그대로 둡니다 (가장 높은 속성 ${(100 * pred[0].p).toFixed(0)}% &lt; ${100 * MIN_P}%)`}</div></div>`;
    }
    for (const attr of promote) {
      let rows = valuesOnPage(attr);
      let fetchBtn = false;
      if (!rows) {
        rows = fromProfiles(attr);
        fetchBtn = !!rows && rows.some((r) => r.text === null && r.it.key.startsWith("/") && !tried.has(r.it.key));
      }
      html += `<div class="sec"><h4>${esc(label(attr))} — 모든 항목</h4>`;
      if (!rows) {
        html += `<div class="muted">이 페이지에는 없는 정보</div>`;
      } else {
        html += `<div class="rows">`;
        rows.forEach((r, k) => {
          if (r.text === null && !valuesOnPage(attr)) return; // not fetched (yet)
          html += `<div class="row" data-attr="${esc(attr)}" data-k="${k}"><span class="t">${esc(r.it.title)}</span>
            <span class="v">${r.text === null ? '<span class="muted">—</span>' : esc(r.text)}</span></div>`;
        });
        html += `</div>`;
        if (fetchBtn) html += `<button class="fetch" data-act="fetch">상세 페이지에서 불러오기</button>`;
      }
      html += "</div>";
    }
    const recent = state.recent.filter((r) => r.attr).slice(-4).reverse();
    if (recent.length) {
      html += `<div class="sec"><h4>최근 관찰</h4>` + recent.map((r) =>
        `<div class="ev">${esc(r.title || r.item)} · ${esc(label(r.attr))} · ${esc(r.event)}</div>`).join("") + "</div>";
    }
    $content.innerHTML = html;
    $content.querySelectorAll(".row").forEach((row) => row.addEventListener("click", () => {
      const attr = row.dataset.attr;
      const rows = valuesOnPage(attr) || fromProfiles(attr);
      const r = rows && rows[+row.dataset.k];
      if (!r) return;
      const el = document.querySelector(`[${ID}="${r.it.eid}"]`);
      if (el) el.scrollIntoView({ block: "center", behavior: "smooth" });
      observe({ item: r.it.key, attr, title: r.it.title }, "panel");
    }));
    const btn = $content.querySelector('[data-act="fetch"]');
    if (btn) btn.addEventListener("click", () => { btn.disabled = true; prefetch(); });
    highlight(promote[0]);
    const shown = inlineRender(promote);
    // compact header: what is promoted, and the fetch button when values live on detail pages
    const needFetch = promote.length && !valuesOnPage(promote[0]) && (fromProfiles(promote[0]) || [])
      .some((r) => r.text === null && r.it.key.startsWith("/") && !tried.has(r.it.key));
    $sum.textContent = !promote.length ? (state.n_acquisitions ? "관찰 중" : "")
      : `${label(promote[0])} 강조 중${shown ? ` · ${shown}개` : ""}`;
    // the promoted attribute lives on the items' own pages: fetch them (3 at a time, at most
    // MAX_PREFETCH, each page once per tab), as a user opening each page would
    if (needFetch && AUTO_FETCH && !fetching) prefetch();
    $hfetch.style.display = needFetch && !AUTO_FETCH ? "" : "none";
    $hfetch.disabled = false;
    shadow.querySelector('[data-act="min"]').textContent = collapsed ? "+" : "–";
  }

  if (typeof window.__mindreaderApi === "function") {
    // test hook (Playwright injects the script into the page world); absent in the extension
    window.__mindreaderDebug = () => ({ boards, attrNames, scannedUrl,
      profiles: Object.fromEntries(profiles), promote: (attr) => inlineRender([attr]) });
  }

  // Lifecycle
  if (typeof chrome !== "undefined" && chrome.runtime && chrome.runtime.onMessage) {
    chrome.runtime.onMessage.addListener((msg) => {
      if (msg && msg.type === "toggle") {
        enabled = !enabled;
        if (!enabled) {
          highlight(null);
          clearInline();
        }
        render();
        if (enabled) scan();
      }
    });
  }
  setInterval(() => { // single-page apps change the URL without reloading
    if (location.href !== lastUrl) {
      lastUrl = location.href;
      setTimeout(scan, 800);
    }
  }, 500);
  let mutTimer = null;
  const ours = (n) => n.nodeType !== 1 || n.hasAttribute(UI) || n === host;
  new MutationObserver((muts) => {
    // the lines this script inserts are not page changes
    if (muts.every((m) => [...m.addedNodes, ...m.removedNodes].every(ours))) return;
    clearTimeout(mutTimer);
    mutTimer = setTimeout(() => {
      const n = document.getElementsByTagName("*").length;
      if (Math.abs(n - lastCount) > 0.05 * lastCount) scan();
    }, 1200);
  }).observe(document.documentElement, { childList: true, subtree: true });
  render();
  scan();
})();
