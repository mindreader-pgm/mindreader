"""Local MindReader server for the browser extension (demo/extension/).

    uv run python demo/server.py [--port 8765] [--model M3] [--snapshots DIR]
                                 [--save-dom DIR]

Listens on 127.0.0.1 only. The extension sends the page DOM (with data-mr-id ids) and the
user's cell-level events; the server converts pages to boards (mindreader.board.extract),
keeps one session per tab, and returns the site-general need model's predictive distribution
over the next attribute.

Endpoints (JSON POST unless noted):
    GET  /health
    POST /extract  {session, url, html, prefetch?}  -> boards + attribute names + state
    POST /observe  {session, item, attr, event, url} -> state
    POST /state    {session}                         -> state
    POST /reset    {session}
Events are appended to outputs/board_sessions/<session>.jsonl, which stays on this machine.
`--save-dom DIR` also saves every page the extension sends (the DOM as the user's browser
rendered it) as DIR/<time>_<host>_<path>.html, for developing the converter on sites that block
automated browsers. Pages can contain personal data shown while logged in; DIR stays local.
`--snapshots DIR` also serves saved pages by path, /ko/people/faculty -> DIR/ko_people_faculty.html
(for the Playwright test).
"""

import argparse
import json
import re
import time
from pathlib import Path
from urllib.parse import urlparse

from flask import Flask, abort, jsonify, request, send_from_directory

from mindreader.board.extract import extract
from mindreader.board.session import Session, load_model

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "outputs" / "board_sessions"
LOCAL_ORIGIN = re.compile(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$")


def create_app(model, snapshots: Path | None = None, log_dir: Path | None = LOG_DIR,
               save_dom: Path | None = None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024
    sessions: dict[str, Session] = {}

    def sess(body) -> Session:
        sid = re.sub(r"[^\w.-]", "_", str(body.get("session") or "default"))[:64]
        if sid not in sessions:
            sessions[sid] = Session(model)
            sessions[sid].sid = sid
        return sessions[sid]

    def log(s: Session, rec: dict):
        if log_dir is None:
            return
        log_dir.mkdir(parents=True, exist_ok=True)
        with open(log_dir / f"{s.sid}.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"t": time.time(), **rec}, ensure_ascii=False) + "\n")

    @app.after_request
    def cors(resp):  # only local pages (the Playwright test); the extension needs no CORS
        origin = request.headers.get("Origin", "")
        if LOCAL_ORIGIN.match(origin):
            resp.headers["Access-Control-Allow-Origin"] = origin
            resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
        return resp

    @app.route("/<path:_any>", methods=["OPTIONS"])
    def preflight(_any):
        return ("", 204)

    @app.get("/health")
    def health():
        return jsonify(ok=True, model=getattr(model, "name", type(model).__name__),
                       sessions=len(sessions))

    @app.post("/extract")
    def do_extract():
        body = request.get_json(force=True)
        s = sess(body)
        t = time.perf_counter()
        boards = extract(body.get("html", ""), body.get("url"))
        if save_dom is not None:
            save_dom.mkdir(parents=True, exist_ok=True)
            u = urlparse(body.get("url") or "")
            slug = re.sub(r"[^\w.-]+", "_", f"{u.netloc}{u.path}")[:120].strip("_")
            tag = "_prefetch" if body.get("prefetch") else ""
            (save_dom / f"{time.strftime('%Y%m%d-%H%M%S')}_{slug}{tag}.html").write_text(
                f"<!-- {body.get('url')} -->\n" + body.get("html", ""), encoding="utf-8")
        boards = s.keep_boards(boards)
        names = s.add_boards(boards)
        log(s, {"type": "extract", "url": body.get("url"), "prefetch": bool(body.get("prefetch")),
                "boards": [(b.kind, len(b.items), len(b.columns)) for b in boards]})
        return jsonify(boards=[b.to_json() for b in boards], attrs=names, state=s.state(),
                       seconds=round(time.perf_counter() - t, 3))

    @app.post("/observe")
    def observe():
        body = request.get_json(force=True)
        s = sess(body)
        added = s.observe(str(body.get("item")), body.get("attr"), body.get("event", "click"))
        log(s, {"type": "observe", "url": body.get("url"), "item": body.get("item"),
                "attr": body.get("attr"), "event": body.get("event"), "acquisition": added})
        return jsonify(state=s.state(), added=added)

    @app.post("/state")
    def state():
        return jsonify(state=sess(request.get_json(force=True)).state())

    @app.post("/reset")
    def reset():
        body = request.get_json(force=True)
        sessions.pop(sess(body).sid, None)
        return jsonify(ok=True)

    if snapshots is not None:  # /ko/people/faculty -> DIR/ko_people_faculty.html
        @app.get("/<path:page>")
        def snap(page):
            name = page.strip("/").replace("/", "_") + ".html"
            if not (snapshots / name).is_file():
                abort(404)
            return send_from_directory(snapshots, name)

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--model", default="M3")
    ap.add_argument("--model-file", "--models-pkl", dest="model_file", type=Path,
                    help="a .json model file or a training pickle (default: models/m3.json)")
    ap.add_argument("--snapshots", type=Path)
    ap.add_argument("--save-dom", type=Path, help="save each page the extension sends here")
    args = ap.parse_args()
    model = load_model(args.model_file, args.model)
    model.name = args.model
    app = create_app(model, args.snapshots, save_dom=args.save_dom)
    print(f"MindReader server on http://127.0.0.1:{args.port} (model {args.model})")
    app.run(host="127.0.0.1", port=args.port, threaded=True)


if __name__ == "__main__":
    main()
