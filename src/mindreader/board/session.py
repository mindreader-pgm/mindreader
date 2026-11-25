"""A browsing session as one information-board trial, and next-attribute prediction.

Boards from every page the user visits are merged into one board:
* items are keyed by their detail-page path, so a professor in the faculty list and the
  professor's own page are the same item;
* attributes are keyed by column type (email, phone, research, ...), or by the page's label
  for free-text columns.

Each observed look at a cell (a click, a copy, or a hover longer than the dwell threshold) is
one acquisition (item, attribute). The acquisitions form a Trial in exactly the format of the
public information-search datasets (mindreader.infosearch), so the site-general models
(pooled M3, R) apply without refitting.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from mindreader.infosearch import store
from mindreader.infosearch.data import Trial
from mindreader.infosearch.models import Batch

from .extract import GOOD_COVER, Board, Column

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = ROOT / "models" / "m3.json"  # the fitted model shipped with the repository
NOT_A_NEED = {"name", "image"}  # titles and photos identify an item; they are not looked up


def attr_name(col: Column) -> str | None:
    if col.type in NOT_A_NEED:
        return None
    return col.type if col.type not in ("text", "number") else col.name


def load_model(path: Path | str | None = None, name: str = "M3"):
    """The shipped model, a .json model file, or the model `name` in a training pickle."""
    path = Path(path or DEFAULT_MODEL)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    return store.load(path, name)


@dataclass
class Session:
    model: object
    attrs: list[str] = field(default_factory=list)  # in first-seen display order
    items: dict[str, int] = field(default_factory=dict)
    titles: dict[str, str] = field(default_factory=dict)
    clicks: list[tuple[int, int]] = field(default_factory=list)
    log: list[dict] = field(default_factory=list)

    def keep_boards(self, boards: list[Board]) -> list[Board]:
        """Drop a page's profile when the page is a list page in disguise.

        A page addressed by an id can be an item's page (a product) or a list (Coupang's
        /np/campaigns/82). On a page with a large list, the profile is kept only if an earlier
        list linked to the page as one of its items."""
        big = any(b.kind == "list" and len(b.items) >= 8
                  and sum(c.coverage >= GOOD_COVER for c in b.columns) >= 3 for b in boards)
        return [b for b in boards
                if b.kind != "profile" or not big or b.items[0].key in self.items]

    def add_boards(self, boards: list[Board]) -> list[list[str | None]]:
        """Register the boards' items and attributes; returns each column's attribute name."""
        names = []
        for b in boards:
            cols = []
            for c in sorted(b.columns, key=lambda c: c.pos):
                a = attr_name(c)
                if a is not None and a not in self.attrs:
                    self.attrs.append(a)
            for c in b.columns:
                cols.append(attr_name(c))
            for it in b.items:
                self._item(it.key, it.title)
            names.append(cols)
        return names

    def _item(self, key: str, title: str = "") -> int:
        if key not in self.items:
            self.items[key] = len(self.items)
        if title and not self.titles.get(key):
            self.titles[key] = title
        return self.items[key]

    def observe(self, item: str, attr: str | None, event: str = "click", **extra) -> bool:
        """Record an event; returns True if it is a new acquisition for the model."""
        rec = {"t": time.time(), "item": item, "attr": attr, "event": event, **extra}
        added = False
        if attr is not None:
            if attr not in self.attrs:
                self.attrs.append(attr)
            pair = (self._item(item), self.attrs.index(attr))
            if not self.clicks or self.clicks[-1] != pair:  # hover jitter on the same cell
                self.clicks.append(pair)
                added = True
        rec["acquisition"] = added
        self.log.append(rec)
        return added

    def trial(self, extra_step: bool = True) -> Trial:
        clicks = list(self.clicks) + ([(0, 0)] if extra_step else [])
        return Trial("live", "user", "session", max(len(self.items), 1), list(self.attrs),
                     np.array(clicks, dtype=int).reshape(-1, 2),
                     pos=np.arange(len(self.attrs)))

    def predict(self) -> list[tuple[str, float]]:
        """P(next attribute | acquisitions so far), most likely first."""
        if not self.attrs:
            return []
        b = Batch.build("live", [self.trial()])
        p = self.model.predict(b)[0, len(self.clicks), : len(self.attrs)]
        p = p / p.sum()
        order = np.argsort(-p, kind="stable")
        return [(self.attrs[i], float(p[i])) for i in order]

    def state(self, top: int = 2) -> dict:
        pred = self.predict()
        return {"prediction": [{"attr": a, "p": round(p, 4)} for a, p in pred],
                "promote": [a for a, _ in pred[:top]],
                "n_acquisitions": len(self.clicks), "attrs": self.attrs,
                "recent": [{k: r[k] for k in ("item", "attr", "event", "acquisition")}
                           | {"title": self.titles.get(r["item"], "")}
                           for r in self.log[-6:]]}
