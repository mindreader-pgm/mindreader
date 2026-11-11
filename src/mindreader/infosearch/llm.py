"""LLM baseline for next-attribute prediction on information boards.

The LLM gets what the need model gets, the board's layout and the cells opened so far in the
trial, plus what the need model does not use: the attributes' names and one line of context
about the board. It returns the attributes it expects next, most likely first. It is a
comparison point only; nothing here feeds the need model.

Sampling parameters are not accepted by current models, so answers are not deterministic:
cache them (scripts/model/llm_baseline.py) and report the cached run.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np

from mindreader.infosearch.data import Trial

DEFAULT_MODEL = "claude-haiku-5-5"

SYSTEM = """You predict which piece of information a person will look up next on an \
information board. The board is a table of options (columns) and attributes (rows). Every cell \
is hidden until the person opens it. You are not told what the person is trying to decide \
beyond the board's description; infer their search pattern from the cells they opened.

Return the ids of the attributes (rows) the person is most likely to open next, most likely \
first. Predict only the attribute, not the option."""

SCHEMA = {
    "type": "object",
    "properties": {"ranking": {"type": "array", "items": {"type": "string"}}},
    "required": ["ranking"],
    "additionalProperties": False,
}

CONTEXT = {
    "hotel": "The person is choosing between two hotels.",
    "carbon_milk": "The person is shopping for milk among four products. Opening a row shows "
                   "that attribute for all four products at once.",
    "carbon_bread": "The person is shopping for bread among four products. Opening a row shows "
                    "that attribute for all four products at once.",
    "tax": "The person is deciding whether to report their income honestly or to evade tax, "
           "and inspects boxes describing the situation.",
    "gamble": "The person is choosing between two options that differ in their outcome and in "
              "its probability or delay.",
    "risky6x4": "The person is choosing one of six gambles. Each row is a possible outcome; a "
                "cell shows what a gamble pays under that outcome.",
}

# Row names of the carbon boards, in attribute order (the datasets store them as attr2..attr26).
# Translated from the study's German codebook.
_CARBON_SHARED = ["climate score label", "brand", "organic or conventional", "price",
                  "package size", "packaging material", "GMO-free or not", "best-before date",
                  "environmental score label", "origin label"]
_CARBON_NUTRITION = ["lactose content", "gluten content", "nutrition claims", "Nutri-Score",
                     "energy", "fat", "saturated fat", "carbohydrates", "sugar", "fibre",
                     "protein", "salt"]
ATTR_NAMES = {
    "carbon_milk": _CARBON_SHARED + ["pasteurisation", "homogenised or not"] + _CARBON_NUTRITION
    + ["animal welfare label"],
    "carbon_bread": _CARBON_SHARED + ["sourdough or not", "preservatives"] + _CARBON_NUTRITION
    + ["wholegrain share"],
    "tax": ["income", "tax", "audit probability", "fine", "expected value of the sure option",
            "expected value of the risky option"],
}


def attr_names(tr: Trial) -> list[str]:
    names = ATTR_NAMES.get(tr.dataset)
    return list(names[: tr.n_attrs]) if names else list(tr.attrs)


def display_order(tr: Trial) -> np.ndarray:
    """Attribute indices from the top row of the board to the bottom."""
    return np.argsort(tr.positions(), kind="stable")


def layout_key(tr: Trial) -> tuple:
    """Trials with the same key show the same rows in the same order, so ids mean the same."""
    return tr.dataset, tr.n_alts, tr.n_attrs, tuple(int(p) for p in tr.positions())


def _sequence(tr: Trial, row: dict[int, int]) -> str:
    """A whole trial on one line, as ids: `o2/a3 o1/a3 o1/a5` (or `a3 a5` with one column)."""
    return " ".join(("" if tr.n_alts == 1 else f"o{int(alt) + 1}/") + f"a{row[int(a)]}"
                    for alt, a in tr.clicks)


def prompt_parts(tr: Trial, t: int, k: int = 2, history: list[Trial] | None = None,
                 examples: list[Trial] | None = None) -> tuple[str, str]:
    """(stable, variable) halves of the prompt for step t; the prompt is the two joined by a
    blank line. The stable half (board and examples) is the same for every step on boards
    with this layout, so it can be cached.

    history: the person's earlier trials, oldest first; None leaves the section out, an empty
    list says this is their first board. examples: trials of other people on the same board.
    Both must share the trial's layout. Ids a1..aK follow display order."""
    names, order = attr_names(tr), display_order(tr)
    row = {int(a): i + 1 for i, a in enumerate(order)}
    for other in (history or []) + (examples or []):
        if layout_key(other) != layout_key(tr):
            raise ValueError(f"{other.trial_id} has another layout than {tr.trial_id}")
    stable = [CONTEXT.get(tr.dataset, "The person is comparing options.")]
    if tr.n_alts > 1:  # with one column a look is identified by its row alone
        stable.append(f"Options (columns): {tr.n_alts} ("
                      + ", ".join(f"o{j + 1}" for j in range(tr.n_alts)) + ")")
    stable.append("Attributes (rows), top to bottom:")
    stable += [f"a{i + 1} {names[int(a)]}" for i, a in enumerate(order)]
    if examples:
        stable.append("")
        stable.append(f"How {len(examples)} other people searched this same board, one line per "
                      "person, cells in the order they opened them:")
        stable += [f"- {_sequence(e, row)}" for e in examples]
    variable = []
    if history is not None:
        if history:
            variable.append(f"The {len(history)} most recent earlier boards of this person (same "
                            "layout, other contents), oldest first:")
            variable += [f"- {_sequence(h, row)}" for h in history]
        else:
            variable.append("This is the first board of this person.")
        variable.append("")
    if t == 0:
        variable.append("Cells opened so far: none. The next one is the first.")
    else:
        variable.append("Cells opened so far, in order:")
        for n, (alt, a) in enumerate(tr.clicks[:t], 1):
            where = "" if tr.n_alts == 1 else f"o{int(alt) + 1} / "
            variable.append(f"{n}. {where}a{row[int(a)]} {names[int(a)]}")
    variable.append("")
    k = min(k, tr.n_attrs)
    variable.append(f"Return the {k} attribute ids most likely to be opened next, most likely "
                    "first.")
    return "\n".join(stable), "\n".join(variable)


def build_prompt(tr: Trial, t: int, k: int = 2, history: list[Trial] | None = None,
                 examples: list[Trial] | None = None) -> str:
    """The board, optional examples and history, and the first t acquisitions of the trial."""
    return "\n\n".join(prompt_parts(tr, t, k, history, examples))


def parse_ranking(text: str, tr: Trial, k: int = 2) -> tuple[list[int], int]:
    """(attribute indices in ranked order, number of invalid ids in the answer)."""
    try:
        ids = json.loads(text).get("ranking", [])
    except (json.JSONDecodeError, AttributeError):
        return [], 1
    order = display_order(tr)
    out, invalid = [], 0
    for raw in ids if isinstance(ids, list) else []:
        s = str(raw).strip().lower().lstrip("a")
        if s.isdigit() and 1 <= int(s) <= tr.n_attrs:
            a = int(order[int(s) - 1])
            if a not in out:
                out.append(a)
        else:
            invalid += 1
    return out[:k], invalid


def ranking_hits(ranking: list[int], target: int, n_attrs: int) -> dict[str, float]:
    """attr@1 and attr@2 of a ranked list. Attributes left unranked tie behind the ranked ones
    and get the expected credit under random tie-breaking, as step_metrics gives the models."""
    if target in ranking:
        r = ranking.index(target)
        return {"attr@1": float(r == 0), "attr@2": float(r <= 1)}
    gt, eq = len(ranking), n_attrs - len(ranking)
    return {f"attr@{k}": float(np.clip((k - gt) / eq, 0, 1)) for k in (1, 2)}


@dataclass
class LLMPredictor:
    model: str = DEFAULT_MODEL
    effort: str = "low"
    k: int = 2
    max_tokens: int = 16000  # includes thinking tokens
    client: object = field(default=None, repr=False)

    def __post_init__(self):
        if self.client is None:
            import anthropic

            self.client = anthropic.Anthropic(max_retries=4)

    def rank(self, tr: Trial, t: int, history: list[Trial] | None = None,
             examples: list[Trial] | None = None) -> dict:
        """One API call for step t of the trial. Latency includes the SDK's retries."""
        stable, variable = prompt_parts(tr, t, self.k, history, examples)
        content = stable + "\n\n" + variable
        if examples:  # the board and its examples repeat across steps: let the API cache them
            content = [{"type": "text", "text": stable + "\n\n",
                        "cache_control": {"type": "ephemeral"}},
                       {"type": "text", "text": variable}]
        t0 = time.perf_counter()
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM,
            messages=[{"role": "user", "content": content}],
            output_config={"effort": self.effort,
                           "format": {"type": "json_schema", "schema": SCHEMA}},
        )
        latency = time.perf_counter() - t0
        refused = resp.stop_reason == "refusal"
        text = next((b.text for b in resp.content if b.type == "text"), "")
        ranking, invalid = ([], 0) if refused else parse_ranking(text, tr, self.k)
        u = resp.usage
        return {"ranking": ranking, "invalid": invalid, "refused": refused,
                "stop_reason": resp.stop_reason, "served_model": resp.model, "latency": latency,
                "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                "cache_write_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0,
                "cache_read_tokens": getattr(u, "cache_read_input_tokens", 0) or 0}
