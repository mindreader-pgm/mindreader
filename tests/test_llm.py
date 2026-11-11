"""LLM baseline: prompt, answer parsing and scoring (no network; the client is a stub)."""

from types import SimpleNamespace

import numpy as np

from mindreader.infosearch.data import Trial
from mindreader.infosearch.llm import (
    DEFAULT_MODEL,
    LLMPredictor,
    build_prompt,
    layout_key,
    parse_ranking,
    prompt_parts,
    ranking_hits,
)
from mindreader.infosearch.models import Batch, step_metrics


def hotel(clicks):
    return Trial("hotel", "s1", "hotel/s1/1", 2,
                 ["price", "location", "services", "facilities", "cleanliness"],
                 np.array(clicks, dtype=int).reshape(-1, 2))


def rotated():
    # attribute 0 is shown on the third row, attributes 1 and 2 above it
    return Trial("demo", "s1", "demo/s1/1", 1, ["co2", "brand", "price"],
                 np.array([[0, 1], [0, 0]]), {}, np.array([2, 0, 1]))


def test_prompt_lists_the_board_and_only_the_history():
    tr = hotel([[1, 2], [0, 2], [0, 4]])
    p = build_prompt(tr, 2)
    assert "a1 price" in p and "a5 cleanliness" in p and "(o1, o2)" in p
    assert "1. o2 / a3 services" in p and "2. o1 / a3 services" in p
    assert "cleanliness" not in p.split("Cells opened so far")[1]  # step 2 itself is not shown
    assert "Return the 2 attribute ids" in p
    assert "none. The next one is the first" in build_prompt(tr, 0)


def test_ids_follow_display_order_and_map_back():
    tr = rotated()
    p = build_prompt(tr, 2)
    assert p.index("a1 brand") < p.index("a2 price") < p.index("a3 co2")
    assert "1. a1 brand" in p and "2. a3 co2" in p  # one option: no column in the history
    assert parse_ranking('{"ranking": ["a3", "a1"]}', tr) == ([0, 1], 0)


def test_parse_drops_invalid_and_repeated_ids():
    tr = hotel([[0, 0]])
    assert parse_ranking('{"ranking": ["a2", "A2", "a9", "x", 4]}', tr, k=3) == ([1, 3], 2)
    assert parse_ranking("not json", tr) == ([], 1)
    assert parse_ranking('{"ranking": "a1"}', tr) == ([], 0)


def test_ranking_hits_agree_with_step_metrics():
    tr = hotel([[0, 3]])
    b = Batch.build("hotel", [tr])
    for ranking in ([3, 1], [1, 3], [0, 1], [3], [0], []):
        p = np.zeros((1, 1, 5))
        for r, a in enumerate(ranking):
            p[0, 0, a] = 2 - r
        if not ranking:
            p[:] = 1.0
        ref = step_metrics(p + 1e-9 * (p.sum() == 0), b)
        got = ranking_hits(ranking, 3, 5)
        assert np.isclose(got["attr@1"], ref["attr@1"][0]), ranking
        assert np.isclose(got["attr@2"], ref["attr@2"][0]), ranking


def test_predictor_sends_the_prompt_and_parses_the_answer():
    calls = []

    def create(**kw):
        calls.append(kw)
        return SimpleNamespace(
            stop_reason="end_turn", model=kw["model"],
            content=[SimpleNamespace(type="thinking", thinking=""),
                     SimpleNamespace(type="text", text='{"ranking": ["a5", "a1"]}')],
            usage=SimpleNamespace(input_tokens=120, output_tokens=30))

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    tr = hotel([[1, 2], [0, 2], [0, 4]])
    rec = LLMPredictor(client=client).rank(tr, 2)
    assert rec["ranking"] == [4, 0] and rec["invalid"] == 0 and not rec["refused"]
    assert rec["input_tokens"] == 120 and rec["served_model"] == DEFAULT_MODEL
    kw = calls[0]
    assert kw["model"] == DEFAULT_MODEL == "claude-haiku-5-5"
    assert kw["output_config"]["effort"] == "low"
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert kw["messages"][0]["content"] == build_prompt(tr, 2)


def test_refusal_gives_an_empty_ranking():
    def create(**kw):
        return SimpleNamespace(stop_reason="refusal", model=kw["model"], content=[],
                               usage=SimpleNamespace(input_tokens=10, output_tokens=0))

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    rec = LLMPredictor(client=client).rank(hotel([[0, 0]]), 0)
    assert rec["refused"] and rec["ranking"] == []


def test_zero_shot_prompt_is_unchanged_by_the_optional_sections():
    tr = hotel([[1, 2], [0, 2], [0, 4]])
    assert build_prompt(tr, 2) == (
        "The person is choosing between two hotels.\n"
        "Options (columns): 2 (o1, o2)\n"
        "Attributes (rows), top to bottom:\n"
        "a1 price\na2 location\na3 services\na4 facilities\na5 cleanliness\n\n"
        "Cells opened so far, in order:\n1. o2 / a3 services\n2. o1 / a3 services\n\n"
        "Return the 2 attribute ids most likely to be opened next, most likely first.")


def test_history_and_examples_are_shown_as_id_sequences():
    tr = hotel([[1, 2], [0, 2]])
    past = [hotel([[0, 0], [1, 0], [0, 4]]), hotel([[1, 1]])]
    shots = [hotel([[0, 3], [1, 3]])]
    stable, variable = prompt_parts(tr, 1, history=past, examples=shots)
    assert "How 1 other people searched this same board" in stable and "- o1/a4 o2/a4" in stable
    assert "Cells opened" not in stable  # nothing step-specific in the cached half
    assert "The 2 most recent earlier boards of this person" in variable
    assert "- o1/a1 o2/a1 o1/a5\n- o2/a2" in variable
    assert variable.index("earlier boards") < variable.index("Cells opened so far")
    assert "This is the first board of this person." in build_prompt(tr, 1, history=[])
    assert "earlier boards" not in build_prompt(tr, 1) and "first board" not in build_prompt(tr, 1)


def test_other_layouts_are_refused():
    tr = rotated()
    same_rows_other_order = Trial("demo", "s2", "demo/s2/1", 1, ["co2", "brand", "price"],
                                  np.array([[0, 1]]), {}, np.array([0, 1, 2]))
    assert layout_key(tr) != layout_key(same_rows_other_order)
    try:
        build_prompt(tr, 1, examples=[same_rows_other_order])
    except ValueError:
        pass
    else:
        raise AssertionError("a trial with another row order must not be used as an example")
    # on its own layout, ids follow that layout: attribute 0 (co2) is row a3
    assert "- a1 a3" in build_prompt(tr, 0, examples=[rotated()])


def test_examples_are_sent_as_a_cached_block():
    calls = []

    def create(**kw):
        calls.append(kw)
        return SimpleNamespace(
            stop_reason="end_turn", model=kw["model"],
            content=[SimpleNamespace(type="text", text='{"ranking": ["a1"]}')],
            usage=SimpleNamespace(input_tokens=5, output_tokens=3,
                                  cache_creation_input_tokens=900, cache_read_input_tokens=None))

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    tr, shots = hotel([[1, 2], [0, 2]]), [hotel([[0, 3], [1, 3]])]
    rec = LLMPredictor(client=client).rank(tr, 1, history=[], examples=shots)
    blocks = calls[0]["messages"][0]["content"]
    assert blocks[0]["cache_control"] == {"type": "ephemeral"} and "cache_control" not in blocks[1]
    assert blocks[0]["text"] + blocks[1]["text"] == build_prompt(tr, 1, history=[], examples=shots)
    assert rec["cache_write_tokens"] == 900 and rec["cache_read_tokens"] == 0
