"""LLM baseline against the need models on the same steps.

    uv run python -I scripts/model/llm_baseline.py --dry-run     # prompt + token estimate, no API call
    uv run python -I scripts/model/llm_baseline.py --dry-run --count   # exact tokens of 40 prompts
    uv run python -I scripts/model/llm_baseline.py --limit 5     # smoke test (paid)
    uv run python -I scripts/model/llm_baseline.py [--n 300] [--model claude-haiku-5-5]
    uv run python -I scripts/model/llm_baseline.py --history 5 --examples 10

A fixed random sample of steps is drawn per dataset from the dev split. The LLM is asked for
the two most likely next attributes at each of them; uniform, the per-dataset Markov chain,
M3 and the adaptive model shipped in models/ are scored on exactly those steps (--models-pkl
and --adaptive-pkl take training pickles instead; a pickle also adds R).

What the LLM is shown besides the current trial:
    --history N    the person's N most recent earlier trials on the same board layout
    --examples K   one trial each of K other people (fit split) on the same board layout,
                   drawn once per layout and reused for every step

Answers are cached in outputs/llm/<model>_<effort>[_hN_eK].jsonl, keyed by trial and step, so
a rerun calls the API only for missing steps. API errors are not cached and are retried on the
next run. `--split test` needs --confirm-test, writes its result only when every step is
answered, and refuses to overwrite it. Needs credentials (ANTHROPIC_API_KEY) and
`uv sync --extra train --extra llm`.
"""

import argparse
import json
import pickle
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from mindreader.infosearch import store
from mindreader.infosearch.data import load_all, split_of
from mindreader.infosearch.llm import (
    DEFAULT_MODEL,
    SYSTEM,
    LLMPredictor,
    build_prompt,
    layout_key,
    ranking_hits,
)
from mindreader.infosearch.models import (
    ORDERED,
    Batch,
    Markov,
    Uniform,
    chain_by_subject,
    cluster_ci,
    macro_ci,
    step_metrics,
    subject_sequences,
    unchain,
    with_history_features,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
MODELS = ROOT / "models"
DOMAIN = {"hotel": "hotel", "carbon_milk": "carbon", "carbon_bread": "carbon", "tax": "tax"}
POOLED = ("R", "M3")
ADAPTIVE = "M3h+c+hist"
KEYS = ("attr@1", "attr@2")


def key(tr, t) -> str:
    return f"{tr.trial_id}|{t}"


def sample_steps(batch: Batch, n: int, seed: int) -> list[tuple[int, int]]:
    """n (trial row, step) pairs of the batch, uniform over its steps, in a fixed order."""
    rows, ts = np.nonzero(batch.mask)
    pick = np.random.default_rng(seed).permutation(len(rows))[:n]
    return [(int(rows[i]), int(ts[i])) for i in sorted(pick)]


def earlier_trials(batch: Batch, n: int) -> dict[int, list]:
    """For each trial row, the person's n most recent earlier trials with the same layout,
    oldest first."""
    out = {}
    for group in subject_sequences(batch):
        for i, row in enumerate(group):
            same = [batch.trials[r] for r in group[:i]
                    if layout_key(batch.trials[r]) == layout_key(batch.trials[row])]
            out[row] = same[-n:]
    return out


def pick_examples(fit: Batch, k: int, seed: int) -> dict[tuple, list]:
    """Per board layout, one random trial each of k random fit participants."""
    by_layout: dict[tuple, dict[str, list]] = {}
    for tr in fit.trials:
        by_layout.setdefault(layout_key(tr), {}).setdefault(tr.subject, []).append(tr)
    out = {}
    for lay, per in sorted(by_layout.items()):
        rng = np.random.default_rng(seed)
        people = [sorted(per)[i] for i in rng.permutation(len(per))[:k]]
        out[lay] = [per[p][int(rng.integers(len(per[p])))] for p in people]
    return out


def load_cache(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path) as f:
        return {(r := json.loads(line))["key"]: r for line in f if line.strip()}


def run_llm(todo, cache_path: Path, args) -> int:
    """Call the API for the steps in `todo`, appending to the cache."""
    import anthropic

    pred = LLMPredictor(model=args.model, effort=args.effort)
    lock, errors, done = threading.Lock(), 0, 0
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as ex, open(cache_path, "a") as f:
        futs = {ex.submit(pred.rank, tr, t, hist, ex_): (tr, t) for tr, t, hist, ex_ in todo}
        for fut in as_completed(futs):
            tr, t = futs[fut]
            try:
                rec = fut.result()
            except anthropic.RateLimitError as e:
                errors += 1
                print(f"   rate limited on {key(tr, t)}: {e.message}", flush=True)
                continue
            except anthropic.APIStatusError as e:
                errors += 1
                print(f"   API error {e.status_code} on {key(tr, t)}: {e.message}", flush=True)
                continue
            except anthropic.APIConnectionError as e:
                errors += 1
                print(f"   connection error on {key(tr, t)}: {e}", flush=True)
                continue
            with lock:
                f.write(json.dumps(rec | {"key": key(tr, t)}) + "\n")
                f.flush()
            done += 1
            if done % 100 == 0:
                print(f"   {done}/{len(todo)} answered", flush=True)
    return errors


def estimate_tokens(steps, todo, base_cache: dict, model: str | None = None) -> tuple[float, str]:
    """Input tokens of the calls in `todo`.

    With `model`, 40 of the prompts are sent to the token counting endpoint (no generation,
    not billed) and the mean is scaled up; the output schema's tokens are not included.
    Otherwise, with enough answered zero-shot calls, tokens are fit as a line in prompt
    characters (this runs about 20% low once id sequences are added), else characters / 4."""
    if model and todo:
        import anthropic

        client = anthropic.Anthropic()
        pick = np.random.default_rng(0).permutation(len(todo))[:40]
        n = [client.messages.count_tokens(
            model=model, system=SYSTEM,
            messages=[{"role": "user", "content": build_prompt(
                todo[i][0], todo[i][1], history=todo[i][2], examples=todo[i][3])}]).input_tokens
            for i in pick]
        return float(np.mean(n) * len(todo)), f"counted on {len(n)} prompts, without the schema"
    chars = np.array([len(build_prompt(tr, t, history=h, examples=e)) for tr, t, h, e in todo])
    known = [(len(build_prompt(tr, t)), base_cache[key(tr, t)]["input_tokens"])
             for tr, t, _, _ in steps if key(tr, t) in base_cache]
    if len(known) >= 50:
        slope, icpt = np.polyfit(*np.array(known, dtype=float).T, 1)
        return float((slope * chars + icpt).sum()), "fit on this model's zero-shot calls"
    return float((chars + len(SYSTEM)).sum() / 4), "characters / 4, rough"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--confirm-test", action="store_true")
    ap.add_argument("--n", type=int, default=300, help="sampled steps per dataset")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--history", type=int, default=0, help="earlier trials of the person shown")
    ap.add_argument("--examples", type=int, default=0, help="other people's trials shown")
    ap.add_argument("--datasets", nargs="+", default=sorted(DOMAIN), choices=sorted(DOMAIN))
    ap.add_argument("--models-pkl", type=Path,
                    help="training pickle with R and M3 (default: models/m3.json, M3 only)")
    ap.add_argument("--adaptive-pkl", type=Path,
                    help=f"model file or pickle holding '{ADAPTIVE}' (default: models/adaptive.json)")
    ap.add_argument("--limit", type=int, default=None, help="max new API calls this run")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--count", action="store_true",
                    help="with --dry-run: count tokens of 40 prompts through the API (free)")
    args = ap.parse_args()

    cond = f"_h{args.history}_e{args.examples}" if args.history or args.examples else ""
    stem = f"{args.model}_{args.effort}{cond}"
    dest = OUT / f"llm_baseline_{'test_' if args.split == 'test' else ''}{stem}.json"
    if args.split == "test" and not args.dry_run:
        if not args.confirm_test:
            raise SystemExit("the test split is scored once per setting: pass --confirm-test")
        if dest.exists():
            raise SystemExit(f"{dest} exists: this setting has been scored on test")

    trials = load_all()
    part = {s: {d: Batch.build(d, [t for t in trials if t.dataset == d and split_of(t.subject) == s])
                for d in args.datasets} for s in ("fit", args.split)}
    fit, ev = part["fit"], part[args.split]
    picks = {d: sample_steps(ev[d], args.n, args.seed) for d in args.datasets}
    steps = []  # (trial, step, history or None, examples or None)
    for d in args.datasets:
        # boards without a recorded order (carbon) have no history to show
        hist = earlier_trials(ev[d], args.history) if args.history and d in ORDERED else None
        shots = pick_examples(fit[d], args.examples, args.seed) if args.examples else None
        for r, t in picks[d]:
            tr = ev[d].trials[r]
            steps.append((tr, t, hist[r] if hist else None,
                          shots.get(layout_key(tr)) if shots else None))
    cache_path = OUT / "llm" / f"{stem}.jsonl"
    cache = load_cache(cache_path)
    todo = [s for s in steps if key(s[0], s[1]) not in cache]
    print(f"sampled {args.split} steps: " + ", ".join(f"{d} {len(picks[d])}" for d in args.datasets)
          + f"; history {args.history}, examples {args.examples}; {len(todo)} not cached")

    if args.dry_run:
        tr, t, h, e = next((s for s in steps if s[1] >= 3 and (s[2] or not args.history)),
                           steps[0])
        print("\n--- example prompt ---\n" + build_prompt(tr, t, history=h, examples=e)
              + "\n--- end ---")
        base = load_cache(OUT / "llm" / f"{args.model}_{args.effort}.jsonl")
        tokens, how = estimate_tokens(steps, todo, base, args.model if args.count else None)
        print(f"\n{len(todo)} calls to make; about {tokens / 1e6:.2f}M input tokens ({how}; "
              "output and thinking tokens come on top)")
        return

    errors = run_llm(todo[: args.limit], cache_path, args) if todo else 0
    cache = load_cache(cache_path)
    missing = sum(key(s[0], s[1]) not in cache for s in steps)
    if args.split == "test" and missing:
        raise SystemExit(f"{missing} steps unanswered ({errors} API errors): rerun to finish; "
                         "the test result is written only when complete")

    preds = {"uniform": {d: Uniform().predict(ev[d]) for d in args.datasets},
             "markov": {d: Markov().fit(fit[d]).predict(ev[d]) for d in args.datasets}}
    if args.models_pkl:  # a training pickle: R and M3
        with open(args.models_pkl, "rb") as fh:
            pooled = pickle.load(fh)["pooled"]
        for name in POOLED:
            if name in pooled:
                preds[name] = {d: pooled[name].predict(ev[d]) for d in args.datasets}
    else:  # the models shipped with the repository
        m3 = store.load(MODELS / "m3.json")
        preds["M3"] = {d: m3.predict(ev[d]) for d in args.datasets}
    adaptive_file = args.adaptive_pkl or MODELS / "adaptive.json"
    if adaptive_file.exists():
        adaptive = store.load(adaptive_file, ADAPTIVE)
        preds[ADAPTIVE] = {}
        for d in args.datasets:  # site statistics from fit, the person's own earlier trials
            chained = chain_by_subject(with_history_features(ev[d], fit[d], None))
            preds[ADAPTIVE][d] = unchain(adaptive.predict(chained), chained, ev[d])

    rows, subj, recs = {}, {}, []  # rows[model][dataset][metric] = per-step values
    for d in args.datasets:
        b = ev[d]
        flat = np.cumsum(b.mask).reshape(b.mask.shape) - 1  # index of (row, step) in step_metrics
        have = [(r, t) for r, t in picks[d] if key(b.trials[r], t) in cache]
        sel = np.array([flat[r, t] for r, t in have], dtype=int)
        subj[d] = np.array([b.trials[r].subject for r, _ in have])
        for name, per in preds.items():
            m = step_metrics(per[d], b)
            rows.setdefault(name, {})[d] = {k: m[k][sel] for k in KEYS}
        hits = []
        for r, t in have:
            rec = cache[key(b.trials[r], t)]
            recs.append(rec)
            hits.append(ranking_hits(rec["ranking"], int(b.y[r, t]), b.trials[r].n_attrs))
        rows.setdefault("llm", {})[d] = {k: np.array([h[k] for h in hits]) for k in KEYS}

    n_done = {d: len(subj[d]) for d in args.datasets}
    if not sum(n_done.values()):
        raise SystemExit("no cached answers yet")
    ds = [d for d in args.datasets if n_done[d]]
    res = {"model": args.model, "effort": args.effort, "split": args.split, "seed": args.seed,
           "history": args.history, "examples": args.examples, "n": n_done,
           "api_errors_this_run": errors, "table": {}, "diff": {}}
    print(f"\n== {args.split} sample, attr@1 / attr@2 per dataset (n = "
          + ", ".join(f"{d} {n_done[d]}" for d in ds) + "), then macro")
    for name, per in rows.items():
        cells = {d: {k: float(per[d][k].mean()) for k in KEYS} for d in ds}
        macro = {k: float(np.mean([cells[d][k] for d in ds])) for k in KEYS}
        res["table"][name] = cells | {"macro": macro}
        label = stem if name == "llm" else name
        print(f"   {label:30s} " + "  ".join(f"{cells[d]['attr@1']:.3f}/{cells[d]['attr@2']:.3f}"
                                             for d in ds)
              + f"   {macro['attr@1']:.3f}/{macro['attr@2']:.3f}")

    print("\n== LLM minus model, attr@2 (participant-cluster bootstrap, 95% CI)")
    for name in rows:
        if name == "llm":
            continue
        diffs = {d: rows["llm"][d]["attr@2"] - rows[name][d]["attr@2"] for d in ds}
        per = {d: cluster_ci(diffs[d], subj[d]) for d in ds}
        mac = macro_ci(diffs, {d: subj[d] for d in ds}, DOMAIN)
        res["diff"][name] = per | {"macro": mac}
        print(f"   llm - {name:10s} macro {mac[0]:+.3f} [{mac[1]:+.3f}, {mac[2]:+.3f}]   "
              + "  ".join(f"{d} {per[d][0]:+.3f}" for d in ds))

    lat = np.array([r["latency"] for r in recs])
    res["llm_calls"] = {
        "latency_ms_median": float(np.median(lat) * 1e3),
        "latency_ms_p95": float(np.percentile(lat, 95) * 1e3),
        "input_tokens": int(sum(r["input_tokens"] for r in recs)),
        "cache_write_tokens": int(sum(r.get("cache_write_tokens", 0) for r in recs)),
        "cache_read_tokens": int(sum(r.get("cache_read_tokens", 0) for r in recs)),
        "output_tokens": int(sum(r["output_tokens"] for r in recs)),
        "invalid_ids": int(sum(r["invalid"] for r in recs)),
        "empty_rankings": int(sum(not r["ranking"] for r in recs)),
        "refused": int(sum(r["refused"] for r in recs)),
        "served_models": sorted({r["served_model"] for r in recs}),
    }
    c = res["llm_calls"]
    print(f"\n   LLM calls: median {c['latency_ms_median']:.0f} ms, p95 {c['latency_ms_p95']:.0f} ms; "
          f"input tokens {c['input_tokens']} uncached + {c['cache_write_tokens']} cache writes + "
          f"{c['cache_read_tokens']} cache reads, output {c['output_tokens']}; invalid ids "
          f"{c['invalid_ids']}, empty {c['empty_rankings']}, refused {c['refused']}; served by "
          f"{', '.join(c['served_models'])}")
    if errors:
        print(f"   {errors} API errors this run (not cached; rerun to retry)")

    dest.write_text(json.dumps(res, indent=2, default=float))
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
