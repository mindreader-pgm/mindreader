# MindReader

MindReader watches which piece of information a user looks up across parallel items (the
e-mail of one professor after another, the price of one product after another), infers the
attribute they will want next, and shows that attribute for every item at once. Inference is a
small probabilistic graphical model that runs locally. No LLM is involved.

Course project, Seoul National University CSE (Jeongin Park, Omin Kwon, Yeonjae Kim, Dawoon
Jeong).

## Approach

1. **Page → board.** A web page is converted to a board: items × attributes (professors ×
   {e-mail, phone, lab, ...}).
2. **Observation.** Each look at a cell (a click, a copy, or the pointer resting for 1 s) is
   recorded as an acquisition (item, attribute).
3. **Inference.** A hidden Markov model over latent *search modes* gives the probability of the
   next attribute from the acquisitions so far.
4. **Promotion.** An attribute with probability ≥ 0.25 is highlighted on every item, or
   fetched from the items' own pages and inserted under each item.

## System

```
web page in Chrome
   │  demo/extension/content.js    stamps elements with ids, watches looks at cells
   │  demo/extension/background.js relays calls, one session per tab
   ▼
demo/server.py (127.0.0.1:8765)
   ├─ board/extract.py, annotate.py   page → boards (items × attributes)
   ├─ board/session.py                merges the boards of a visit, records the looks
   └─ infosearch/models.py            P(next attribute | looks so far)
   │
   ▼
content.js promotes the predicted attribute in the page
```

### Page → board

A board is a list of items, a list of attribute columns, and for every cell the ids of the
page elements that show it, so that a click or a hover can be mapped back to a cell. Boards
come from three sources, tried in this order:

1. **Markup in the page.** The page states its items and fields with schema.org microdata
   (`itemscope`, `itemprop`) or with the attributes below.
2. **Site rules.** For the demo sites, `src/mindreader/board/sites.json` holds XPath rules
   that write that markup into the page, as the site's provider would have.
3. **Heuristics.** For any other page, sibling elements with the same tag and a similar
   layout are taken as the items of a list, and their values are aligned into columns by their
   position inside the item and by what they look like (e-mail, phone, price, ...). An item's
   own page is read as labelled sections plus contact values.

| Attribute | On | Meaning |
|---|---|---|
| `data-mr-item="<list>"` | each item | items of one list share the value |
| `data-mr-key="<id or path>"` | item (optional) | the item's identity across pages; default is its own link |
| `data-mr-field="<attribute>"` | field element | the attribute this element shows |
| `data-mr-type="<type>"` | field (optional) | column type (email, phone, price, ...); default is guessed from the value |
| `data-mr-profile="<key>"` | root of an item's own page | fields outside any list belong to this item |

```html
<article data-mr-item="faculty">
  <a href="/people/1"><span data-mr-field="name" data-mr-type="name">Hong Gildong</span></a>
  <p data-mr-field="phone">(02) 000-0000</p>
  <a data-mr-field="email" href="mailto:hong@example.edu">hong@example.edu</a>
</article>
```

Column types are labels for people and for matching columns across pages. The need model
does not see them.

### Session

The server keeps one session per browser tab and merges the boards of every page visited:

- an item is identified by the path of its own page, so a professor in the list and that
  professor's page are the same item;
- an attribute is identified by its column type, or by the page's label for free-text columns;
- names and photos identify an item and are not treated as something looked up.

Each look is stored as an acquisition (item, attribute); an immediate repeat on the same cell
counts once.
The acquisitions so far form a trial in the format of the training data, and the model
returns a distribution over the session's attributes. The same thing from Python:

```python
from mindreader.board.session import Session, load_model

s = Session(load_model())                          # models/m3.json
s.attrs = ["position", "lab", "phone", "email"]    # the board's columns, in display order
s.items = {f"/people/{i}": i for i in range(8)}    # eight people on the board
s.observe("/people/0", "email")
s.observe("/people/1", "email")
s.observe("/people/2", "email")
print(s.predict())  # email 0.76, position 0.11, lab 0.07, phone 0.06
```

The probability of e-mail goes 0.21 → 0.47 → 0.65 → 0.76 over the three looks.

### Server

`demo/server.py` listens on 127.0.0.1 only. All calls are JSON POST except `/health`.

| Path | Body | Returns |
|---|---|---|
| `/extract` | `{session, url, html}` | the page's boards, the attribute of each column, the state |
| `/observe` | `{session, item, attr, event, url}` | the state |
| `/state` | `{session}` | the state |
| `/reset` | `{session}` | drops the session |
| `/health` (GET) | | model name and number of sessions |

The state holds the predicted distribution, the two attributes to promote, and the recent
looks. Options: `--port`, `--model-file` (another model), `--save-dom DIR` (keep every page
the extension sends, for developing the converter; such pages can contain personal data).

### Extension

| Event | Counted as a look |
|---|---|
| click inside a cell | yes |
| copying text that starts inside a cell | yes |
| pointer resting on a cell for 1 s (moving less than 12 px) | yes; passing over a cell does not count |
| click on a promoted value in the panel | yes |
| click on an item's name or photo | logged only |

An attribute is promoted once at least one look has been recorded and the model gives it
probability ≥ 0.25:

- if the attribute is on the cards already, its cell is outlined and tinted on every card and
  the other fields are dimmed; the layout is not changed;
- if it is only on the items' own pages, those pages are fetched (3 at a time, at most 60,
  each once per tab) and the value is inserted under each item's name;
- a small panel shows what is promoted, and expanded, the model's distribution.

Switching the extension off removes what it inserted and restores the styles.

### Adding a site

1. Save a page (`--save-dom`, or the browser's save).
2. Find XPaths for the items and their fields with
   `uv run python -I scripts/board/label.py PAGE.html ITEMS_XPATH name=FIELD_XPATH ...`.
3. Add a rule to `sites.json` and the address to `matches` in `demo/extension/manifest.json`.
4. Add the page to `scripts/board/gold.json` and check it with
   `uv run python -I scripts/board/evaluate.py --oracle`.

## Model

![Plate diagram of the need model](docs/model.svg)

Boxes with a label in the corner are plates: what is inside is repeated for every site, every
trial on that site, every attribute of the board and every item.

- `A_t`: the attribute acquired at step t (observed).
- `Z_t`: the search mode at step t (latent, K = 3), for example "scan down the rows" or
  "finish the attributes opened only for some items". It follows a Markov chain with initial
  distribution `p0` and transition matrix `T`.
- `O_t(a, j)`: how often the cell of attribute a and item j has been opened so far. It is a
  deterministic function of the earlier acquisitions.
- `φ_t(a)`: 19 features of each candidate attribute, computed from `O_t` and the order of the
  earlier acquisitions (seen just before, fully opened, how recently seen, the row directly
  below or above, the first unseen row, ...).
- `A_t` is drawn from a softmax over the board's attributes, with weights that depend on the
  mode.

```
P(Z_1) = p0                      P(Z_t | Z_t-1) = T
P(A_t = a | Z_t = k, history) = softmax_a( (w + δ_k) · φ_t(a) )
```

The features use only screen position and search history, never the identity of an
attribute. One set of parameters therefore applies to any board, whether it has 4 attributes
or 25. A fitted model is about 90 numbers: `p0`, `T`, shared weights `w` and per-mode
deviations `δ_k`.

- **Learning:** MAP-EM. The E-step is forward-backward; the M-step is closed-form for `p0`
  and `T` and L-BFGS for the weights.
- **Prediction:** forward filtering, then one step ahead.

Code: `src/mindreader/infosearch/models.py`.

### Features

Each feature is computed for every candidate attribute (row) before each step, from the
earlier acquisitions of the trial only. "Last" is the attribute acquired at the previous step.

| Feature | Value for a candidate attribute |
|---|---|
| `last` | 1 if it is the last attribute |
| `complete` | 1 if its cell has been opened for every item |
| `reopened` | 1 if one of its cells has been opened more than once |
| `logcnt` | log(1 + times acquired / number of items) |
| `rec2`, `rec34`, `rec5` | 1 if it was last acquired 2, 3–4, or 5 or more steps ago |
| `next_row`, `prev_row` | 1 if it is the row directly below / above the last one |
| `near2` | 1 if it is two rows away from the last one |
| `below` | 1 if it is anywhere below the last one |
| `first_unseen_below` | 1 if it is the first row below the last one not acquired yet |
| `first_unseen_top` | 1 if it is the first row from the top not acquired yet |
| `relpos`, `top` | its position on the board (0 at the top, 1 at the bottom); 1 if it is the top row |
| `t0_relpos`, `t0_top` | the same two, non-zero only at the first step of a trial |
| `partial_multi` | 1 if it has been opened for some items but not all (boards with several items) |
| `last_partial_multi` | 1 if it is the last attribute and still open for only some items |

A mode is a set of weights on these features. In the fitted model one mode stays on the
attribute or moves to an adjacent row (large weights on `last`, `next_row`, `prev_row` and
`partial_multi`), and another continues the attribute just opened for only some items
(`last_partial_multi`) and avoids attributes that are fully open (`complete`). Modes persist:
the diagonal of `T` is 0.77, 0.94 and 0.89.

### Adaptive variant

The model above knows nothing about the site or the person. The adaptive variant
(`M3h+c+hist`, `models/adaptive.json`) adds three things and keeps the same latent structure.
Its shared parameters are still fixed at prediction time.

| Addition | What it does |
|---|---|
| Site offset | the weights on a site are `w + u_s`, with an L2 penalty (λ = 100) on `u_s`. Modes, `T` and `p0` stay shared. A site without an offset uses `w`. |
| Carry-over | a second transition matrix `B` links the mode at the end of one trial to the start of the same person's next trial, in place of a reset to `p0`. Used where the order of trials is recorded. |
| History features | nine more features (amber in the figure), below. |

The history features are log probabilities of the candidate attribute under simple counts:

| Counts from | Features | Statistics |
|---|---|---|
| the site's earlier users | 3 | transition from the last attribute, first acquisition of a trial, overall frequency |
| the person's earlier trials | 3 | the same three (zero when the person has no earlier trial) |
| the person's earlier trials, divided by 1 + their number | 3 | the same three, so the weights can learn how trust in a short history should grow |

How it was fit, on the fit split only: M3 was first run to convergence, the site offsets were
added and fit, then `B` and the history features were added with zero weights (so predictions
start unchanged) and EM was run to convergence again. For participants in the fit split the
site counts leave out their own trials, so that training sees what a new person would see.
The choices along the way (λ, the form of the history features) were made on the dev split.

On a new site nothing shared is refit. The site's offset is fit on its earlier users with
every other parameter held fixed, the site counts are taken from those users, and a person's
counts build up as they use the site (`src/mindreader/infosearch/holdout.py`). On the unseen
site in the results below, five earlier users were enough to reach 0.82 attr@2.

## Results

Metric: attr@2, the share of acquisitions whose attribute is in the model's top 2. Participants
are split by hash into fit (60%), dev (20%) and test (20%), so nobody is in two splits.
Confidence intervals are bootstrap intervals over participants. The test split and the unseen
site were each scored once.

| Setting | Per-site Markov chain | MindReader | Difference [95% CI] |
|---|---|---|---|
| Unseen users, 4 public datasets (macro) | 0.486 | 0.528 | +0.042 [+0.020, +0.063] |
| Unseen site, adaptive variant | 0.757 | 0.844 | +0.087 [+0.079, +0.095] |

- Latent modes add to the same features without a latent state: +0.037 on the datasets,
  +0.007 on the unseen site.
- On the unseen site, which has 1,116 earlier users, the same architecture trained on that
  site alone does better (0.853). Shared parameters pay off when a site has few users.
- The page → board converter finds the item list on unseen sites (list F1 0.92) but names
  only 76% of the columns correctly. The demo sites therefore use declared boards.

### Comparison with LLMs (exploratory)

Claude models were given the same prediction task through the Anthropic API
(`src/mindreader/infosearch/llm.py`, `scripts/model/llm_baseline.py`).

- **Steps.** 1,200 steps were sampled from the dev split, 300 per dataset, uniformly over
  steps with a fixed seed. Every model and condition is scored on these same steps.
- **Request.** One request per step. A fixed system prompt says that the task is to predict
  which attribute a person opens next on a board of hidden cells, and that nothing is known
  of the person's goal beyond the board's one-line description. The user message is the prompt below. The answer is constrained to a JSON
  list of attribute ids by a structured-output schema, so only the final answer is read and
  any reasoning before it is ignored.
- **Models and effort.** Haiku 5.5 and Sonnet 5.5 at reasoning effort low and high, Opus 5.5
  at low. Sampling parameters cannot be set, so answers are not deterministic: every answer
  was cached and the cached run is the one reported. Each setting was run once.
- **Scoring.** attr@1 and attr@2 from the returned ranking. If fewer than two valid ids come
  back, the unranked attributes tie and get the expected credit of a random pick, as ties do
  for the need models. Differences are paired by step, with a participant bootstrap.
- **What was not tuned.** The prompt of condition A was written before any request and never
  changed. The sections for earlier trials and other users were added after A had been run;
  they were written once, with the amounts (5 trials, 10 users) fixed in advance, and not
  revised after their results.

The conditions differ only in what the prompt contains.

| Condition | The LLM is shown |
|---|---|
| A | the board (attribute names, one line of context) and the cells opened so far in the trial |
| B | A + the person's 5 most recent earlier trials |
| C | A + one trial each of 10 other users of the site |
| D | A + both |

Earlier trials and other users' trials are taken only from boards with the same row layout
and are written as id sequences. The 10 other users are drawn once per layout from the fit
split and reused for every step; carbon boards have no earlier trials. A prompt in condition
D looks like this (shortened):

```
The person is choosing between two hotels.
Options (columns): 2 (o1, o2)
Attributes (rows), top to bottom:
a1 price
a2 location
a3 services
a4 facilities
a5 cleanliness

How 10 other people searched this same board, one line per person, cells in the order they opened them:
- o2/a1 o1/a1 o2/a4 o1/a4 o2/a5 o1/a5 o1/a3 o2/a3 o2/a2 o1/a2
- ...

The 3 most recent earlier boards of this person (same layout, other contents), oldest first:
- o1/a5 o1/a4
- ...

Cells opened so far, in order:
1. o1 / a1 price
2. o2 / a1 price
3. o1 / a4 facilities

Return the 2 attribute ids most likely to be opened next, most likely first.
```

Macro attr@2 (low / high = reasoning effort):

| Condition | Haiku 5.5 low | Haiku 5.5 high | Sonnet 5.5 low | Sonnet 5.5 high | Opus 5.5 low |
|---|---|---|---|---|---|
| A | 0.438 | 0.429 | 0.504 | 0.508 | 0.542 |
| B | 0.446 | 0.481 | 0.523 | 0.529 | not run |
| C | 0.431 | 0.500 | 0.518 | 0.523 | not run |
| D | 0.449 | 0.501 | 0.530 | 0.551 | **0.581** |

On the same steps: per-site Markov chain 0.474, MindReader 0.523 (M3, the information of
condition A), adaptive variant **0.583** (the kind of information of condition D).

- With matched information the need model is level with Opus (A: Opus − M3 +0.018
  [−0.014, +0.052]; D: Opus − adaptive −0.003 [−0.025, +0.021]) and ahead of Sonnet (its best
  setting − adaptive: −0.033 [−0.059, −0.006]) and Haiku.
- The need model is three orders of magnitude faster (table below), runs on the user's
  machine, and does not send the search history to an API.
- Limits: this is a dev sample, and the adaptive variant's design was chosen on dev, so its
  number is slightly optimistic; it has not been repeated on the test split. The LLM sees
  attribute names, which the need model does not use, but only 5 earlier trials and 10 other
  users, where the need model uses every user of the fit split.

Time for one prediction on the same 1,200 steps:

| Model | Median | 95th percentile |
|---|---|---|
| MindReader (M3) | 0.3 ms | 0.9 ms |
| MindReader, adaptive variant | 1.0 ms | 12 ms |
| Haiku 5.5, low / high | 1.1 s / 1.5–2.3 s | 1.9 s / 3.7 s |
| Sonnet 5.5, low / high | 1.6–1.8 s / 1.7–2.3 s | 4.7 s / 5.3 s |
| Opus 5.5, low | 1.8–1.9 s | 5.2 s |

The need models were timed in one Python process on an Apple M2 Pro, computing features and the
prediction from scratch at every step (the adaptive variant recomputes all of the person's
earlier trials; the site's counts are kept). LLM times are wall-clock per API call, with the
network and with 8 requests in flight; ranges are across conditions A–D, and the 95th
percentile is the slowest condition's.

In all, 21,600 requests were made for about $22. No request was refused. Five answers, all
from Sonnet at low effort in conditions C and D, ran into the output limit and were scored as
empty; one other answer was an empty list. At most 8 invalid ids came back per 1,200 answers.

Earlier in the project the proposal's original model, an HMM over a site graph, was evaluated
on Mind2Web and in a simulated overview–detail environment. It beat a Markov baseline on
next-element prediction but not a simple recency rule on interface cost, which led to the
attribute-level model above. That code is not in this repository.

## Repository

```
demo/              browser demo (provisional)
  extension/         Chrome extension (Manifest V3)
  server.py          local server the extension talks to
  e2e.py             end-to-end check in a real Chrome
src/mindreader/    library
  board/             web page → board, and the browsing session
  infosearch/        the need model, dataset loaders, adaptation to a new site
models/            fitted models (JSON)
  m3.json            the model the demo uses; needs no data from the site
  adaptive.json      the adaptive variant
scripts/
  board/             run and evaluate the converter
  model/             train and evaluate the model
tests/             unit tests on synthetic data
```

## Setup

Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

```bash
uv run pytest
```

That is enough to run the demo: the fitted models are in `models/`. Their parameters are fixed
at prediction time. Nothing is trained while the demo runs; what changes with use is the
input (the cells opened so far, and for the adaptive variant the counts from earlier trials
and earlier users).

Retraining is optional. It needs the extra readers and four public process-tracing datasets,
which are not redistributed. Download them from OSF into `data/raw/infosearch/` (the sources
are described at the top of `src/mindreader/infosearch/data.py`):

```
hotel_7a2hu/exp1_data.RData            osf.io/7a2hu
carbon_7f69z/idm2023.dta               osf.io/7f69z
tax_h3ja6/full_process.csv             osf.io/h3ja6
riskyinter_g39tf/exp{1,2,3}_data.RData osf.io/g39tf
```

```bash
uv sync --extra train
```

```bash
uv run python -I scripts/model/train.py --ks 3 --no-lodo
```

This takes about 20 minutes and writes `outputs/infosearch_dev_models.pkl`. To serve a model
you trained, pass it to the server with `--model-file`.

## Demo (provisional)

The demo is a working prototype, not a finished product. See the caveats below.

1. Start the server. It listens on `127.0.0.1:8765` only.

   ```bash
   uv run python demo/server.py
   ```

   It loads `models/m3.json`. To use another model, add `--model-file PATH`.

2. Load the extension: open `chrome://extensions`, turn on **Developer mode**, choose
   **Load unpacked** and select `demo/extension/`.
3. Open <https://cse.snu.ac.kr/ko/people/faculty> and rest the pointer on a few professors'
   e-mail addresses for a second each. The e-mail cell is highlighted on every card and the
   other fields are dimmed. The panel at the bottom right shows the model's prediction.

Caveats:

- **Three sites only.** The extension runs on cse.snu.ac.kr, musinsa.com and coupang.com.
  Their boards come from hand-written rules in `src/mindreader/board/sites.json`, which stand
  in for markup a site would provide itself (schema.org microdata or `data-mr-*` attributes).
  The rules break when a site changes its layout. Other pages fall back to the heuristic
  converter and must be added to `matches` in `demo/extension/manifest.json`.
- **Thresholds are placeholders.** The promotion threshold (0.25) and the dwell time (1 s)
  were set by hand. There has been no user study.
- **The server uses the site-general model.** The adaptive variant is evaluated offline and
  not yet wired into the demo.
- **The panel text is in Korean.**

The extension talks only to the local server. Fetching detail pages requests the site's own
pages. Session logs stay in `outputs/` on this machine.

## Other commands

| Command | Purpose |
|---|---|
| `uv run python -I scripts/model/adapt.py refine` | fit the adaptive variant (jobs are cached in `outputs/improve/`) |
| `uv run python -I scripts/model/holdout.py score --confirm` | evaluate it on an unseen site |
| `uv run python -I scripts/model/llm_baseline.py --dry-run` | LLM baseline on a sample of dev steps; `--dry-run` prints a prompt and a token estimate without calling the API |
| `uv run python -I scripts/board/convert.py PAGE.html --url URL` | convert a saved page to a board |
| `uv run python -I scripts/board/evaluate.py` | score the converter against `scripts/board/gold.json` |
| `uv run python -I demo/e2e.py --live` | drive the content script in Chrome (needs `uv sync --extra e2e`) |

Each script's docstring lists its options.

The LLM baseline needs `uv sync --extra train --extra llm` and `ANTHROPIC_API_KEY`. It calls
Claude Haiku 5.5 by default, caches every answer in `outputs/llm/`, and scores the need models
on the same steps. The LLM sees the attribute names and a one-line description of the board,
which the need model does not use. It is a comparison point only and is not part of the
method. `--history N` adds the person's N most recent earlier trials to the
prompt, `--examples K` adds one trial each of K other people on the same board, and
`--adaptive-pkl` scores the adaptive model on the same steps.
