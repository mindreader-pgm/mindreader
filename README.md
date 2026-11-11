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
- **Adaptive variant** (`scripts/model/adapt.py`, amber in the figure): statistics of the
  site's earlier users `S_s` and of the person's own earlier trials are added to the
  features. It also has a per-site offset on `w` and a transition that carries the mode from
  one trial of a person to the next; these two are not drawn.

Code: `src/mindreader/infosearch/models.py`.

## Results

Metric: attr@2, the share of acquisitions whose attribute is in the model's top 2. Each split
was scored once.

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

Training needs the extra readers and four public process-tracing datasets, which are not
redistributed. Download them from OSF into `data/raw/infosearch/` (the sources are described
at the top of `src/mindreader/infosearch/data.py`):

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

This takes about 20 minutes and writes `outputs/infosearch_dev_models.pkl`, the file the demo
server loads.

## Demo (provisional)

The demo is a working prototype, not a finished product. See the caveats below.

1. Start the server. It listens on `127.0.0.1:8765` only.

   ```bash
   uv run python demo/server.py
   ```

   To use a model file stored elsewhere, add `--models-pkl PATH`.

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
| `uv run python -I scripts/board/convert.py PAGE.html --url URL` | convert a saved page to a board |
| `uv run python -I scripts/board/evaluate.py` | score the converter against `scripts/board/gold.json` |
| `uv run python -I demo/e2e.py --live` | drive the content script in Chrome (needs `uv sync --extra e2e`) |

Each script's docstring lists its options.
