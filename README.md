# Repricing Simulation

An agent-based model of a fee-repricing campaign in a wealth management bank,
built with [Mesa](https://github.com/projectmesa/mesa). It answers a question
private banks actually face: **if a book of clients has drifted below its target
fee schedule, how fast should you fix it?**

Raising fees earns more per client but drives some of them away. The model
quantifies that trade-off across three policies and 50 Monte Carlo replications
each.

> **Research question:** How does stretching fee increases over time, and varying
> their structural intensity, affect the cumulative churn rate and the resulting
> revenue of a wealth management bank over a six-month simulation horizon?

![Cumulative churn over the campaign](media/1_churn_over_time.png)

## Where this came from

The problem is not hypothetical. I built this simulation while working as Associate Team Lead
(AI Product Manager) on a production AI product serving wealth management, a system
that surfaced data-driven insights on client books, including exactly this kind
of pricing drift. Repricing recommendations are easy to generate and hard to act
on, because the cost of acting shows up as attrition months later and never lands
in the same report as the upside.

This model isolates that question into something self-contained and reproducible:
a synthetic client book, three policies, and an explicit answer about the shape of
the trade-off. **It uses no proprietary code, data, or client information from
that product**. Every parameter here is a plausible assumption, generated from
scratch, and documented as such.

It was subsequently developed further as a university simulation project, which
is where the Monte Carlo replication and sensitivity analysis come from.

> **A note on language:** this documentation is in English, but the project
> originated in German. Some working material and the original submitted
> research question are German, and the repository history reflects a German
> academic context. All code, comments, configuration and output are in English.

## Headline finding

**Phasing the increase captures 77% of the revenue upside for half the client
losses.** Over six months, on a book of 3,000 clients and 100 relationship
managers:

| Policy | Description | Clients lost | Churn rate | 6-month revenue | Uplift |
|---|---|---:|---:|---:|---:|
| **Baseline** | No intervention; legacy prices stand | 0 | 0.00% | €359.8M | n/a |
| **Hard** | Close the whole gap to target at once | 129.0 | 4.30% | €399.1M | **+10.92%** |
| **Phased** | Close 70% of the gap per repricing event | 66.3 | 2.21% | €390.0M | **+8.40%** |

Mean of 50 runs per policy, seed 42. Churn standard deviation is 12.0 clients
(hard) and 8.1 (phased).

Read as efficiency, the case for phasing is sharper still:

| Policy | Revenue gained | Per client lost |
|---|---:|---:|
| Hard | €39.3M | €304,630 |
| Phased | €30.2M | **€455,740** |

Phasing buys **almost 50% more revenue per client sacrificed**. Where a bank sits
on that curve is a strategic choice, not a technical one, but the curve itself is
the useful output, and it is monotone rather than flat, so the choice is real.

![Sensitivity analysis](media/4_oat_sensitivity.png)

The one-at-a-time sweep confirms the conclusion is not an artefact of the
calibration: across `gamma` from 0.5 to 1.0, churn rises from 1.17% to 4.54%
while uplift rises from 6.36% to 10.75%. Slower phasing is always the gentler
trade, and the ordering never inverts.

## Method

### The churn model

The interesting modelling choice is the churn function. A textbook logit,

$$p_0 = \frac{1}{1 + e^{-(\alpha + \beta \cdot \Delta \text{fee})}}$$

captures only a generic response to a price rise. Private banking clients are not
generic, so the model multiplies it by two client-specific terms:

$$P(\text{churn}_i) = p_0 \cdot S_i \cdot (1 - R_i^2)$$

- $S_i$ is **price sensitivity**. Two clients facing the same increase respond
  differently depending on their own means and price awareness.
- $(1 - R_i^2)$ is **relationship strength**, applied as a quadratic mitigator.
  Years of trust in an adviser absorb a lot of pricing annoyance. Squaring it
  weights strong relationships disproportionately: at $R_i = 0.9$ the churn
  probability collapses to 19% of its baseline, which reflects that clients
  forgive their relationship manager rather than reacting to a rate card.

Increases below 15 bps are damped to 30%, on the reasoning that a small
adjustment reads as administrative rather than as a price shock.

### Mechanics

- **100 relationship managers**, 30 clients each. Each RM can reprice **5 clients
  per month**, which is the campaign's binding throughput constraint.
- Each RM has their **own historical discounting style**, so underpricing is
  clustered by portfolio rather than spread evenly across the book. This is what
  makes the agent-based framing earn its keep over a closed-form model.
- RMs work **worst-first**, targeting their most underpriced clients, and leave
  clients within 5 bps of target alone.
- The **target fee schedule** is a linear interpolation from 2.5% p.a. at €3M AUM
  down to 1.0% at €30M.
- Churn is drawn once, at the moment a client is repriced.

Roughly 94% of the book (2,813 of 3,000 clients on average) is underpriced enough
to qualify, and at 5 clients per RM per month the campaign takes exactly the full
six months to work through them.

## Setup

Requires Python 3.12+ (the floor comes from Mesa 3.4). Dependencies are locked
in `uv.lock` for reproducibility.

```bash
./run.sh
```

That installs [uv](https://docs.astral.sh/uv/) if needed, syncs the locked
environment, and runs the test suite as a verification step. Or manually:

```bash
uv sync --all-groups
```

Without uv:

```bash
pip install "mesa>=3.4,<4" pandas numpy matplotlib seaborn pyyaml tqdm pytest
```

## Running it

Reproduce everything in this README, about 20 seconds of compute:

```bash
uv run run_simulation.py --oat-sweep
uv run visualize_results.py
```

Results land in `outputs/data/`, figures in `outputs/figures/`.

Individual policies and parameter overrides:

```bash
uv run run_simulation.py --policy phased --gamma 0.7 --runs 50 --seed 42
```

| Command | What it does |
|---|---|
| `uv run run_simulation.py` | All three policies, 50 runs each |
| `uv run run_simulation.py --policy hard` | A single arm |
| `uv run run_simulation.py --oat-sweep` | Adds the sensitivity sweep |
| `uv run run_simulation.py --calibrate-alpha` | Bisects the churn intercept onto a 1–3% band before running |
| `uv run visualize_results.py` | Regenerates all four figures |
| `uv run pytest` | 37 tests |
| `uv run --with jupyterlab jupyter lab analysis.ipynb` | Interactive walkthrough |

Every default lives in [`config.yaml`](config.yaml) and every one of them can be
overridden by a flag (`uv run run_simulation.py --help`). Structural modelling
assumptions that are not meant to be swept, namely the fee schedule and the
client attribute distributions, are named constants in `utils.py` and `model.py`.

## Reproducibility

Runs are deterministic: replication `i` uses `seed + i`, so the default 50-run
experiment covers seeds 42–91. Two runs of the full experiment with the same seed
produce byte-identical CSVs, which is asserted in the test suite and was verified
against the committed artefacts.

The calibration flag is worth calling out. The shipped default `alpha = -4.0`
produces about 4.3% churn under hard repricing. `--calibrate-alpha` bisects onto a
more conservative 1–3% band, landing near `-6.3`. The headline table above uses
the shipped default; the sensitivity panel shows the conclusion survives either
choice.

## Layout

```text
├── config.py               Loads config.yaml into a frozen dataclass
├── config.yaml             Every run parameter, overridable by CLI flag
├── agents.py               CustomerAgent and RMAgent
├── model.py                RepricingModel, the scheduler and reporters
├── utils.py                Fee schedule and the churn probability function
├── run_simulation.py       Experiment runner, calibration and OAT sweep
├── visualize_results.py    Plotting helpers, importable by the notebook
├── analysis.ipynb          Interactive walkthrough
├── tests/                  37 tests across the fee curve, model and config
├── media/                  Figures committed for this README
└── results/                Committed output of the reference 50-run experiment
```

## Limitations

Worth being explicit about what this model does not do:

- **Churn is drawn once per client**, at the moment of repricing. There is no
  delayed reaction and no slow bleed in later months, so cumulative churn is
  probably understated for the hard policy.
- **No competitive response.** Clients leave to an unmodelled outside option at a
  fixed rate; a rival cutting fees would not change the results here.
- **No AUM growth or market returns.** The book only shrinks, which makes the
  revenue figures a clean policy comparison rather than a forecast.
- **Parameters are plausible, not estimated.** The fee schedule and churn
  coefficients are calibrated to a realistic range rather than fitted to a real
  book, so the ranking of the policies is the finding, not the absolute euros.

## Licence

[MIT](LICENSE).
