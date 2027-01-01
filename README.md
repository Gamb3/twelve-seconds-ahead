<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/card-dark.svg">
  <img alt="Twelve Seconds Ahead: what an order book gives away about the next move in price. Beside the title, a Bitcoin price path and the model's forecast from its last point." src="docs/card-light.svg" width="100%">
</picture>
</p>

An order book lists everyone waiting to buy or sell, and at what price. This project asks how much it reveals about where the price goes next, and for how long that knowledge lasts.

We rebuilt two neural networks from published papers, found out why they work, improved them, and tested them on Finnish stocks, Bitcoin and Solana:

- **DeepLOB** ([Zhang et al., 2018](https://arxiv.org/abs/1808.03668)): convolutions, an Inception block and an LSTM.
- **Spectral LSTM, "sLSTM"** ([Peri et al., 2025](https://arxiv.org/abs/2612.01811)): an LSTM whose gates have a hidden layer.

The code is our own and is not affiliated with the authors. This is a research project, not trading advice.

## What we found

1. **The forecast lasts about twelve seconds.** On Bitcoin, nearly all of what the model knows about direction plays out in the first 12 seconds. After five minutes we found nothing left. [More](#how-far-ahead-can-it-see)
2. **The standard benchmark mostly describes the past.** On FI-2010's published labels, a simple formula on past prices beats every network from the two papers. [More](#the-benchmark-describes-the-past)
3. **The spectral part isn't what helps.** What helps is a hidden layer in the LSTM's gates, and an ordinary one does as well. [More](#why-the-slstm-works)
4. **High confidence can mean "a big move", not "this way".** As the model gets surer of a direction at 12.5 seconds, it is right more often, and the price also moves the other way more often. [More](#what-confidence-means)
5. **Inputs matter as much as the network.** Measuring prices from the mid-price raised DeepLOB's F1 from 39.6 to 43.7, level with our improved sLSTM. [More](#improvements)
6. **Both papers reproduce.** On the sLSTM paper's own measure, our models score within 2 points of it, with one exception. [More](#reproduction)

## See it live

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/live-dark.png">
  <img alt="The live page, with the Bitcoin price, the forecast, the simulated trades and the model's internals" src="docs/live-light.png" width="100%">
</picture>

The page shows the Bitcoin price with the model's live forecast, how it makes up its mind, and a history of simulated 12.5-second trades. It only reads public market data and never places orders.

**The simulated trades don't include trading costs**, so their gains don't show a profitable strategy.

The trained models are included, so there is nothing to train and no data to download. You need Python 3.12 and about a minute for the first forecast:

```
git clone https://github.com/Gamb3/twelve-seconds-ahead
cd twelve-seconds-ahead
pip install torch numpy orjson websockets
pip install --no-deps -e .
python -m lob.live
```

A graphics card isn't needed. The cut-off for opening a simulated trade was chosen partly by looking at the first round's test days, so only its live results are a fair test of it.

## Results

All scores are on test days that were scored after the choices had been made on validation days. F1 is the average over the three classes: up, little change and down. MCC is 0 for guessing and 100 for perfect. Square brackets are 95% intervals. They resample days or hours but not training runs, so they are somewhat too narrow.

On FI-2010, k is the number of events ahead. On Bitcoin, we predict 2.5, 12.5 and 25 seconds ahead.

### How far ahead can it see?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/longer-dark.svg">
  <img alt="Correlation between the model's lean and the price move. Latest reading: 0.108 in the first 12 seconds, 0.010 from 13 seconds to 1 minute, 0.003 from 1 to 5 minutes, 0 after that. Average of recent readings: 0.068, 0.014, 0.005 and 0." src="docs/longer-light.svg" width="100%">
</picture>

*Rank correlation between the 12.5-second model's lean and the price move in four later stretches of time, on 75 days the model never saw. The lean is the chance of up minus the chance of down. Thin lines are 95% intervals. Averages have a half-life of 10 seconds.*

- **The lean fades fast.** Its correlation with itself is 0.63 after one second, 0.14 after ten and 0.06 after a minute.
- **Averaging recent readings finds a slower signal, but a faint one.** It does a little better than the latest reading after the first 13 seconds, and clearly worse before.
- **Solana fades too.** There we trained networks directly on longer horizons. When the price moved, the sLSTM picked the right side 56.4% of the time at 25 seconds, 54.1% at 1 minute, 51.5% at 5 minutes and 50.9% at 15 minutes. Guessing gives about 50%.

### The benchmark describes the past

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/labels-dark.svg">
  <img alt="F1 scores at k = 10, 50 and 100. Published labels: formula 80, 82, 88; DeepLOB 71, 77, 78; our final model 81, 88, 93. Labels that cover only the future: formula 28, 46, 48; DeepLOB 28, 44, 47; our final model 34, 50, 49." src="docs/labels-light.svg" width="100%">
</picture>

FI-2010 is the usual benchmark for these networks. The label of a row mostly describes the move that led up to it, which the input already shows. A simple formula on past prices, with only a threshold to fit, therefore scores 80 to 88.

Moving the labels forward removes the past part (`future_labels` in [fi2010.py](src/lob/data/fi2010.py)), and every score drops sharply. All FI-2010 results below use these future labels, except the reproduction.

### Why the sLSTM works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/gates-dark.svg">
  <img alt="F1 of five LSTM variants. At k = 100, the three without a hidden layer in the gates score 35.4 to 36.9, an ordinary hidden layer 44.3 and the spectral one 44.6. At k = 50 the gap is smaller, and at k = 10 there is none." src="docs/gates-light.svg" width="100%">
</picture>

*F1, mean of 3 runs. Both variants with a hidden layer also have LayerNorm.*

At k = 50 and 100, an ordinary hidden layer comes within 0.3 points of the spectral one. Size alone doesn't explain it: an LSTM as large as the sLSTM gains about one point at most.

### What confidence means

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/confidence-dark.svg">
  <img alt="What happened after calls of up or down at 12.5 seconds. Confidence below 40%: right 37%, little change 31%, the other way 32%. Above 50%: right 51%, little change 8%, the other way 42%." src="docs/confidence-light.svg" width="100%">
</picture>

*Calls of up or down on Bitcoin, 12.5 seconds ahead, 17–20 December 2026. Only 0.7% of these calls are above 50%.*

When the model is surest, "little change" almost disappears, but wrong-way moves grow from 32% to 42%. The gap between the chances of up and down is a better guide to direction, and the live page uses it for its simulated trades.

Confidence is still a good guide to being right overall:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/coverage-dark.svg">
  <img alt="Accuracy against the share of cases answered, surest first. All lines fall as more cases are answered. On Bitcoin at 2.5 seconds, accuracy falls from 89% for the surest 1% to 53% for all cases." src="docs/coverage-light.svg" width="100%">
</picture>

*At 2.5 seconds on Bitcoin, the surest 10% of predictions are right 75% of the time, against 53% for all of them. Many of the surest predictions are "little change". Always giving the most common answer is right 71%, 47% and 35% of the time on FI-2010, and 35 to 36% on Bitcoin. Left: final FI-2010 model. Right: sLSTM with executed trades, 60 training days.*

### Improvements

On FI-2010, mean over the three horizons:

| Model | F1 | MCC |
|---|---|---|
| DeepLOB, original inputs | 39.6 | 13.9 |
| sLSTM, original inputs | 40.8 | 17.0 |
| sLSTM, prices relative to the mid-price | 43.0 | 19.7 |
| sLSTM, the same plus order flow | 43.7 | 20.6 |
| **Final model: average of 3 of those** | **44.1** | **21.5** |
| BiNCTABL (a modern reference), average of 3 | 42.5 | 18.5 |

- DeepLOB gained as much as the sLSTM: mid-price inputs alone took it from 39.6 to 43.7.
- The final model beats BiNCTABL by 1.6 F1 points [0.6, 3.0] on average, but not at k = 100 (−0.4 [−1.4, 0.1]).
- A hybrid, DeepLOB's convolutions feeding the spectral LSTM, scored higher on these test days (44.9). Its lead on validation wasn't clear, so we did not pick it, and on Bitcoin the lead disappeared.
- Predicting several horizons with one model was no worse and is cheaper. Temperature scaling didn't help.

### Bitcoin

Bybit's BTCUSDT perpetual, sampled every 250 ms, with averages of 5 runs. The first round used 14 training days and was tested on 17–20 December 2026:

| Model | Mean F1 | Mean MCC |
|---|---|---|
| Formula on past prices | 34.7 | 8.3 |
| Logistic regression | 30.1 | 8.3 |
| BiNCTABL with order flow | 40.5 | 14.9 |
| Hybrid with order flow | 41.5 | 17.0 |
| DeepLOB with order flow | 41.7 | 17.1 |
| **sLSTM with order flow** | **42.1** | **17.3** |

The second round added executed trades from Bybit and Binance and more days, and was tested on 25–31 December 2026:

| sLSTM inputs | MCC at 2.5 s | 12.5 s | 25 s | Mean |
|---|---|---|---|---|
| Order book, 60 days | 28.9 | 11.8 | 9.1 | 16.6 |
| Order book and trades, 14 days | 29.3 | 12.1 | 9.4 | 16.9 |
| Order book and trades, 60 days | 29.7 | 12.4 | 9.6 | 17.2 |
| The last one averaged with gradient-boosted trees | 29.8 | 12.6 | 9.8 | 17.4 |

Leaving out the crash of 3–5 December from training made no difference.

### Reproduction

On FI-2010's published labels, accuracy (%) when the model is more than 60% confident. Mean of 3 runs, with the sLSTM paper's figure in brackets:

| Model | k = 10 | k = 50 | k = 100 |
|---|---|---|---|
| LSTM | 85.1 (85.3) | 78.1 (78.8) | 72.7 (72.6) |
| sLSTM | 86.6 (86.5) | 82.3 (82.4) | 78.6 (78.5) |
| sLSTM, 2 layers | 87.7 (87.7) | 83.9 (83.6) | 81.8 (81.4) |
| DeepLOB | 84.1 (87.4) | 85.7 (85.1) | 84.6 (84.7) |

The exception is DeepLOB at k = 10, where one of three runs never learned.

## Limits

- **Few days:** FI-2010 has 15 stock-days of test data and only 5 for validation. The main Bitcoin tests cover 4 and 7 days in December 2026, all in one market.
- **Reused test data:** the FI-2010 test days had been seen in earlier phases before the final model was scored. Some of the 75 days in the twelve-second test had been used to score forecasts up to 25 seconds ahead, and most of them come before the model's training days.
- **BiNCTABL wasn't tuned:** it uses its published design with our training settings.

## Run the research yourself

<details>
<summary>Setup, data, training and evaluation</summary>

### Setup

The project uses Python 3.12 and [uv](https://docs.astral.sh/uv/). The lock file targets Windows with an AMD RX 6900 XT:

```
uv sync
uv run python scripts/check_gpu.py
uv run pytest -n 6
```

On Linux with an NVIDIA card, install PyTorch and the other packages in [pyproject.toml](pyproject.toml) yourself, then run `pip install --no-deps -e .`. Most of our training ran that way, on RTX A6000 cards.

Some tests are skipped without an NVIDIA GPU or the FI-2010 data. Three others compare our models with the authors' code, which has no licence and so is not included. To run them, set `LOB_REFERENCE_DIR` to a folder that holds it.

Run everything from the project folder, with the environment active. Data goes to `data/` and results to `results/`. Neither is in the repository, except for the files of the live page. Finished downloads and training runs are skipped and interrupted ones resume, so you can rerun any of these commands, except `final_test.py`, which refuses to score the same test twice.

### 1. Data

```
python scripts/download.py fi2010                # 56 MB
python -m lob.data.fi2010
python scripts/download.py BTC60                 # about 17 GB, covers both Bitcoin rounds
python -m lob.data.bybit BTC60 8                 # 8 processes
python scripts/download.py BTC60 --trades        # about 10 GB
python -m lob.data.trades BTC60 8
python scripts/download.py BTC_OLDER             # about 11 GB, only for how far ahead it sees
python -m lob.data.bybit BTC_OLDER 8
python scripts/download.py SOLUSDT               # about 5 GB
python -m lob.data.bybit SOLUSDT 8
```

### 2. Training

```
python scripts/sweep.py configs/phase2.yaml
```

Each config runs one sweep and explains its purpose at the top. Add `--workers 1` to train one model at a time, because the defaults are meant for a 48 GB card. Add `--limit 60 --max-epochs 1` for a quick trial.

| Config | Question |
|---|---|
| `phase2` | Do the papers reproduce? |
| `phase3`, `phase3b` | Why does the sLSTM work? Do lower learning rates help? |
| `phase4a` to `phase4d` | Inputs, order flow and hybrid, several horizons, ordinary gates |
| `phase4r` | The final model on the published labels |
| `phase5`, `phase5b` | Bitcoin, and Bitcoin without the crash days |
| `phase5c` | Solana, up to 15 minutes ahead |
| `phase5d` | More days and executed trades |

### 3. Test scores, tables and charts

```
python scripts/run_baselines.py
python scripts/tables.py phase2
python scripts/evaluate/phase3.py

python scripts/final_test.py phase4 phase4a/slstm_raw phase4a/slstm_mid phase4a/binctabl phase4a/deeplob phase4b/slstm_flow phase4b/deeplob_mid phase4b/hybrid_flow phase4c/slstm_multi phase4d/mlpgate_flow phase4r/slstm_flow phase4r/binctabl phase4r/deeplob
python scripts/evaluate/phase4.py
```

For Bitcoin and Solana, run each evaluation with `val` first and then with `test`:

```
python scripts/final_test.py phase5 phase5/slstm_flow phase5/hybrid_flow phase5/deeplob_mid phase5/deeplob_flow phase5/binctabl phase5/binctabl_flow
python scripts/evaluate/phase5_baselines.py val      # then test
python scripts/evaluate/phase5_compare.py val        # then test
python scripts/evaluate/phase5_confidence.py
python scripts/evaluate/phase5b.py                   # validation days only

python scripts/final_test.py phase5c phase5c/slstm phase5c/slstm_long phase5c/deeplob phase5c/deeplob_long phase5c/deeplob_bp
python scripts/evaluate/phase5c.py base val          # then base test
python scripts/evaluate/phase5c.py val               # then test

python scripts/final_test.py phase5d phase5d/trades60 phase5d/book60 phase5d/trades14
python scripts/evaluate/phase5d.py trees val         # then trees test
python scripts/evaluate/phase5d.py val               # then test

python scripts/evaluate/longer.py                    # how far ahead it sees
python scripts/evaluate/figures.py                   # the title card and all charts
```

</details>

## Code

| Path | Contents |
|---|---|
| [src/lob/data/](src/lob/data/) | FI-2010, Bybit order books, executed trades, windows and labels |
| [src/lob/models/](src/lob/models/) | The networks, their input transforms and the simple baselines |
| [src/lob/train.py](src/lob/train.py) | Training one model, resumable |
| [src/lob/live/](src/lob/live/) | The live page |
| [scripts/](scripts/) | Downloads, sweeps, test scoring, tables and charts |
| [configs/](configs/) | One file per sweep |

## Licence

[MIT](LICENSE). It covers our code and trained models. The papers and market data belong to their owners.
