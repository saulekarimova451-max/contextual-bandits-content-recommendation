# Content Recommendation with Contextual Bandits

**Which item should a website show each visitor so they click?** This project simulates an online platform that recommends one of 9 content items to each of 20,000 visitors. It learns from clicks which item works best for which kind of visitor.

Three learning algorithms are built from scratch in NumPy and compared with a simple baseline:

- **Linear ε-Greedy:** usually shows the item it predicts is best, and sometimes a random one.
- **LinUCB:** prefers items it is still unsure about, so it learns faster.
- **Linear Thompson Sampling:** adds random noise to its guesses, more for uncertain items.
- **Classical ε-Greedy (baseline):** ignores who the visitor is.

They are tested in three situations: user tastes stay the same, tastes change suddenly, and tastes slowly drift over time.

*Coursework for GOOP 3210 Reinforcement Learning for Big Data, Astana IT University. Author: Saule Karimova, BDA-2405 (seed 240597).*

## Individual configuration

| K | D | T | SHIFT | DRIFT | EPSILON | C |
|---|---|---|---|---|---|---|
| 9 | 4 | 20,000 | 10,941 | 0.015 | 0.05 | 2.0 |

λ = 1, v = 1, 5 runs per setting.

## Repository contents

| File | Description |
|---|---|
| `RL_Assignment1_240597.ipynb` | Main notebook: data generation, environments, agents, experiments, plots and tables |
| `RL_Assignment1_Report_240597.pdf` | Report with settings, plots, results and conclusions |
| `outputs/synthetic_log_stationary_run0.csv` | Generated dataset: contexts, true click probabilities and potential outcomes (stationary environment, run 0) |
| `outputs/table1.csv` | Table 1: final reward, regret and CTR (mean ± std over 5 runs) |
| `outputs/table2.csv` | Table 2: sensitivity analysis (ε, c, v) in the sudden-shift environment |
| `outputs/regret_phases_*.csv` | Regret per visit before and after the shift |
| `figures/` | Cumulative reward, cumulative regret, running average reward, rolling CTR, sensitivity and true-vs-estimated plots |

## How to run

```bash
pip install -r requirements.txt
jupyter notebook RL_Assignment1_240597.ipynb
```

Run all cells. A full run takes about 1–2 minutes on a laptop. The notebook regenerates the dataset, the figures and the tables. All runs are seeded, so the results are reproducible.

## Main results (mean final regret, 5 runs)

| Algorithm | Stationary | Sudden shift | Gradual drift |
|---|---|---|---|
| Classical ε-Greedy | 902.4 | 3054.6 | 1911.7 |
| Linear ε-Greedy | 500.3 | 1791.2 | 1151.0 |
| LinUCB | **392.9** | **905.1** | **757.6** |
| Linear TS | 706.4 | 2128.8 | 1364.6 |

LinUCB has the lowest regret in all three environments and adapts fastest after the sudden shift. The full discussion is in the notebook and the report.
