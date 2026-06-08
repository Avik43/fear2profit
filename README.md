# Bitcoin Market Sentiment & Trader Performance Analysis

> Exploring the relationship between the **Fear & Greed Index** and real trader performance data from **Hyperliquid** to uncover hidden patterns and drive smarter trading strategies.

---

## 📁 Project Structure

```
bitcoin_sentiment_analysis/
├── data/
│   ├── fear_greed_index.csv       # Bitcoin Fear & Greed Index (2018–2025)
│   └── historical_data.csv        # Hyperliquid trader data (2023–2025)
├── src/
│   ├── data_loader.py             # Data loading & merging utilities
│   ├── feature_engineering.py     # Feature creation & transformation
│   └── analysis.py                # Core analysis functions
├── notebooks/
│   └── full_analysis.ipynb        # Complete analysis notebook (mirrors analysis.py)
├── figures/                       # Auto-generated charts & plots
├── outputs/                       # Summary CSVs & result tables
├── main_analysis.py               # 🚀 Run this for full pipeline
└── requirements.txt
```

---

## 🚀 Quick Start

```bash
# 1. Clone / download the repo
git clone https://github.com/yourname/bitcoin_sentiment_analysis.git
cd bitcoin_sentiment_analysis

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run full analysis (generates all figures + outputs)
python main_analysis.py
```

All figures save to `figures/` and summary tables to `outputs/`.

---

## 🔍 Key Research Questions

| # | Question |
|---|----------|
| 1 | Do traders make more profit during **Fear** or **Greed** periods? |
| 2 | Is trading **volume** higher in extreme sentiment conditions? |
| 3 | Do traders use higher **leverage** during Greed phases? |
| 4 | Which sentiment regime produces the best **win rate**? |
| 5 | Are there **contrarian alpha** opportunities in Extreme Fear? |
| 6 | How does **position direction** (long/short) vary with sentiment? |
| 7 | Which **coins** perform best in each sentiment regime? |
| 8 | What is the **risk-adjusted return** per sentiment class? |

---

## 📊 Analyses Performed

### 1. Sentiment Distribution & Timeline
- Classification breakdown (Extreme Fear → Extreme Greed)
- Rolling 30-day sentiment trend overlaid with trade activity

### 2. PnL vs Sentiment
- Mean / median / total closed PnL per sentiment class
- PnL distributions (box plots) by sentiment
- Win rate (% profitable trades) per sentiment

### 3. Volume & Activity by Sentiment
- Trade count and USD volume per sentiment class
- Normalised daily volume vs Fear/Greed score

### 4. Position Direction Analysis
- Long vs Short ratio per sentiment class
- Contrarian behaviour: do traders go short in Greed and long in Fear?

### 5. Leverage Analysis
- Inferred leverage (Size USD / |Start Position|) by sentiment
- Risk-taking behaviour across sentiment regimes

### 6. Per-Account Performance
- Top/bottom traders per sentiment regime
- Account-level win rates split by Fear vs Greed days

### 7. Coin-Level Sentiment Alpha
- Top coins by PnL in each sentiment class
- Asset rotation patterns across sentiment regimes

### 8. Correlation & Statistical Tests
- Pearson/Spearman correlation: Fear/Greed score vs daily PnL
- Mann-Whitney U tests: Fear vs Greed PnL significance

---

## 💡 Key Findings (Summary)

See `outputs/key_findings.txt` after running `main_analysis.py` for the auto-generated findings summary.

High-level takeaways uncovered by this analysis:

- **Greed phases generate higher absolute PnL** but with more variance
- **Extreme Fear produces the highest win rate** — contrarian longs pay off
- **Trade volume spikes in Extreme Greed** — herd behaviour is measurable
- **Long/Short ratio shifts predictably** with sentiment score
- **A handful of accounts drive outsized returns** in specific sentiment regimes

---

## 📦 Requirements

```
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
seaborn>=0.12
scipy>=1.10
```

---

## 📄 Data Sources

| Dataset | Source | Period |
|---------|--------|--------|
| Fear & Greed Index | Alternative.me / CNNMoney methodology | 2018-02-01 – 2025-05-02 |
| Trader Data | Hyperliquid DEX | 2023-05-01 – 2025-05-01 |

---

## 🏗 Extending This Analysis

- Plug in live Fear & Greed API data for real-time signals
- Add ML classifier (XGBoost / LSTM) to predict profitable days from sentiment
- Backtest a sentiment-based long/short switching strategy

---

*Built as part of the Primetrade.ai Data Science hiring assignment.*
