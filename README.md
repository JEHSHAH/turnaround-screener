# Turnaround screener (S&P 1500)

A web page listing S&P 1500 stocks that are in a weekly downtrend but pass a set of quality filters.
GitHub runs the screen every weekday after the US close and republishes the page.

**Page:** https://jehshah.github.io/turnaround-screener/

**Refresh now:** Actions → *Screen* → **Run workflow**. The page updates about 5–8 minutes later.

## The screen

| Test | Rule |
|---|---|
| Trend | Price below 200-week EMA, 20-week EMA below 50-week EMA |
| Size | Market cap > $1bn |
| Margin | EBITDA margin > 15% (TTM) |
| Returns | ROIC > 5% |
| Cash | Free cash flow > 0 (TTM) |
| Leverage | Debt/EBITDA 0–5x |
| Growth | Revenue YoY > 7% and above the 5-year revenue CAGR |

Data: Yahoo Finance (prices, TTM fundamentals), SEC EDGAR company facts (10-K revenue history),
Wikipedia (index constituents).

## Files

- `screener.py` – the screen
- `build_site.py` – runs it and writes `site/` (the page) and `data/` (history)
- `template.html` – the page layout
- `data/history/` – one CSV per run
- `.github/workflows/screen.yml` – schedule and manual refresh

## Optional setting

The SEC asks automated users to identify themselves. Add a repository **secret** `SEC_USER_AGENT`
(Settings → Secrets and variables → Actions → New repository secret), e.g. `Your Name you@example.com`.
A secret is masked in the public run logs; a variable would not be.

## Run locally

```
pip install -r requirements.txt
python build_site.py     # then open site/index.html
```
