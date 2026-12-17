"""
Turnaround screener engine (US, S&P 1500 universe).

Pipeline (cheapest filter first, so the slow per-company calls only run on survivors):
  1. Universe      S&P 500 + 400 + 600 constituents (Wikipedia tables)
  2. Technicals    weekly closes (Yahoo) -> price < 200W EMA and 20W EMA < 50W EMA
  3. Fundamentals  Yahoo quote summary -> mkt cap, EBITDA margin, ROIC, Debt/EBITDA, revenue YoY
  4. Cash flow     Yahoo trailing-12m cash flow -> FCF > 0
  5. Growth        SEC EDGAR company facts (10-K revenue) -> 5-year revenue CAGR; YoY must beat it
"""

from __future__ import annotations

import io
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ---------------------------------------------------------------- settings
CRITERIA = {
    "min_mcap": 1e9,            # market cap > $1bn
    "min_ebitda_margin": 0.15,  # EBITDA margin > 15%
    "min_roic": 0.05,           # ROIC > 5%
    "max_debt_ebitda": 5.0,     # Debt/EBITDA between 0x and 5x
    "min_rev_yoy": 0.07,        # revenue growth YoY > 7%
}
TAX_RATE = 0.21                 # statutory US rate used for NOPAT in ROIC
MIN_WEEKS = 200                 # need at least 200 weekly bars for a meaningful 200W EMA
PRICE_HISTORY = "15y"

WEB_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
          "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")
SEC_UA = (os.environ.get("SEC_USER_AGENT")
          or "TurnaroundScreener JEHSHAH@users.noreply.github.com")

WIKI = {
    "S&P 500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
    "S&P 400": "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
    "S&P 600": "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies",
}
SP500_FALLBACK = ("https://raw.githubusercontent.com/datasets/"
                  "s-and-p-500-companies/main/data/constituents.csv")

REV_TAGS = [
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
    "SalesRevenueServicesNet",
    "RevenuesNetOfInterestExpense",
]


def _num(x):
    """Float or None (handles None, NaN, strings, 'Infinity')."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# ---------------------------------------------------------------- 1. universe
def get_universe(log=print) -> pd.DataFrame:
    rows = []
    for idx, url in WIKI.items():
        try:
            html = requests.get(url, headers={"User-Agent": WEB_UA}, timeout=30).text
            tables = pd.read_html(io.StringIO(html))
            t = next(t for t in tables if "Symbol" in t.columns and len(t) > 100)
            name_col = next(c for c in ("Security", "Company", "Name") if c in t.columns)
            sector_col = "GICS Sector" if "GICS Sector" in t.columns else None
            for _, r in t.iterrows():
                sym = str(r["Symbol"]).strip().upper().replace(".", "-")
                if not sym or sym == "NAN":
                    continue
                rows.append({"ticker": sym, "name": str(r[name_col]),
                             "gics_sector": str(r[sector_col]) if sector_col else "",
                             "index": idx})
            log(f"{idx}: {len(t)} constituents")
        except Exception as e:  # keep going with whatever indices loaded
            log(f"{idx}: could not load ({e.__class__.__name__})")
    if not any(r["index"] == "S&P 500" for r in rows):
        try:
            t = pd.read_csv(io.StringIO(requests.get(SP500_FALLBACK, timeout=30).text))
            for _, r in t.iterrows():
                rows.append({"ticker": str(r["Symbol"]).upper().replace(".", "-"),
                             "name": str(r.get("Security", r.get("Name", ""))),
                             "gics_sector": str(r.get("GICS Sector", "")), "index": "S&P 500"})
            log("S&P 500: loaded from fallback list")
        except Exception as e:
            log(f"S&P 500 fallback failed ({e.__class__.__name__})")
    u = pd.DataFrame(rows)
    if u.empty:
        raise RuntimeError("Could not load any index constituents.")
    return u.drop_duplicates("ticker").reset_index(drop=True)


# ---------------------------------------------------------------- 2. technicals
def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()


def technicals_for(close: pd.Series, low: pd.Series | None) -> dict | None:
    """Weekly technical state for one ticker. Returns None if history is too short."""
    close = close.dropna()
    if len(close) < MIN_WEEKS:
        return None
    e20, e50, e200 = _ema(close, 20), _ema(close, 50), _ema(close, 200)
    price = float(close.iloc[-1])
    in_setup = (close < e200) & (e20 < e50)
    # consecutive weeks (ending now) in the setup
    weeks = 0
    for v in in_setup.iloc[::-1]:
        if not v:
            break
        weeks += 1
    lows = (low.dropna() if low is not None else close).iloc[-52:]
    low52 = float(lows.min()) if len(lows) else float("nan")
    slope20 = float(e20.iloc[-1] - e20.iloc[-2])
    gap = float(e20.iloc[-1] / e50.iloc[-1] - 1)
    return {
        "price": price,
        "ema20": float(e20.iloc[-1]), "ema50": float(e50.iloc[-1]), "ema200": float(e200.iloc[-1]),
        "vs_200w": price / float(e200.iloc[-1]) - 1,
        "gap_20_50": gap,
        "ema20_rising": slope20 > 0,
        "above_52w_low": price / low52 - 1 if low52 and low52 > 0 else None,
        "weeks_in_setup": weeks,
        "setup": bool(in_setup.iloc[-1]),
        "last_bar": close.index[-1].date().isoformat(),
    }


def signal_label(t: dict) -> str:
    if t["gap_20_50"] > -0.02 and t["ema20_rising"]:
        return "Near 20/50 cross"
    if t["ema20_rising"]:
        return "20W EMA turning up"
    return "Downtrend"


def download_weekly(tickers: list[str], log=print, chunk=100) -> dict[str, dict]:
    out = {}
    for i in range(0, len(tickers), chunk):
        part = tickers[i:i + chunk]
        for attempt in range(3):
            try:
                d = yf.download(part, period=PRICE_HISTORY, interval="1wk", auto_adjust=True,
                                progress=False, threads=True, group_by="column")
                break
            except Exception as e:
                log(f"price download retry ({e.__class__.__name__})")
                time.sleep(5 * (attempt + 1))
        else:
            continue
        if d is None or d.empty:
            continue
        close = d["Close"] if isinstance(d.columns, pd.MultiIndex) else d[["Close"]].rename(columns={"Close": part[0]})
        low = d["Low"] if isinstance(d.columns, pd.MultiIndex) else d[["Low"]].rename(columns={"Low": part[0]})
        for t in part:
            if t in close.columns:
                res = technicals_for(close[t], low[t] if t in low.columns else None)
                if res:
                    out[t] = res
        log(f"Prices: {min(i + chunk, len(tickers))}/{len(tickers)} tickers")
    return out


def market_regime() -> dict:
    """SPY vs its 40-week SMA (backtest found setups work best right after SPY reclaims it)."""
    try:
        d = yf.download("SPY", period="3y", interval="1wk", auto_adjust=True, progress=False)
        c = (d["Close"]["SPY"] if isinstance(d.columns, pd.MultiIndex) else d["Close"]).dropna()
        sma = c.rolling(40).mean()
        above = c > sma
        weeks_since = None
        if bool(above.iloc[-1]):
            weeks_since = 0
            for v in above.iloc[::-1]:
                if not v:
                    break
                weeks_since += 1
        return {"spy": float(c.iloc[-1]), "sma40": float(sma.iloc[-1]),
                "above": bool(above.iloc[-1]), "weeks_above": weeks_since}
    except Exception:
        return {}


# ---------------------------------------------------------------- 3. fundamentals
def _info(ticker: str) -> dict:
    for attempt in range(3):
        try:
            i = yf.Ticker(ticker).info
            if i and (i.get("marketCap") or i.get("quoteType")):
                return i
        except Exception:
            pass
        time.sleep(1.5 * (attempt + 1))
    return {}


def fundamentals_from_info(i: dict) -> dict:
    rev = _num(i.get("totalRevenue"))
    ebitda = _num(i.get("ebitda"))
    margin = _num(i.get("ebitdaMargins"))
    if margin is None and ebitda is not None and rev:
        margin = ebitda / rev
    debt = _num(i.get("totalDebt")) or 0.0
    cash = _num(i.get("totalCash")) or 0.0
    op_m = _num(i.get("operatingMargins"))
    bvps, shares = _num(i.get("bookValue")), _num(i.get("sharesOutstanding"))
    equity = bvps * shares if bvps is not None and shares else None

    roic, roic_note = None, ""
    if op_m is not None and rev and equity is not None:
        nopat = op_m * rev * (1 - TAX_RATE)
        ic = debt + equity - cash
        if ic > 0:
            roic = nopat / ic
        elif nopat > 0:
            roic, roic_note = float("inf"), "n/m (negative invested capital)"

    d_e = debt / ebitda if ebitda and ebitda > 0 else None
    price = _num(i.get("currentPrice")) or _num(i.get("regularMarketPrice"))
    target = _num(i.get("targetMeanPrice"))
    return {
        "long_name": i.get("longName") or i.get("shortName"),
        "sector": i.get("sector"),
        "industry": i.get("industry"),
        "quote_type": i.get("quoteType"),
        "mcap": _num(i.get("marketCap")),
        "revenue_ttm": rev,
        "ebitda_ttm": ebitda,
        "ebitda_margin": margin,
        "roic": roic, "roic_note": roic_note,
        "debt": debt, "cash": cash,
        "debt_ebitda": d_e,
        "net_debt_ebitda": (debt - cash) / ebitda if ebitda and ebitda > 0 else None,
        "rev_yoy": _num(i.get("revenueGrowth")),
        "quote_price": price,
        "fwd_pe": _num(i.get("forwardPE")),
        "ev_ebitda": _num(i.get("enterpriseToEbitda")),
        "target_mean": target,
        "n_analysts": i.get("numberOfAnalystOpinions"),
        "target_upside": (target / price - 1) if target and price else None,
        "fcf_levered_info": _num(i.get("freeCashflow")),
        "ocf_ttm_info": _num(i.get("operatingCashflow")),
    }


def ttm_fcf(ticker: str) -> tuple[float | None, str]:
    """Trailing-12m FCF = operating cash flow - capex (Yahoo); falls back to OCF + capex rows."""
    for attempt in range(2):
        try:
            cf = yf.Ticker(ticker).ttm_cashflow
            if cf is not None and not cf.empty:
                col = cf.columns[0]
                if "Free Cash Flow" in cf.index and pd.notna(cf.loc["Free Cash Flow", col]):
                    return float(cf.loc["Free Cash Flow", col]), "TTM OCF - capex"
                if "Operating Cash Flow" in cf.index:
                    ocf = float(cf.loc["Operating Cash Flow", col])
                    capex = float(cf.loc["Capital Expenditure", col]) if "Capital Expenditure" in cf.index else 0.0
                    return ocf + capex, "TTM OCF - capex"
        except Exception:
            time.sleep(1.5)
    return None, ""


# ---------------------------------------------------------------- 4. SEC 5-year revenue CAGR
class SEC:
    def __init__(self, log=print):
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": SEC_UA, "Accept-Encoding": "gzip, deflate"})
        self.log = log
        self.cik = {}
        self.last = 0.0
        self.ok = 0
        self.fail = 0
        try:
            j = self._get("https://www.sec.gov/files/company_tickers.json").json()
            self.cik = {v["ticker"].upper().replace(".", "-"): int(v["cik_str"]) for v in j.values()}
        except Exception as e:
            code = getattr(getattr(e, "response", None), "status_code", "")
            log(f"SEC ticker map unavailable ({e.__class__.__name__} {code}, UA '{SEC_UA}'); "
                "using Yahoo 3y CAGR fallback")

    def _get(self, url):
        wait = 0.12 - (time.time() - self.last)  # stay under 10 requests/second
        if wait > 0:
            time.sleep(wait)
        self.last = time.time()
        r = self.s.get(url, timeout=30)
        r.raise_for_status()
        return r

    def annual_revenue(self, ticker: str) -> pd.Series | None:
        cik = self.cik.get(ticker.upper())
        if not cik:
            return None
        try:
            facts = self._get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json").json()
        except Exception:
            self.fail += 1
            return None
        self.ok += 1
        return annual_revenue_from_facts(facts)


def annual_revenue_from_facts(facts: dict) -> pd.Series | None:
    gaap = facts.get("facts", {}).get("us-gaap", {})
    merged: dict[str, float] = {}
    for tag in REV_TAGS:
        latest: dict[str, tuple[str, float]] = {}
        for f in gaap.get(tag, {}).get("units", {}).get("USD", []):
            if f.get("form") not in ("10-K", "10-K/A", "10-KT"):
                continue
            s, e, v = f.get("start"), f.get("end"), _num(f.get("val"))
            if not s or not e or v is None:
                continue
            days = (date.fromisoformat(e) - date.fromisoformat(s)).days
            if not 350 <= days <= 380:
                continue
            filed = f.get("filed", "")
            if e not in latest or filed > latest[e][0]:   # latest filing wins (restatements)
                latest[e] = (filed, v)
        for e, (_, v) in latest.items():
            merged[e] = max(merged.get(e, 0.0), v)          # widest revenue line across tags
    if not merged:
        return None
    s = pd.Series(merged)
    s.index = pd.to_datetime(s.index)
    return s.sort_index()


def cagr_from_series(s: pd.Series | None, years: int = 5, max_age_days: int = 550):
    """CAGR from the latest fiscal year back `years` years. Returns (cagr, label) or (None, reason)."""
    if s is None or len(s) < 2:
        return None, "no data"
    end = s.index[-1]
    if (pd.Timestamp.today() - end).days > max_age_days:
        return None, "stale filings"
    target = end - pd.DateOffset(years=years)
    diffs = abs((s.index - target).days)
    j = int(np.argmin(diffs))
    if diffs[j] > 45:
        return None, f"<{years}y history"
    v0, v1 = float(s.iloc[j]), float(s.iloc[-1])
    if v0 <= 0 or v1 <= 0:
        return None, "non-positive revenue"
    return (v1 / v0) ** (1 / years) - 1, f"FY{s.index[j].year}-FY{end.year} (10-K)"


def yahoo_cagr(ticker: str):
    """Fallback: CAGR over the annual periods Yahoo provides (usually 3 years)."""
    try:
        inc = yf.Ticker(ticker).income_stmt
        row = next(r for r in ("Total Revenue", "Operating Revenue") if r in inc.index)
        s = inc.loc[row].dropna().sort_index()
        s = s[s > 0]
        if len(s) < 3:
            return None, "no data"
        yrs = (s.index[-1] - s.index[0]).days / 365.25
        return (float(s.iloc[-1]) / float(s.iloc[0])) ** (1 / yrs) - 1, f"{round(yrs)}y Yahoo fallback"
    except Exception:
        return None, "no data"


# ---------------------------------------------------------------- tests per criterion
def evaluate(f: dict) -> dict[str, tuple[bool | None, str]]:
    """Each criterion -> (passed, display). passed None = data missing (counts as fail)."""
    c = CRITERIA
    pct = lambda v: "n/a" if v is None else ("n/m" if v == float("inf") else f"{v * 100:.1f}%")
    res = {}
    m = f.get("mcap")
    res["Mkt cap >$1bn"] = (None if m is None else m > c["min_mcap"], "n/a" if m is None else f"${m / 1e9:.1f}bn")
    v = f.get("ebitda_margin")
    res["EBITDA margin >15%"] = (None if v is None else v > c["min_ebitda_margin"], pct(v))
    v = f.get("roic")
    res["ROIC >5%"] = (None if v is None else v > c["min_roic"], pct(v))
    v = f.get("debt_ebitda")
    res["Debt/EBITDA 0-5x"] = (None if v is None else 0 <= v <= c["max_debt_ebitda"],
                               "n/a (EBITDA<=0)" if v is None else f"{v:.1f}x")
    v = f.get("rev_yoy")
    res["Rev YoY >7%"] = (None if v is None else v > c["min_rev_yoy"], pct(v))
    if "fcf" in f:
        v = f.get("fcf")
        res["FCF >0"] = (None if v is None else v > 0, "n/a" if v is None else f"${v / 1e6:,.0f}m")
    if "cagr5" in f:
        y, g = f.get("rev_yoy"), f.get("cagr5")
        res["YoY > 5y CAGR"] = (None if y is None or g is None else y > g, pct(g))
    return res


# ---------------------------------------------------------------- full run
def run_screen(log=print, progress=lambda p, s: None) -> dict:
    t0 = time.time()
    progress(0.02, "Loading S&P 1500 constituents")
    uni = get_universe(log)
    tickers = uni["ticker"].tolist()
    meta = uni.set_index("ticker").to_dict("index")

    progress(0.05, f"Downloading weekly prices for {len(tickers)} stocks")
    tech = download_weekly(tickers, log=lambda m: (log(m), progress(0.05 + 0.40 * _frac(m), m)))
    regime = market_regime()
    setup = [t for t, v in tech.items() if v["setup"]]
    log(f"Technical setup: {len(setup)} of {len(tech)} with enough history")

    progress(0.45, f"Fundamentals for {len(setup)} stocks in the technical setup")
    fund = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for n, (t, info) in enumerate(zip(setup, ex.map(_info, setup)), 1):
            fund[t] = fundamentals_from_info(info)
            if n % 25 == 0:
                progress(0.45 + 0.30 * n / max(len(setup), 1), f"Fundamentals {n}/{len(setup)}")

    def fails(t):
        return [k for k, (ok, _) in evaluate(fund[t]).items() if not ok]

    # FCF + growth only for names that pass, or miss by one, on the cheaper tests
    shortlist = [t for t in setup if len(fails(t)) <= 1 and fund[t].get("quote_type") in (None, "EQUITY")]
    progress(0.75, f"Cash flow + 5y revenue history for {len(shortlist)} names")
    with ThreadPoolExecutor(max_workers=6) as ex:
        for t, (fcf, note) in zip(shortlist, ex.map(ttm_fcf, shortlist)):
            if fcf is None and fund[t].get("fcf_levered_info") is not None:
                fcf, note = fund[t]["fcf_levered_info"], "Yahoo levered FCF"
            fund[t]["fcf"], fund[t]["fcf_note"] = fcf, note

    sec = SEC(log)
    for n, t in enumerate(shortlist, 1):
        g, basis = cagr_from_series(sec.annual_revenue(t)) if sec.cik else (None, "no data")
        if g is None:
            g, basis = yahoo_cagr(t)
        fund[t]["cagr5"], fund[t]["cagr_basis"] = g, basis
        if n % 10 == 0:
            progress(0.80 + 0.18 * n / max(len(shortlist), 1), f"Revenue history {n}/{len(shortlist)}")
    log(f"SEC company facts: {sec.ok} ok, {sec.fail} failed")

    passes, near = [], []
    for t in shortlist:
        ev = evaluate(fund[t])
        bad = [k for k, (ok, _) in ev.items() if not ok]
        row = build_row(t, meta.get(t, {}), tech[t], fund[t], ev, bad)
        if not bad:
            passes.append(row)
        elif len(bad) == 1:
            near.append(row)

    counts = {
        "universe": len(tickers),
        "with_history": len(tech),
        "setup": len(setup),
        "over_1bn": sum(1 for t in setup if (fund[t].get("mcap") or 0) > CRITERIA["min_mcap"]),
        "shortlist": len(shortlist),
        "pass": len(passes),
        "near": len(near),
    }
    progress(1.0, "Done")
    return {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "seconds": round(time.time() - t0),
        "counts": counts,
        "regime": regime,
        "passes": sorted(passes, key=lambda r: r["vs_200w"]),
        "near": sorted(near, key=lambda r: r["vs_200w"]),
        "sec_ok": sec.ok, "sec_fail": sec.fail,
    }


def _frac(msg: str) -> float:
    try:
        a, b = msg.split(": ")[1].split(" ")[0].split("/")
        return int(a) / int(b)
    except Exception:
        return 0.0


def build_row(t, m, tech, f, ev, bad) -> dict:
    r = lambda v, k=1: None if v is None or (isinstance(v, float) and not math.isfinite(v)) else round(v, k)
    p = lambda v: None if v is None or (isinstance(v, float) and not math.isfinite(v)) else round(v * 100, 1)
    return {
        "ticker": t,
        "company": f.get("long_name") or m.get("name", ""),
        "sector": m.get("gics_sector") or f.get("sector") or "",
        "index": m.get("index", ""),
        "price": r(tech["price"], 2),
        "mcap_bn": r((f.get("mcap") or 0) / 1e9, 1),
        "vs_200w": p(tech["vs_200w"]),
        "gap_20_50": p(tech["gap_20_50"]),
        "signal": signal_label(tech),
        "weeks_in_setup": tech["weeks_in_setup"],
        "above_52w_low": p(tech["above_52w_low"]),
        "rev_yoy": p(f.get("rev_yoy")),
        "cagr5": p(f.get("cagr5")),
        "cagr_basis": f.get("cagr_basis", ""),
        "ebitda_margin": p(f.get("ebitda_margin")),
        "roic": p(f.get("roic")) if f.get("roic") != float("inf") else None,
        "roic_note": f.get("roic_note", ""),
        "fcf_m": r((f.get("fcf") or 0) / 1e6, 0) if f.get("fcf") is not None else None,
        "fcf_yield": p(f["fcf"] / f["mcap"]) if f.get("fcf") is not None and f.get("mcap") else None,
        "debt_ebitda": r(f.get("debt_ebitda"), 2),
        "net_debt_ebitda": r(f.get("net_debt_ebitda"), 2),
        "fwd_pe": r(f.get("fwd_pe"), 1),
        "ev_ebitda": r(f.get("ev_ebitda"), 1),
        "target_mean": r(f.get("target_mean"), 2),
        "target_upside": p(f.get("target_upside")),
        "n_analysts": f.get("n_analysts"),
        "fails": "; ".join(f"{k} ({ev[k][1]})" for k in bad),
        "last_bar": tech["last_bar"],
    }
