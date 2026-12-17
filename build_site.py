"""Run the screen and publish a static results page to site/ (served by GitHub Pages).

Also keeps data/latest.json (to flag names that are new since the last run) and
data/history/YYYY-MM-DD.csv (one file per run, so you can see names enter and leave).
"""

import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import screener as sc

ROOT = Path(__file__).parent
DATA, SITE = ROOT / "data", ROOT / "site"
FIELDS = ["list", "ticker", "company", "sector", "index", "price", "mcap_bn", "vs_200w", "gap_20_50",
          "signal", "weeks_in_setup", "above_52w_low", "rev_yoy", "cagr5", "cagr_basis",
          "ebitda_margin", "roic", "roic_note", "fcf_m", "fcf_yield", "debt_ebitda",
          "net_debt_ebitda", "fwd_pe", "ev_ebitda", "target_mean", "target_upside",
          "n_analysts", "fails", "last_bar"]


def main():
    prev = {}
    if (DATA / "latest.json").exists():
        prev = json.loads((DATA / "latest.json").read_text())
    prev_pass = {r["ticker"] for r in prev.get("passes", [])}

    res = sc.run_screen(log=lambda m: print(m, flush=True))
    c = res["counts"]
    # refuse to publish a broken run (e.g. Yahoo throttled or constituent lists failed);
    # the previous page stays up and the workflow shows as failed
    if c["universe"] < 1000 or c["with_history"] < 0.8 * c["universe"]:
        sys.exit(f"Run looks incomplete, not publishing: {c}")

    for r in res["passes"]:
        r["new"] = bool(prev) and r["ticker"] not in prev_pass
    for r in res["near"]:
        r["new"] = False
    res["repo"] = os.environ.get("GITHUB_REPOSITORY", "JEHSHAH/turnaround-screener")
    res["warnings"] = []
    if res.get("sec_ok", 0) == 0 and res["passes"] + res["near"]:
        res["warnings"].append("SEC filings were unavailable this run; all growth tests used Yahoo's ~3-year CAGR.")

    rows = [{"list": "pass", **r} for r in res["passes"]] + [{"list": "near miss", **r} for r in res["near"]]

    DATA.mkdir(exist_ok=True)
    (DATA / "history").mkdir(exist_ok=True)
    (DATA / "latest.json").write_text(json.dumps(res, indent=1))
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    write_csv(DATA / "history" / f"{day}.csv", rows)

    SITE.mkdir(exist_ok=True)
    write_csv(SITE / "results.csv", rows)
    blob = json.dumps(res).replace("</", "<\\/")
    (SITE / "index.html").write_text((ROOT / "template.html").read_text().replace("__DATA__", blob))
    (SITE / ".nojekyll").write_text("")
    print(f"Published: {c['pass']} pass, {c['near']} near misses", flush=True)


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
