"""Exit with an error (so GitHub sends a failure e-mail) when a chain stops being collected.

To avoid a daily e-mail for a chain that is known to be down, the run fails only on the first day a
chain is missing and then once every 7 days while it stays missing."""
from __future__ import annotations
import glob
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
fs = sorted(glob.glob(str(ROOT / "data" / "prices" / "*.csv")))
df = pd.concat([pd.read_csv(f, usecols=["date", "chain", "found"]) for f in fs], ignore_index=True)
df = df[df.found == 1]
df["date"] = pd.to_datetime(df["date"])
last = df["date"].max()
basket = pd.read_csv(ROOT / "collector" / "basket.csv", usecols=["chain"])
import json as _json
LOCAL = {c["chain"] for c in _json.loads((ROOT / "collector" / "config.json").read_text(encoding="utf-8"))["chains"] if c.get("where") == "local"}
alerts, notes = [], []
for ch in sorted(basket.chain.unique()):
    d = df[df.chain == ch]
    if d.empty:
        alerts.append(f"{ch}: never collected"); continue
    gap = int((last - d["date"].max()).days)
    if gap == 0:
        continue
    msg = f"{ch}: not collected for {gap} day(s), last on {d['date'].max():%Y-%m-%d}"
    # a chain collected on Guy's PC may simply not have run yet today; a cloud chain is given one day
    # of grace too, because url.publishedprices.co.il refuses connections on the odd morning and
    # usually collects again the next day -- a one-day transient should not send a failure e-mail.
    first = 3 if ch in LOCAL else 2
    if gap < first:
        continue
    (alerts if gap == first or gap % 7 == 0 else notes).append(msg)
# secondary stores of the wide basket: report, do not fail the run
import json
lj = ROOT / "data" / "latest.json"
if lj.exists():
    st = json.loads(lj.read_text(encoding="utf-8"))
    for ch, info in st.get("chains", {}).items():
        for store, si in (info.get("stores") or {}).items():
            if not si.get("ok"):
                notes.append(f"{ch} store {store}: not collected in the last run ({si.get('error', '')[:120]})")
for n in notes:
    print("still missing -", n)
if alerts:
    print("ALERT -", "; ".join(alerts))
    sys.exit(1)
print("all chains collected on", f"{last:%Y-%m-%d}" if not notes else f"{last:%Y-%m-%d} (except the chains listed above)")
