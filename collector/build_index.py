"""
Build the food / fruit-veg price indicators and the tracking workbook.

Two baskets
-----------
narrow  data/prices/*.csv   - the original fixed basket: 2-3 shared branded barcodes per CBS sub-item,
                              one store per chain. Collected since 16.9.2026. Kept for continuity.
wide    data/wide/<month>/<date>_<chain>.csv.gz - every item of every sampled store that collector/classify.py maps to a
                              CBS sub-item (packaged, weighed, fresh counters, bakery, private label),
                              3-4 stores per chain in different areas. Collected from the stage-2 release on.
The wide basket is the headline from the first month for which it has a full month-on-month comparison;
before that the narrow basket is the only series. The month each series starts is printed in the workbook.

Version 2 (17.12.2026) - what changed and why
---------------------------------------------
The first version priced every product at min(shelf, promotion) relative to its price on ONE base day
and averaged the daily index over the month. Against the CBS food item it signalled +3.6% (Oct) and
+2.1% (Nov) while the CPI printed +0.1% and +0.1%. Causes: the base day fell in the holiday promotion
period, ~60% of the promotions counted were multi-buy deals ("2 for", "second at 50%"), one chain
(Carrefour) dropped out mid-sample, and the fixed base carried all of that noise forward.

Method
------
1. Three price concepts per observation:
      shelf    - the list price                                   (HEADLINE)
      eff1     - min(shelf, promotion valid for a single unit, open to all)
      eff_all  - min(shelf, any open-to-all promotion incl. multi-buy up to 3 units)  (old definition)
2. Monthly matched model: a product (chain x [store x] barcode) enters month m only if it was observed on
   at least MIN_DAYS days in both m-1 and m. Its relative is mean price in m / mean price in m-1.
3. Sub-item (CBS code): geometric mean (Jevons) of the relatives.
     narrow: pooled over products and chains (as in the 17.12.2026 patch);
     wide:   Jevons within each chain, then the geometric mean of the chains (equal chain weight), so a
             chain with more items or stores does not dominate. Relatives outside [1/3, 3] are dropped
             (unit changes, data errors).
4. Basket: weighted geometric mean with the CBS weights -> month-on-month change. The index is the
   chain of these monthly links, so a chain or product that disappears cannot move it.
5. A bootstrap standard error (resampling products within sub-item [x chain]) is reported with every number.
6. Daily series: chained day-on-day Jevons on products present on both days (monitoring only), and
   a month-to-date table (current month so far vs the previous full month, matched products).
"""
from __future__ import annotations
import glob
import re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "workbook"
OUT.mkdir(parents=True, exist_ok=True)

WEIGHTS = pd.read_csv(ROOT / "collector" / "weights.csv")
W = dict(zip(WEIGHTS.cbs_code.astype(str), WEIGHTS.weight_permille))
NAMES = dict(zip(WEIGHTS.cbs_code.astype(str), WEIGHTS.cbs_name))
MIN_DAYS = 8        # days a product must be seen in each of two full months
MIN_DAYS_CUR = 3    # ... in a month that is still running
TRIM = np.log(3.0)  # wide basket: drop relatives beyond x3 or /3
CONCEPTS = {"shelf": "מחיר מדף", "eff1": "כולל מבצע ליחידה אחת", "eff_all": "כולל כל המבצעים"}
GNAME = {"food": "מזון (ללא פו\"ר)", "fv": "פירות וירקות"}
BNAME = {"narrow": "סל מקורי (צר)", "wide": "סל רחב"}
# method per basket: (stratify by chain, trim)
METHOD = {"narrow": (False, False), "wide": (True, True)}


def _prices(df: pd.DataFrame) -> pd.DataFrame:
    df["shelf"] = pd.to_numeric(df["price"], errors="coerce")
    promo = pd.to_numeric(df["promo_price"], errors="coerce")
    minq = pd.to_numeric(df["promo_min_qty"], errors="coerce").fillna(1)
    df["eff_all"] = np.fmin(df["shelf"], promo)
    df["eff1"] = np.where(minq <= 1, np.fmin(df["shelf"], promo), df["shelf"])
    df = df[df["shelf"] > 0].copy()
    df["ym"] = df["date"].dt.strftime("%Y-%m")
    return df


def load_prices() -> pd.DataFrame:
    """Narrow basket. The observation date is the date in the price file's name: before the stage-2
    collector a run that started after midnight labelled the previous day's file with the next date."""
    fs = sorted(glob.glob(str(DATA / "prices" / "*.csv")))
    if not fs:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f, dtype={"barcode": str, "cbs_code": str}) for f in fs], ignore_index=True)
    df = df[df["found"] == 1].copy()
    fdate = df["source_file"].astype(str).str.extract(r"-(20\d{6})-")[0]
    df["date"] = pd.to_datetime(fdate, format="%Y%m%d", errors="coerce").fillna(pd.to_datetime(df["date"]))
    df = df.drop_duplicates(["date", "chain", "barcode"], keep="last")
    df = _prices(df)
    df["store_id"] = df["store_id"].astype(int)
    df["key"] = df["chain"] + "|" + df["barcode"]
    return df


WIDE = DATA / "wide"
AGG_DIR = WIDE / "agg"          # per-month product aggregates of completed months (never change)
LINKS = WIDE / "daily_links.csv"  # day-on-day links of the wide basket (appended)
STATS = ["n", "shelf_sum", "eff1_sum", "eff_all_sum", "promo1_n", "promo_all_n", "disc_sum"]


def _wide_files() -> pd.DataFrame:
    rows = []
    for f in glob.glob(str(WIDE / "*" / "*.csv.gz")):
        m = re.match(r"(\d{4}-\d{2}-\d{2})_([a-z_]+)\.csv\.gz$", Path(f).name)
        if m:
            rows.append({"file": f, "date": pd.Timestamp(m.group(1)), "chain": m.group(2)})
    fl = pd.DataFrame(rows, columns=["file", "date", "chain"])
    if fl.empty:
        return fl.assign(ym=pd.Series(dtype=str))
    fl["ym"] = fl["date"].dt.strftime("%Y-%m")
    return fl.sort_values("date")


def wide_items() -> pd.DataFrame:
    """chain x barcode -> group, cbs_code. Re-classified from the stored names on every build, so a fix
    in classify.py applies to the whole history."""
    import sys
    from functools import lru_cache
    sys.path.insert(0, str(ROOT / "collector"))
    from classify import classify
    cl = lru_cache(maxsize=None)(classify)
    items = []
    for f in glob.glob(str(WIDE / "items_*.csv")):
        it = pd.read_csv(f, dtype={"barcode": str})
        it["chain"] = Path(f).stem[len("items_"):]
        items.append(it)
    if not items:
        return pd.DataFrame(columns=["chain", "barcode", "product_name", "group", "cbs_code"])
    it = pd.concat(items, ignore_index=True).drop_duplicates(["chain", "barcode"], keep="last")
    r = [cl(str(n), str(int(w)) if pd.notna(w) else "0", b) for n, w, b in zip(it["name"], it["is_weighted"], it["barcode"])]
    it["group"] = [x[0] if x else None for x in r]
    it["cbs_code"] = [str(x[1]) if x else None for x in r]
    it = it[it.cbs_code.notna()]
    return it.rename(columns={"name": "product_name"})[["chain", "barcode", "product_name", "group", "cbs_code"]]


def load_wide(months: list[str] | None = None, items: pd.DataFrame | None = None) -> pd.DataFrame:
    """Raw wide observations (only the given months: the whole history does not fit in memory)."""
    fl = _wide_files()
    if months is not None:
        fl = fl[fl.ym.isin(months)]
    if fl.empty:
        return pd.DataFrame()
    parts = []
    for f, d, ch in zip(fl.file, fl.date, fl.chain):
        x = pd.read_csv(f, dtype={"barcode": str})
        x["date"], x["chain"] = d, ch
        parts.append(x)
    df = pd.concat(parts, ignore_index=True)
    items = wide_items() if items is None else items
    df = df.merge(items, on=["chain", "barcode"], how="inner")
    df = _prices(df)
    df["key"] = df["chain"] + "|" + df["store_id"].astype(str) + "|" + df["barcode"]
    return df


def meta_of(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates("key", keep="last").set_index("key")[["group", "cbs_code", "chain", "store_id", "product_name"]]


def agg_month(d: pd.DataFrame) -> pd.DataFrame:
    """Product-level monthly statistics: observation days, price sums, promotion counts."""
    x = d.assign(promo1=(d.eff1 < d.shelf - 1e-9).astype(int), promo_all=(d.eff_all < d.shelf - 1e-9).astype(int),
                 disc=d.eff_all / d.shelf - 1)
    g = x.groupby("key")
    a = pd.DataFrame({"n": g.size(), "shelf_sum": g.shelf.sum(), "eff1_sum": g.eff1.sum(), "eff_all_sum": g.eff_all.sum(),
                      "promo1_n": g.promo1.sum(), "promo_all_n": g.promo_all.sum(), "disc_sum": g.disc.sum()})
    return a


# ----------------------------------------------------------------------------- aggregation
def _sub_lr(rel: pd.DataFrame, strat: bool) -> pd.Series:
    """Mean log relative per sub-item (Jevons). strat: first within chain, then across chains."""
    if strat:
        return rel.groupby(["cbs_code", "chain"])["lr"].mean().groupby("cbs_code").mean()
    return rel.groupby("cbs_code")["lr"].mean()


def _aggregate(rel: pd.DataFrame, strat: bool = False) -> float:
    """Weighted geometric mean of sub-item Jevons, in %."""
    if rel.empty:
        return np.nan
    s = _sub_lr(rel, strat)
    s = s[[c for c in s.index if c in W]]
    if s.empty:
        return np.nan
    w = np.array([W[c] for c in s.index], float)
    return float(np.exp((w * s.values).sum() / w.sum()) - 1) * 100


def _boot_se(rel: pd.DataFrame, strat: bool = False, n: int = 200, seed: int = 7) -> float:
    """Bootstrap SE: resample products within each sub-item (x chain) cell."""
    rel = rel[rel.cbs_code.isin(W.keys())]
    if rel.empty:
        return np.nan
    rng = np.random.default_rng(seed)
    cells = ["cbs_code", "chain"] if strat else ["cbs_code"]
    draws = {}
    for k, g in rel.groupby(cells):
        v = g["lr"].values
        idx = rng.integers(0, len(v), size=(n, len(v)))
        draws[k if isinstance(k, tuple) else (k,)] = v[idx].mean(axis=1)
    codes = sorted({k[0] for k in draws})
    sub = np.array([np.mean([draws[k] for k in draws if k[0] == c], axis=0) for c in codes])
    w = np.array([W[c] for c in codes], float)[:, None]
    out = np.exp((w * sub).sum(axis=0) / w.sum()) - 1
    return float(np.std(out)) * 100


def matched(a0: pd.DataFrame, a1: pd.DataFrame, col: str, min0: int, min1: int, meta: pd.DataFrame, trim: bool) -> pd.DataFrame:
    """Products seen >= min0 days in month 0 and >= min1 days in month 1; lr = log(mean1 / mean0)."""
    j = a0[["n", col + "_sum"]].merge(a1[["n", col + "_sum"]], left_index=True, right_index=True, suffixes=("0", "1"))
    j = j[(j.n0 >= min0) & (j.n1 >= min1)]
    m0, m1 = j[col + "_sum0"] / j.n0, j[col + "_sum1"] / j.n1
    j = j.assign(lr=np.log(m1 / m0))[(m0 > 0) & (m1 > 0)]
    if trim:
        j = j[j.lr.abs() <= TRIM]
    return j[["lr", "n1"]].join(meta, how="inner")


def monthly_table(aggs: dict, days_in: pd.Series, meta: pd.DataFrame, basket: str):
    """Month-on-month change per group and price concept, with pairs, SE and promotion statistics."""
    strat, trim = METHOD[basket]
    months = sorted(aggs)
    if len(months) < 2:
        return pd.DataFrame(), pd.DataFrame()
    last = months[-1]
    rows, subs = [], []
    for m0, m1 in zip(months[:-1], months[1:]):
        full1 = not (m1 == last and days_in[m1] < 25)
        min0 = min(MIN_DAYS, max(1, int(days_in[m0] // 2)))
        min1 = MIN_DAYS if full1 else min(MIN_DAYS_CUR, int(days_in[m1]))
        pairs = {col: matched(aggs[m0], aggs[m1], col, min0, min1, meta, trim) for col in CONCEPTS}
        a1 = aggs[m1].join(meta[["group"]], how="inner")
        for grp in ("food", "fv"):
            r = {"basket": basket, "ym": m1, "group": grp, "days": int(days_in[m1]), "days_prev": int(days_in[m0]), "full_month": full1}
            for col in CONCEPTS:
                j = pairs[col][pairs[col].group == grp]
                r[col] = _aggregate(j, strat)
                r[col + "_se"] = _boot_se(j, strat)
                if col == "shelf":
                    r["pairs"] = len(j)
                    r["chains"] = j.chain.nunique()
                    r["stores"] = j[["chain", "store_id"]].drop_duplicates().shape[0]
                    r["changed_pct"] = float((j.lr.abs() > 0.005).mean() * 100) if len(j) else np.nan
                for c, g in j.groupby("cbs_code"):
                    subs.append({"basket": basket, "ym": m1, "group": grp, "cbs_code": c, "concept": col,
                                 "mom": float(np.exp(_sub_lr(g, strat).iloc[0]) - 1) * 100, "n": len(g),
                                 "stores": g[["chain", "store_id"]].drop_duplicates().shape[0]})
            g1 = a1[a1.group == grp]
            nn = g1.n.sum()
            r["promo_share1"] = float(g1.promo1_n.sum() / nn * 100) if nn else np.nan
            r["promo_share_all"] = float(g1.promo_all_n.sum() / nn * 100) if nn else np.nan
            r["avg_discount_all"] = float(g1.disc_sum.sum() / nn * 100) if nn else np.nan
            rows.append(r)
    mt = pd.DataFrame(rows)
    for col in CONCEPTS:  # chained index, first month = 100
        mt[col + "_index"] = mt.groupby("group")[col].transform(lambda s: 100 * (1 + s.fillna(0) / 100).cumprod())
    return mt, pd.DataFrame(subs)


def daily_links(df: pd.DataFrame, meta: pd.DataFrame, basket: str, skip: set = frozenset()) -> pd.DataFrame:
    """Day-on-day change (%) per group and concept: Jevons on products present on both days."""
    strat, trim = METHOD[basket]
    by_day = {d: g.groupby("key")[list(CONCEPTS)].mean() for d, g in df.groupby("date")}
    dates = sorted(by_day)
    rows = []
    for d0, d1 in zip(dates[:-1], dates[1:]):
        if d1 in skip:
            continue
        p = by_day[d0].merge(by_day[d1], left_index=True, right_index=True, suffixes=("0", "1"))
        for c in CONCEPTS:
            q = p[(p[c + "0"] > 0) & (p[c + "1"] > 0)]
            j = meta.loc[meta.index.intersection(q.index)].copy()
            j["lr"] = np.log(q.loc[j.index, c + "1"] / q.loc[j.index, c + "0"]).values
            if trim:
                j = j[j.lr.abs() <= TRIM]
            for g in ("food", "fv"):
                rows.append({"date": d1, "group": g, "concept": c, "link": _aggregate(j[j.group == g], strat)})
    return pd.DataFrame(rows, columns=["date", "group", "concept", "link"])


def chain_links(links: pd.DataFrame, first_date, basket: str) -> pd.DataFrame:
    lv = links.pivot_table(index=["group", "date"], columns="concept", values="link").reset_index().sort_values(["group", "date"])
    out = []
    for g in ("food", "fv"):
        x = lv[lv.group == g].copy()
        start = pd.DataFrame([{"group": g, "date": first_date, **{c: 0.0 for c in CONCEPTS}}])
        x = pd.concat([start, x], ignore_index=True)
        for c in CONCEPTS:
            x[c] = 100 * (1 + x[c].fillna(0) / 100).cumprod()
        out.append(x)
    d = pd.concat(out, ignore_index=True)
    d.insert(0, "basket", basket)
    return d[["basket", "date", "group", *CONCEPTS]]


def month_to_date(cur: pd.DataFrame, a_prev: pd.DataFrame, prev_days: int, meta: pd.DataFrame, basket: str) -> pd.DataFrame:
    """Current month so far (up to each day) vs the previous full month, matched products."""
    strat, trim = METHOD[basket]
    if cur.empty or a_prev is None or a_prev.empty:
        return pd.DataFrame()
    min0 = min(MIN_DAYS, max(1, prev_days // 2))
    run, rows = None, []
    dates = sorted(cur["date"].unique())
    for i, dt in enumerate(dates, 1):
        day = agg_month(cur[cur["date"] == dt])
        run = day if run is None else run.add(day, fill_value=0)
        # a product needs MIN_DAYS_CUR days so far, or every day its chain was collected if fewer
        cdays = cur[cur["date"] <= dt].groupby("chain")["date"].nunique()
        for g in ("food", "fv"):
            r = {"basket": basket, "date": dt, "group": g, "days": i}
            for c in ("shelf", "eff1"):
                j = matched(a_prev, run, c, min0, 1, meta, trim)
                j = j[(j.group == g) & (j.n1 >= np.minimum(MIN_DAYS_CUR, j.chain.map(cdays)))]
                r[c] = _aggregate(j, strat)
                r[c + "_se"] = _boot_se(j, strat) if dt == dates[-1] else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def series_narrow(df: pd.DataFrame):
    meta = meta_of(df)
    aggs = {m: agg_month(g) for m, g in df.groupby("ym")}
    days_in = df.groupby("ym")["date"].nunique()
    mt, subs = monthly_table(aggs, days_in, meta, "narrow")
    links = daily_links(df, meta, "narrow")
    daily = chain_links(links, df["date"].min(), "narrow")
    months = sorted(aggs)
    mtd = month_to_date(df[df.ym == months[-1]], aggs[months[-2]], int(days_in[months[-2]]), meta, "narrow") if len(months) > 1 else pd.DataFrame()
    return mt, subs, daily, mtd


def series_wide():
    """Wide basket: completed months come from data/wide/agg/ (computed once); only the current and the
    previous month are read raw. Day-on-day links are appended to data/wide/daily_links.csv."""
    fl = _wide_files()
    if fl.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    months = sorted(fl.ym.unique())
    recent = months[-2:]
    items = wide_items()
    raw = load_wide(recent, items)
    AGG_DIR.mkdir(parents=True, exist_ok=True)
    aggs = {}
    for m in months:
        fn = AGG_DIR / f"{m}.csv.gz"
        if m in recent:
            aggs[m] = agg_month(raw[raw.ym == m])
            if m != months[-1]:  # the previous month is complete: freeze it
                buf = aggs[m].reset_index().round(4)
                buf.to_csv(fn, index=False, compression={"method": "gzip", "mtime": 0})
        elif fn.exists():
            aggs[m] = pd.read_csv(fn).set_index("key")
        else:
            aggs[m] = agg_month(load_wide([m], items))
            aggs[m].reset_index().round(4).to_csv(fn, index=False, compression={"method": "gzip", "mtime": 0})
    # metadata for every key ever seen: key = chain|store|barcode
    keys = pd.Index(sorted(set().union(*[set(a.index) for a in aggs.values()])))
    kp = keys.str.split("|", expand=True)
    meta = pd.DataFrame({"chain": kp.get_level_values(0), "store_id": kp.get_level_values(1).astype(int),
                         "barcode": kp.get_level_values(2)}, index=keys)
    meta = meta.reset_index().merge(items, on=["chain", "barcode"], how="inner").set_index("index")
    meta = meta[["group", "cbs_code", "chain", "store_id", "product_name"]]
    days_in = fl.groupby("ym")["date"].nunique()
    mt, subs = monthly_table(aggs, days_in, meta, "wide")
    old = pd.read_csv(LINKS, parse_dates=["date"]) if LINKS.exists() else pd.DataFrame(columns=["date", "group", "concept", "link"])
    done = set(old["date"]) - {raw["date"].max()}  # always redo the last day (a re-run may have changed it)
    new = daily_links(raw, meta, "wide", skip=done)
    links = pd.concat([old[old["date"].isin(done)], new], ignore_index=True).sort_values(["date", "group", "concept"])
    links.round(6).to_csv(LINKS, index=False)
    daily = chain_links(links, fl["date"].min(), "wide")
    mtd = pd.DataFrame()
    if len(months) > 1:
        mtd = month_to_date(raw[raw.ym == months[-1]], aggs[months[-2]], int(days_in[months[-2]]), meta, "wide")
    return mt, subs, daily, mtd, raw


def collection_status(df: pd.DataFrame, wide: pd.DataFrame) -> pd.DataFrame:
    basket = pd.read_csv(ROOT / "collector" / "basket.csv", dtype={"barcode": str})
    last = max(df["date"].max(), wide["date"].max()) if len(wide) else df["date"].max()
    win = pd.date_range(last - pd.Timedelta(days=29), last)
    rows = []
    for ch in sorted(set(basket.chain) | (set(wide.chain) if len(wide) else set())):
        d = df[df.chain == ch]
        seen = set(d["date"])
        r = {
            "רשת": ch,
            "יום אחרון שנאסף": d["date"].max().strftime("%Y-%m-%d") if len(d) else "אין נתונים",
            "ימים חסרים ב-30 הימים האחרונים": int(sum(x not in seen for x in win)),
            "מוצרים בסל המקורי": int((basket.chain == ch).sum()),
            "נמצאו ביום האחרון": int(d[d["date"] == last]["barcode"].nunique()) if len(d) else 0,
        }
        if len(wide):
            w = wide[(wide.chain == ch) & (wide["date"] == last)]
            r["סניפים בסל הרחב ביום האחרון"] = int(w.store_id.nunique())
            r["מוצרים בסל הרחב ביום האחרון"] = int(len(w))
        r["מצב"] = "תקין" if len(d) and d["date"].max() == last else "לא נאסף ביום האחרון"
        rows.append(r)
    return pd.DataFrame(rows)


def basket_compare(df: pd.DataFrame, wide: pd.DataFrame) -> pd.DataFrame:
    """Products and stores per sub-item, narrow vs wide, on each basket's last day."""
    def cnt(d):
        d = d[d["date"] == d["date"].max()]
        return d.groupby("cbs_code").agg(products=("barcode", "nunique"), obs=("key", "nunique"),
                                         stores=("store_id", lambda s: 0)).assign(
            stores=d.groupby("cbs_code").apply(lambda g: g[["chain", "store_id"]].drop_duplicates().shape[0], include_groups=False))
    n = cnt(df)
    out = pd.DataFrame({"cbs_code": list(W.keys())})
    out["קבוצה"] = out.cbs_code.map(dict(zip(WEIGHTS.cbs_code.astype(str), WEIGHTS.group))).map(GNAME)
    out["תת-סעיף"] = out.cbs_code.map(NAMES)
    out["משקל ‰"] = out.cbs_code.map(W)
    out["צר: ברקודים"] = out.cbs_code.map(n.products).fillna(0).astype(int)
    out["צר: תצפיות (רשת×סניף×ברקוד)"] = out.cbs_code.map(n.obs).fillna(0).astype(int)
    out["צר: סניפים"] = out.cbs_code.map(n.stores).fillna(0).astype(int)
    if len(wide):
        w = cnt(wide)
        out["רחב: ברקודים"] = out.cbs_code.map(w.products).fillna(0).astype(int)
        out["רחב: תצפיות (רשת×סניף×ברקוד)"] = out.cbs_code.map(w.obs).fillna(0).astype(int)
        out["רחב: סניפים"] = out.cbs_code.map(w.stores).fillna(0).astype(int)
    return out.rename(columns={"cbs_code": "קוד"})


# ----------------------------------------------------------------------------- workbook
def build_workbook(df, wide, mt, subs, daily, mtd, status, cmp_):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils.dataframe import dataframe_to_rows
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    hdr = Font(bold=True, color="FFFFFF")
    fill = PatternFill("solid", fgColor="2F5597")
    gname = GNAME

    def sheet(title, dfin, note=None):
        ws = wb.create_sheet(title)
        r0 = 1
        if note:
            ws.cell(1, 1, note).font = Font(italic=True, color="555555")
            ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=max(2, len(dfin.columns)))
            r0 = 2
        for j, c in enumerate(dfin.columns, 1):
            cell = ws.cell(r0, j, str(c)); cell.font = hdr; cell.fill = fill; cell.alignment = Alignment(horizontal="center")
        for i, row in enumerate(dataframe_to_rows(dfin, index=False, header=False), r0 + 1):
            for j, v in enumerate(row, 1):
                if isinstance(v, float) and np.isnan(v):
                    v = None
                ws.cell(i, j, v)
        ws.freeze_panes = ws.cell(r0 + 1, 1)
        ws.sheet_view.rightToLeft = True
        for j, c in enumerate(dfin.columns, 1):
            body = dfin.iloc[:, j - 1].astype(str).head(200).tolist()
            L = max([len(str(c))] + [len(str(x)) for x in body])
            ws.column_dimensions[get_column_letter(j)].width = min(max(L + 2, 10), 46)
        return ws

    wb.remove(wb.active)
    last_day = pd.to_datetime(max(df["date"].max(), wide["date"].max() if len(wide) else df["date"].max())).strftime("%d/%m/%Y")
    wide_start = pd.to_datetime(wide["date"].min()).strftime("%d/%m/%Y") if len(wide) else None

    # השוואה חודשית (the headline table)
    m = mt.copy()
    mm = pd.DataFrame({
        "חודש": m["ym"], "סל": m["basket"].map(BNAME), "ראשי": m["headline"].map({True: "כן", False: ""}),
        "קבוצה": m["group"].map(gname),
        "מחיר מדף % (ראשי)": m["shelf"], "טעות דגימה ±": m["shelf_se"],
        "כולל מבצע ליחידה %": m["eff1"], "טעות ±": m["eff1_se"],
        "כולל כל המבצעים %": m["eff_all"], "טעות  ±": m["eff_all_se"],
        "מוצרים תואמים": m["pairs"], "רשתות": m["chains"], "סניפים": m["stores"], "% ששינו מחיר מדף": m["changed_pct"],
        "% במבצע ליחידה": m["promo_share1"], "% במבצע כלשהו": m["promo_share_all"], "הנחה ממוצעת %": m["avg_discount_all"],
        "ימים בחודש": m["days"], "חודש מלא": m["full_month"].map({True: "כן", False: "חלקי"}),
    })
    note = ("שינוי חודשי במוצרים תואמים (ממוצע מחיר חודשי מול החודש הקודם). המדד הראשי הוא מחיר המדף; 'ראשי'=כן מסמן את הסל "
            "שהוא האינדיקציה לאותו חודש. חודש חלקי = מתחילת החודש עד היום האחרון שנאסף.")
    if wide_start:
        note += f" הסל הרחב נאסף מ-{wide_start}; השינוי החודשי הראשון שלו הוא בחודש שאחרי."
    sheet("השוואה חודשית", mm.round(2), note=note)

    # מתחילת החודש
    if len(mtd):
        t = mtd.copy()
        t["col"] = t["basket"].map(BNAME) + " | " + t["group"].map(gname)
        t = t.pivot_table(index="date", columns="col", values=["shelf", "eff1"]).reset_index()
        t.columns = ["תאריך"] + [f"{g} - {CONCEPTS[c]} %" for c, g in t.columns[1:]]
        t["תאריך"] = pd.to_datetime(t["תאריך"]).dt.strftime("%Y-%m-%d")
        sheet("מתחילת החודש", t.round(2), note="החודש הנוכחי עד כל יום מול ממוצע החודש הקודם כולו, מוצרים תואמים. זו האינדיקציה המתעדכנת לחודש.")

    # מדד יומי (monitoring)
    dw = daily.copy()
    dw["col"] = dw["basket"].map(BNAME) + " | " + dw["group"].map(gname)
    dw = dw.pivot_table(index="date", columns="col", values=["shelf", "eff1"]).reset_index()
    dw.columns = ["תאריך"] + [f"{g} - {CONCEPTS[c]}" for c, g in dw.columns[1:]]
    dw["תאריך"] = pd.to_datetime(dw["תאריך"]).dt.strftime("%Y-%m-%d")
    sheet("מדד יומי", dw.round(3), note="מדד יומי משורשר (100 = היום הראשון של כל סל): שינוי יומי במוצרים שנצפו בשני הימים. למעקב בלבד; האינדיקציה למדד היא בגיליון 'השוואה חודשית'.")

    # תת-סעיפים: last two months, shelf and single-unit promo, per basket
    if len(subs):
        months = sorted(subs.ym.unique())[-2:]
        sp = subs[subs.ym.isin(months) & subs.concept.isin(["shelf", "eff1"])].copy()
        wide_t = sp.pivot_table(index=["basket", "group", "cbs_code"], columns=["ym", "concept"], values="mom").reset_index()
        wide_t.columns = ["basket", "group", "cbs_code"] + [f"{ym} {CONCEPTS[c]} %" for ym, c in wide_t.columns[3:]]
        n = sp[(sp.concept == "shelf") & (sp.ym == months[-1])].set_index(["basket", "cbs_code"])["n"]
        wide_t.insert(3, "תת-סעיף", wide_t["cbs_code"].map(NAMES))
        wide_t.insert(4, "משקל ‰", wide_t["cbs_code"].map(W))
        wide_t.insert(5, "מוצרים תואמים", [n.get((b, c)) for b, c in zip(wide_t.basket, wide_t.cbs_code)])
        wide_t["group"] = wide_t["group"].map(gname)
        wide_t["basket"] = wide_t["basket"].map(BNAME)
        wide_t = wide_t.rename(columns={"basket": "סל", "group": "קבוצה", "cbs_code": "קוד"})
        sheet("תת-סעיפים", wide_t.round(2), note="שינוי חודשי לפי תת-סעיף בשני החודשים האחרונים. בסל הצר תת-סעיף בודד אינו אמין; המספר המצרפי אמין יותר.")

    sheet("השוואת סלים", cmp_, note="מספר הברקודים, התצפיות (רשת×סניף×ברקוד) והסניפים בכל תת-סעיף, בסל המקורי ובסל הרחב, ביום האחרון של כל סל.")

    # מצב איסוף
    sheet("מצב איסוף", status, note=f"מצב האיסוף ליום {last_day}. רשת שלא נאספה ביום האחרון מסומנת, וריצת האיסוף נכשלת כדי שתישלח התראה.")

    # כיסוי
    last = df[df.date == df.date.max()]
    cov = last.groupby(["group", "cbs_code", "cbs_name", "chain"]).agg(מוצרים=("barcode", "nunique")).reset_index()
    onp = last[last.eff_all < last.shelf - 1e-9].groupby(["cbs_code", "chain"])["barcode"].nunique()
    cov["במבצע"] = [int(onp.get((c, ch), 0)) for c, ch in zip(cov.cbs_code, cov.chain)]
    cov.columns = ["קבוצה", "קוד", "תת-סעיף", "רשת", "מוצרים", "במבצע"]
    sheet("כיסוי", cov, note="הסל המקורי: מספר מוצרים שנמצאו וכמה מהם במבצע פתוח לכל, לפי רשת ותת-סעיף, ליום האחרון.")

    # בסיס נתונים (narrow basket only: the wide basket is too large for a sheet; it is in data/wide/)
    raw = df[["date", "chain", "group", "cbs_code", "cbs_name", "product_name", "barcode",
              "shelf", "promo_price", "promo_min_qty", "eff1", "eff_all"]].copy()
    raw["date"] = raw["date"].dt.strftime("%Y-%m-%d")
    raw.columns = ["תאריך", "רשת", "קבוצה", "קוד", "תת-סעיף", "מוצר", "ברקוד", "מחיר מדף", "מחיר מבצע", "כמות מינימום למבצע",
                   "מחיר כולל מבצע ליחידה", "מחיר כולל כל המבצעים"]
    sheet("בסיס נתונים", raw, note="הסל המקורי: כל התצפיות היומיות. הסל הרחב גדול מדי לגיליון ונשמר בתיקייה data/wide.")

    # הסל
    basket = pd.read_csv(ROOT / "collector" / "basket.csv", dtype={"barcode": str})
    basket = basket[["group", "cbs_code", "cbs_name", "product_name", "barcode", "brand", "chain", "kind"]]
    basket.columns = ["קבוצה", "קוד", "תת-סעיף", "מוצר", "ברקוד", "מותג", "רשת", "סוג"]
    sheet("הסל", basket, note="הרכב הסל המקורי (הצר). הסל הרחב: כל מוצר בסניפים הנדגמים שמסווג לתת-סעיף (collector/classify.py).")

    # מתודולוגיה
    ws = wb.create_sheet("מתודולוגיה"); ws.sheet_view.rightToLeft = True
    meth = [
        "מעקב מחירי מזון יומי — אינדיקציה מקדימה למדד המחירים לצרכן (שיטה מעודכנת, 17.12.2026)",
        "",
        "מקור: קבצי שקיפות המחירים היומיים (חוק שקיפות המחירים).",
        "המדד הראשי: מחיר המדף. לצדו שני מדדי מבצעים: מבצע ליחידה אחת (פתוח לכל, בלי תנאי כמות) וכל המבצעים (כולל '2 ב-' ו'השני ב-50%').",
        "למה: בגרסה הראשונה המחיר היה המינימום בין מדף לכל מבצע, מול יום בסיס אחד (16.9.2026, בתקופת מבצעי החגים). המדד הראה 3.6%+ באוקטובר ו-2.1%+ בנובמבר, והלמ\"ס פרסמה 0.1%+ ו-0.1%+.",
        "",
        "שני סלים:",
        "סל מקורי (צר): 2–3 ברקודים משותפים של מותגים לכל תת-סעיף, סניף אחד לכל רשת. נאסף מ-16.9.2026. ממשיך להיאסף להמשכיות.",
        "סל רחב: כל מוצר בסניפים הנדגמים שמסווג לתת-סעיף של הלמ\"ס — ארוז, שקיל, דלפקים (בשר, עוף, דגים, גבינות), מאפייה ומותג פרטי — "
        "ב-3–4 סניפים לכל רשת באזורים שונים (מרכז, ירושלים, צפון, דרום)."
        + (f" נאסף מ-{wide_start}." if wide_start else " ייאסף מהריצה הראשונה אחרי המיזוג."),
        "ממתי כל סדרה ברת השוואה: הסל המקורי — שינוי חודשי מאוקטובר 2026. הסל הרחב — מהחודש הראשון שאחרי חודש האיסוף הראשון שלו "
        "(למשל איסוף מדצמבר 2026 → שינוי חודשי ראשון בינואר 2027, מול חלק דצמבר שנאסף). אין אפשרות לשחזר את הסל הרחב לאחור: "
        "המאגר שמר רק את ברקודי הסל המקורי.",
        "",
        "שיטת החישוב:",
        "1. מוצר נכנס לחישוב החודש רק אם נצפה לפחות 8 ימים בחודש הזה ובחודש הקודם (3 ימים בחודש שעוד לא הסתיים). מוצר = רשת × ברקוד (צר) או רשת × סניף × ברקוד (רחב).",
        "2. לכל מוצר: ממוצע המחיר בחודש חלקי ממוצע המחיר בחודש הקודם.",
        "3. תת-סעיף: ממוצע גאומטרי של יחסי המוצרים. בסל הרחב — קודם בתוך כל רשת ואז ממוצע גאומטרי של הרשתות (משקל שווה לרשת), ויחסים מעל פי 3 או מתחת לשליש מושמטים.",
        "4. הסל: ממוצע גאומטרי משוקלל במשקולות הלמ\"ס. רשת או מוצר שנעלמים אינם מזיזים את המדד.",
        "5. טעות דגימה: סטיית תקן בדגימה חוזרת של המוצרים בתוך כל תת-סעיף (ורשת). מספר שקטן מטעות הדגימה שלו אינו איתות.",
        "6. תאריך התצפית הוא התאריך שבשם קובץ המחירים (היום שבו המחירים בתוקף), לא שעת הריצה.",
        "",
        "פרשנות: גיליון 'השוואה חודשית' הוא האינדיקציה למדד; 'מתחילת החודש' מעדכן אותה כל יום; 'מדד יומי' למעקב בלבד.",
        "מגבלות: הסיווג לתת-סעיפים הוא לפי מילות מפתח בשם המוצר (בדיקה מול הסל המקורי: 97% התאמה); חלק מהמוצרים אינם מסווגים. "
        "ארוחות בחוץ (31.7‰) אינן נדגמות. קרפור אינה נאספת מאז 22.10.2026 (השרת חוסם את GitHub).",
    ]
    for i, line in enumerate(meth, 1):
        c = ws.cell(i, 1, line)
        if i == 1:
            c.font = Font(bold=True, size=13)
        elif line.endswith(":") or line.startswith(("מקור", "המדד", "למה", "פרשנות", "מגבלות", "ממתי")):
            c.font = Font(bold=True)
    ws.column_dimensions["A"].width = 150

    order = ["השוואה חודשית", "מתחילת החודש", "מדד יומי", "תת-סעיפים", "השוואת סלים", "מצב איסוף", "כיסוי", "בסיס נתונים", "הסל", "מתודולוגיה"]
    wb._sheets.sort(key=lambda s: order.index(s.title) if s.title in order else 99)
    fn = OUT / "מעקב מחירי מזון.xlsx"
    wb.save(fn)
    return fn


def run(df: pd.DataFrame):
    mt, subs, daily, mtd = series_narrow(df)
    wmt, wsubs, wdaily, wmtd, wide = series_wide()
    mt = pd.concat([x for x in (mt, wmt) if len(x)], ignore_index=True)
    # headline: the wide basket for every month it has a value, else the narrow one
    wide_months = set(mt[(mt.basket == "wide") & mt.shelf.notna()].ym)
    mt["headline"] = np.where(mt.basket == "wide", mt.ym.isin(wide_months), ~mt.ym.isin(wide_months))
    subs = pd.concat([x for x in (subs, wsubs) if len(x)], ignore_index=True)
    daily = pd.concat([x for x in (daily, wdaily) if len(x)], ignore_index=True)
    mtd = pd.concat([x for x in (mtd, wmtd) if len(x)], ignore_index=True) if len(mtd) or len(wmtd) else pd.DataFrame()
    return mt, subs, daily, mtd, wide


if __name__ == "__main__":
    df = load_prices()
    if df.empty:
        print("no price data yet"); raise SystemExit
    mt, subs, daily, mtd, wide = run(df)
    status = collection_status(df, wide)
    cmp_ = basket_compare(df, wide)
    fn = build_workbook(df, wide, mt, subs, daily, mtd, status, cmp_)
    daily.to_csv(DATA / "index_daily.csv", index=False, encoding="utf-8-sig")
    mt.to_csv(DATA / "index_monthly.csv", index=False, encoding="utf-8-sig")
    print("days:", df["date"].nunique(), "| wide days (last two months):", wide["date"].nunique() if len(wide) else 0)
    print(mt[["basket", "ym", "group", "shelf", "shelf_se", "eff1", "eff1_se", "eff_all", "eff_all_se", "pairs", "chains", "stores"]].round(2).to_string(index=False))
    print(status.to_string(index=False))
    print("workbook ->", fn)
