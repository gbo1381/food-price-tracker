"""
Daily collector for the CPI food / fruit & vegetables basket.

Modes
-----
discover : list stores and files per chain, dump raw listing material to data/discover/
catalog  : download PriceFull (+PromoFull) for the selected store of each chain and write the
           complete product list to data/catalog/<chain>_<YYYY-MM-DD>.csv.gz
daily    : download PriceFull + PromoFull for every sampled store of each chain and
           - the fixed basket (collector/basket.csv) of the chain's main store -> data/prices/<YYYY-MM>.csv
             (the original series, kept unchanged for continuity);
           - every item of every sampled store that classify.py maps to a CBS sub-item ->
             data/wide/<YYYY-MM>/<date>_<chain>.csv.gz, item names in data/wide/items_<chain>.csv;
           refresh data/latest.json and data/coverage.csv

Observation date = the date in the PriceFull file name (the day the prices are valid), not the clock
of the run: GitHub's scheduled runs drift by many hours, and a run after midnight used to label the
previous day's file with the next date (and leave a hole).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import os
import sys
import traceback
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sources import (  # noqa: E402
    make_adapters,
    decode_payload,
    parse_prices,
    parse_promos,
    parse_stores,
    file_date,
    promo_open_to_all,
    promo_unit_price,
    promo_active,
)
from classify import classify  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CFG = json.loads((ROOT / "collector" / "config.json").read_text(encoding="utf-8"))

try:
    from zoneinfo import ZoneInfo
    IL_TZ = ZoneInfo("Asia/Jerusalem")
except Exception:  # noqa
    IL_TZ = timezone(timedelta(hours=2))


def today_il():
    return datetime.now(IL_TZ).date()


import signal


class ChainTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise ChainTimeout("chain step exceeded time budget")


def with_budget(seconds, fn, *a, **k):
    """Run fn with a hard wall-clock budget (Linux only; on Windows the HTTP timeouts are the only limit)."""
    if not hasattr(signal, "SIGALRM"):
        return fn(*a, **k)
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(int(seconds))
    try:
        return fn(*a, **k)
    finally:
        signal.alarm(0)


def log(*a):
    print(datetime.now(timezone.utc).strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------- helpers
def pick_latest(files: list[dict], store_id=None) -> dict | None:
    """Latest file (by the timestamp embedded in the file name) for a store."""
    cand = [f for f in files if store_id is None or f.get("store_id") == store_id]
    if not cand:
        return None

    def key(f):
        import re

        m = re.search(r"-(\d{8})-?(\d{4,6})?", f["name"])
        return (m.group(1) + (m.group(2) or "")) if m else f["name"]

    return sorted(cand, key=key)[-1]


def download_kind(ad, kind: str, store_id: int) -> tuple[dict | None, list[dict]]:
    files = ad.list_files(kind, store_id=store_id) if kind != "Stores" else ad.list_files(kind)
    f = pick_latest(files, store_id if kind != "Stores" else None)
    if f is None:
        log(f"  {ad.chain}: no {kind} file for store {store_id}")
        return None, []
    raw = ad.fetch(f["url"])
    xml = decode_payload(raw)
    if kind == "Stores":
        rows = parse_stores(xml)
    else:
        rows = parse_prices(xml) if kind.startswith("Price") else parse_promos(xml)
    log(f"  {ad.chain}: {kind} {f['name']} -> {len(rows)} rows")
    return f, rows


def effective_prices(prices: list[dict], promos: list[dict], on) -> pd.DataFrame:
    """Join shelf prices with the best open-to-all promotion valid on `on`."""
    dfp = pd.DataFrame(prices)
    if dfp.empty:
        return dfp
    dfp = dfp.drop_duplicates("barcode", keep="last")
    best = {}
    for p in promos:
        if not promo_active(p, on) or not promo_open_to_all(p):
            continue
        best.setdefault(p["barcode"], []).append(p)
    shelf = dict(zip(dfp.barcode, dfp.price))
    promo_price, promo_desc, promo_id, promo_minqty = {}, {}, {}, {}
    for bc, lst in best.items():
        sp = shelf.get(bc)
        cands = []
        for p in lst:
            up = promo_unit_price(p, sp)
            if up is None or up <= 0:
                continue
            if sp and up > sp:  # not a discount for this item
                continue
            cands.append((up, p))
        if cands:
            up, p = min(cands, key=lambda t: t[0])
            promo_price[bc], promo_desc[bc], promo_id[bc], promo_minqty[bc] = up, p["promo_desc"], p["promo_id"], p["min_qty"]
    dfp["promo_price"] = dfp.barcode.map(promo_price)
    dfp["promo_desc"] = dfp.barcode.map(promo_desc)
    dfp["promo_id"] = dfp.barcode.map(promo_id)
    dfp["promo_min_qty"] = dfp.barcode.map(promo_minqty)
    dfp["effective_price"] = dfp[["price", "promo_price"]].min(axis=1)
    return dfp


# --------------------------------------------------------------------------- modes
def mode_discover(ads):
    out = DATA / "discover"
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, ad in ads.items():
        cfg = next(c for c in CFG["chains"] if c["chain"] == name)
        if cfg.get("store_id") is not None:
            continue
        log(f"discover {name}")
        try:
            if name == "carrefour":
                info = ad.discover()
                (out / "carrefour_index.html").write_text(info.pop("index_html", ""), encoding="utf-8")
                (out / "carrefour_endpoints.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
            if hasattr(ad, "discover") and name != "carrefour":
                dbg = with_budget(300, ad.discover)
                (out / f"{name}_discover.json").write_text(json.dumps(dbg, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            files = with_budget(600, ad.list_files, "PriceFull")
            pd.DataFrame(files).to_csv(out / f"{name}_pricefull_files.csv", index=False, encoding="utf-8-sig")
            summary[name] = {"n_pricefull_files": len(files), "sample": files[:5]}
        except Exception as e:  # noqa
            summary[name] = {"error": str(e), "trace": traceback.format_exc()[-2000:]}
            log(f"  FAILED: {e}")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def mode_catalog(ads, on):
    out = DATA / "catalog"
    out.mkdir(parents=True, exist_ok=True)
    for ch in CFG["chains"]:
        name, store = ch["chain"], ch.get("store_id")
        if store is None:
            log(f"{name}: no store_id configured, skipping")
            continue
        ad = ads[name]
        try:
            fp, prices = with_budget(600, download_kind, ad, "PriceFull", store)
            _, promos = with_budget(600, download_kind, ad, "PromoFull", store)
            df = effective_prices(prices, promos, on)
            df.insert(0, "chain", name)
            df.insert(1, "store_id", store)
            df.insert(2, "date", on.isoformat())
            df.insert(3, "source_file", fp["name"] if fp else "")
            with gzip.open(out / f"{name}_{on.isoformat()}.csv.gz", "wt", encoding="utf-8", newline="") as fh:
                df.to_csv(fh, index=False)
            log(f"{name}: catalog {len(df)} items written")
        except Exception as e:  # noqa
            log(f"{name}: catalog FAILED {e}")
            traceback.print_exc()


# --------------------------------------------------------------------------- stores
# Areas used to spread the sample of a chain over the country (store name / city / address text, or the
# CBS locality code that some chains put in <City>).
REGIONS = {
    "jerusalem": (r"ירושלים|מעלה אדומים|מבשרת|בית שמש|גבעת זאב|ביתר|מודיעין עילית|גוש עציון|אפרת|י-ם",
                  {"3000", "3616", "1015", "2610", "3730", "3780", "3797"}),
    "north": (r"חיפה|קרית ?(אתא|ביאליק|מוצקין|ים|שמונה|טבעון)|קריות|נשר|טירת כרמל|עכו|נהריה|כרמיאל|נצרת|נוף הגליל|"
              r"עפולה|טבריה|צפת|יקנעם|מגדל העמק|בית שאן|קצרין|מעלות|שפרעם|חדרה|זכרון|פרדס חנה|עתלית|יוקנעם",
              {"4000", "6800", "9500", "8200", "9600", "2500", "2100", "7600", "9100", "1139", "1061", "7300",
               "7700", "6700", "8000", "240", "874", "9200", "4100", "1063", "6500"}),
    # center = Gush Dan / Tel Aviv metro; codes are best-effort CBS locality codes (text match is primary)
    "center": (r"תל ?אביב|ת\"א|יפו|רמת גן|גבעתיים|בני ברק|בני-ברק|חולון|בת ים|ראשון לציון|ראשל\"צ|"
               r"פתח ?תקו?וה|פ\"ת|אור יהודה|יהוד|קרית אונו|קריית אונו|גבעת שמואל|אזור|גני תקווה",
               {"5000", "8600", "6300", "6100", "6600", "6200", "8300", "7900"}),
    "sharon": (r"נתניה|כפר סבא|כפ\"ס|רעננה|הרצלי?ה|הוד השרון|רמת השרון|אבן יהודה|כפר יונה|קדימה|צורן|תל מונד|פרדסיה|רמת ?השרון",
               {"7400", "6900", "8700", "6400", "9700"}),
    "south": (r"באר שבע|ב\"ש|אשדוד|אשקלון|קרית גת|קריית גת|נתיבות|אופקים|שדרות|דימונה|ערד|אילת|ירוחם|רהט|מצפה רמון|קרית מלאכי|יבנה",
              {"9000", "70", "7100", "2630", "246", "31", "1031", "2200", "2560", "2600", "831", "1161", "99", "1034", "2660"}),
}
SEL_FILE = DATA / "discover" / "stores_selected.json"


def _region(st: dict) -> str | None:
    import re
    text = " ".join(str(st.get(k) or "") for k in ("name", "city", "address"))
    code = str(st.get("city") or "").strip()
    if code.isdigit():  # a CBS locality code is unambiguous; the address text is not ("שדרות ירושלים" in Jaffa)
        return next((reg for reg, (_, codes) in REGIONS.items() if code in codes), None)
    for reg, (pat, _) in REGIONS.items():
        if re.search(pat, text):
            return reg
    return None


def store_list(ch: dict, ad) -> list[int]:
    """Stores sampled for a chain: the configured list, or (auto_regions) the main store plus the
    largest store in each of Jerusalem / north / south, chosen once from the chain's Stores file and
    then pinned in data/discover/stores_selected.json so the panel of stores stays fixed."""
    main = int(ch["store_id"])
    if ch.get("store_ids"):
        return [int(x) for x in ch["store_ids"]]
    if not ch.get("auto_regions"):
        return [main]
    sel = json.loads(SEL_FILE.read_text(encoding="utf-8")) if SEL_FILE.exists() else {}
    # re-select when an old pin has fewer than the 5 geographically spread stores we now sample
    if ch["chain"] in sel and len(sel[ch["chain"]]) >= 5:
        return [int(x) for x in sel[ch["chain"]]]
    try:
        _, stores = with_budget(300, download_kind, ad, "Stores", 0)
        sizes = {}
        for f in with_budget(300, ad.list_files, "PriceFull"):
            try:
                sizes[f["store_id"]] = max(sizes.get(f["store_id"], 0), float(str(f.get("size") or 0).split()[0]))
            except ValueError:
                pass
        sdf = pd.DataFrame(stores)
        sdf["region"] = [_region(r) for r in stores]
        sdf["pricefull_size"] = sdf.store_id.map(sizes)
        (DATA / "discover").mkdir(parents=True, exist_ok=True)
        sdf.to_csv(DATA / "discover" / f"{ch['chain']}_stores.csv", index=False, encoding="utf-8-sig")
        chosen = [main]
        main_reg = sdf.loc[sdf.store_id == main, "region"]
        main_reg = main_reg.iloc[0] if len(main_reg) else None
        for reg in REGIONS:
            if len(chosen) >= 5:  # main + 4 regions = 5 stores in geographic spread
                break
            if reg == main_reg:  # the main store already covers this area
                continue
            c = sdf[(sdf.region == reg) & sdf.pricefull_size.notna() & (sdf.store_id != main)]
            if len(c):
                chosen.append(int(c.sort_values("pricefull_size").iloc[-1].store_id))
        sel[ch["chain"]] = chosen
        SEL_FILE.write_text(json.dumps(sel, ensure_ascii=False, indent=1), encoding="utf-8")
        log(f"{ch['chain']}: sampled stores {chosen}")
        return chosen
    except Exception as e:  # noqa
        log(f"{ch['chain']}: store selection FAILED ({e}); main store only this run")
        return [main]


# --------------------------------------------------------------------------- daily
def _write_gz_csv(df: pd.DataFrame, fn: Path):
    """gzip with a fixed header time, so re-writing identical data gives identical bytes (no git diff)."""
    fn.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        gz.write(df.to_csv(index=False).encode("utf-8"))
    fn.write_bytes(buf.getvalue())


def wide_obs(name: str, store: int, day, df: pd.DataFrame) -> pd.DataFrame:
    """Every CPI-food item of one store on one day; new items are added to data/wide/items_<chain>.csv."""
    cls = [classify(n, w, b) for n, w, b in zip(df["name"], df["is_weighted"], df["barcode"])]
    df = df.assign(group=[c[0] if c else None for c in cls], cbs_code=[c[1] if c else 0 for c in cls])
    df = df[(df.cbs_code > 0) & (df.price > 0)].copy()
    df["cbs_code"] = df.cbs_code.astype(int)
    # item dictionary per chain: barcode -> name, sub-item (first time seen; old rows are never rewritten)
    ifn = DATA / "wide" / f"items_{name}.csv"
    ifn.parent.mkdir(parents=True, exist_ok=True)
    known = set(pd.read_csv(ifn, dtype={"barcode": str}, usecols=["barcode"]).barcode) if ifn.exists() else set()
    new = df[~df.barcode.isin(known)].drop_duplicates("barcode")
    if len(new):
        add = pd.DataFrame({"barcode": new.barcode, "name": new["name"], "group": new["group"], "cbs_code": new.cbs_code.astype(int),
                            "is_weighted": pd.to_numeric(new.is_weighted, errors="coerce").fillna(0).astype(int), "first_seen": day.isoformat()})
        add.to_csv(ifn, mode="a", header=not ifn.exists(), index=False, encoding="utf-8")
    obs = df[["barcode", "price", "promo_price", "promo_min_qty"]].copy()
    obs.insert(0, "store_id", int(store))
    obs["promo_min_qty"] = pd.to_numeric(obs["promo_min_qty"], errors="coerce")
    return obs


def write_wide(name: str, day, parts: list[pd.DataFrame]) -> None:
    """One file per chain and day, all sampled stores, sorted by barcode so the stores compress together."""
    obs = pd.concat(parts, ignore_index=True).sort_values(["barcode", "store_id"])
    _write_gz_csv(obs.round(3), DATA / "wide" / day.strftime("%Y-%m") / f"{day.isoformat()}_{name}.csv.gz")


def mode_daily(ads, on, only: set | None = None):
    """only: collect just these chains (the Carrefour run on Guy's PC). Without it, chains marked
    "where": "local" in config.json are skipped: GitHub's servers cannot reach them."""
    basket = pd.read_csv(ROOT / "collector" / "basket.csv", dtype={"barcode": str, "cbs_code": str})
    basket["barcode"] = basket["barcode"].str.strip()
    obs_all = []
    status = {"date": on.isoformat(), "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "chains": {}}
    chains = [c for c in CFG["chains"] if (c["chain"] in only if only else c.get("where") != "local")]
    for ch in chains:
        name, main = ch["chain"], ch.get("store_id")
        if main is None:
            continue
        ad = ads[name]
        bk = basket[basket.chain == name]
        st_status = {}
        wide_parts: dict = {}
        for store in store_list(ch, ad):
            try:
                fp, prices = with_budget(600, download_kind, ad, "PriceFull", store)
                pf, promos = with_budget(600, download_kind, ad, "PromoFull", store)
                day = file_date(fp["name"]) if fp else None
                day = day or on
                df = effective_prices(prices, promos, day)
                wobs = wide_obs(name, store, day, df)
                wide_parts.setdefault(day, []).append(wobs)
                n_wide = len(wobs)
                st_status[str(store)] = {"ok": True, "date": day.isoformat(), "price_file": fp["name"] if fp else None,
                                         "items": n_wide}
                if int(store) != int(main):
                    continue
                # the original fixed basket, main store only
                n_active = sum(1 for p in promos if promo_active(p, day))
                n_open = sum(1 for p in promos if promo_active(p, day) and promo_open_to_all(p))
                bset = set(bk["barcode"])
                dbg = {"promos": len(promos), "active": n_active, "open_to_all": n_open,
                       "basket_hits": sum(1 for p in promos if p["barcode"] in bset),
                       "sample": [{k: p.get(k) for k in ("promo_desc", "start", "end", "clubs", "is_coupon", "min_qty", "discounted_price", "discount_rate", "barcode")} for p in promos[:6]]}
                (DATA / "discover").mkdir(parents=True, exist_ok=True)
                (DATA / "discover" / f"{name}_promo_debug.json").write_text(json.dumps(dbg, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
                m = bk.merge(df, on="barcode", how="left", suffixes=("", "_file"))
                m.insert(0, "date", day.isoformat())
                m["store_id"] = store
                m["source_file"] = fp["name"] if fp else ""
                m["promo_file"] = pf["name"] if pf else ""
                m["found"] = m["price"].notna().astype(int)
                obs_all.append(m)
                status["chains"][name] = {
                    "ok": True, "date": day.isoformat(),
                    "price_file": fp["name"] if fp else None, "promo_file": pf["name"] if pf else None,
                    "basket_items": int(len(bk)), "found": int(m["found"].sum()), "on_promo": int(m["promo_price"].notna().sum()),
                }
            except Exception as e:  # noqa
                log(f"{name} store {store}: daily FAILED {e}")
                traceback.print_exc()
                st_status[str(store)] = {"ok": False, "error": str(e)[:300]}
                if int(store) == int(main):
                    status["chains"][name] = {"ok": False, "error": str(e)[:300]}
        for day, parts in wide_parts.items():
            write_wide(name, day, parts)
        status["chains"].setdefault(name, {"ok": False})["stores"] = st_status
    # a local run writes only its own files, so its push never conflicts with GitHub's daily run
    sfx = "_" + "_".join(sorted(only)) if only else ""
    (DATA / f"latest{sfx}.json").write_text(json.dumps(status, ensure_ascii=False, indent=1), encoding="utf-8")
    if not obs_all:
        raise SystemExit("no chain succeeded")
    obs = pd.concat(obs_all, ignore_index=True)
    cols = [
        "date", "chain", "store_id", "barcode", "cbs_code", "cbs_name", "group", "product_name", "name",
        "manufacturer", "quantity", "unit_of_measure", "unit_qty", "is_weighted", "price", "unit_price",
        "promo_price", "promo_min_qty", "promo_desc", "promo_id", "effective_price", "price_update", "found",
        "source_file", "promo_file",
    ]
    for c in cols:
        if c not in obs.columns:
            obs[c] = None
    obs = obs[cols]
    pdir = DATA / "prices"
    pdir.mkdir(parents=True, exist_ok=True)
    # one chain's file can be dated differently from another's (a run after midnight): write per month,
    # replacing only the (date, chain) pairs collected now, so a re-run is idempotent
    for ym, part in obs.groupby(obs["date"].str[:7]):
        fn = pdir / f"{ym}{sfx}.csv"
        if fn.exists():
            old = pd.read_csv(fn, dtype={"barcode": str, "cbs_code": str})
            done = set(zip(part["date"], part["chain"]))
            old = old[[(d, c) not in done for d, c in zip(old["date"], old["chain"])]]
            part = pd.concat([old, part], ignore_index=True)
        part.to_csv(fn, index=False, encoding="utf-8")
        log(f"daily: {fn.name} now {len(part)} rows")
    if only:
        log(json.dumps(status, ensure_ascii=False))
        return
    last = obs["date"].max()
    cov = (
        obs[obs["date"] == last]
        .groupby(["group", "cbs_code", "cbs_name", "chain"], as_index=False)
        .agg(items=("barcode", "size"), found=("found", "sum"), on_promo=("promo_price", lambda s: int(s.notna().sum())))
    )
    cov.to_csv(DATA / "coverage.csv", index=False, encoding="utf-8-sig")
    log(json.dumps(status, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, help="discover|catalog|daily, comma-separated for several")
    ap.add_argument("--date", help="override observation date YYYY-MM-DD")
    ap.add_argument("--chains", help="daily mode: collect only these chains (comma-separated)")
    a = ap.parse_args()
    on = datetime.strptime(a.date, "%Y-%m-%d").date() if a.date else today_il()
    ads = make_adapters(CFG)
    for mode in [m.strip() for m in a.mode.split(",") if m.strip()]:
        log(f"=== mode {mode} ===")
        if mode == "discover":
            mode_discover(ads)
        elif mode == "catalog":
            mode_catalog(ads, on)
        elif mode == "daily":
            mode_daily(ads, on, set(a.chains.split(",")) if a.chains else None)
        else:
            raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
