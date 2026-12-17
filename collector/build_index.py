"""
Build the food / fruit-veg price indicators and the tracking workbook from data/prices/*.csv.

Version 2 (17.12.2026) - what changed and why
---------------------------------------------
The first version priced every product at min(shelf, promotion) relative to its price on ONE base day
and averaged the daily index over the month. Against the CBS food item it signalled +3.6% (Oct) and
+2.1% (Nov) while the CPI printed +0.1% and +0.1%. Causes: the base day fell in the holiday promotion
period, ~60% of the promotions counted were multi-buy deals ("2 for", "second at 50%"), one chain
(Carrefour) dropped out mid-sample, and the fixed base carried all of that noise forward.

Method now
----------
1. Three price concepts per observation:
      shelf    - the list price                                   (HEADLINE)
      eff1     - min(shelf, promotion valid for a single unit, open to all)
      eff_all  - min(shelf, any open-to-all promotion incl. multi-buy up to 3 units)  (old definition)
2. Monthly matched model: a product (chain x barcode) enters month m only if it was observed on at
   least MIN_DAYS days in both m-1 and m. Its relative is mean price in m / mean price in m-1.
3. Sub-item (CBS code): geometric mean (Jevons) of the relatives, pooled over products and chains.
4. Basket: weighted geometric mean with the CBS weights -> month-on-month change. The index is the
   chain of these monthly links, so a chain or product that disappears cannot move it.
5. A bootstrap standard error (resampling products within sub-items) is reported with every number.
6. Daily series: chained day-on-day Jevons on products present on both days (for monitoring only), and
   a month-to-date table (current month so far vs the previous full month, matched products).
"""
from __future__ import annotations
import glob
import json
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
CONCEPTS = {"shelf": "מחיר מדף", "eff1": "כולל מבצע ליחידה אחת", "eff_all": "כולל כל המבצעים"}
GNAME = {"food": "מזון (ללא פו\"ר)", "fv": "פירות וירקות"}


def load_prices() -> pd.DataFrame:
    fs = sorted(glob.glob(str(DATA / "prices" / "*.csv")))
    if not fs:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f, dtype={"barcode": str, "cbs_code": str}) for f in fs], ignore_index=True)
    df = df[df["found"] == 1].copy()
    df["date"] = pd.to_datetime(df["date"])
    df["shelf"] = pd.to_numeric(df["price"], errors="coerce")
    promo = pd.to_numeric(df["promo_price"], errors="coerce")
    minq = pd.to_numeric(df["promo_min_qty"], errors="coerce").fillna(1)
    df["eff_all"] = np.fmin(df["shelf"], promo)
    df["eff1"] = np.where(minq <= 1, np.fmin(df["shelf"], promo), df["shelf"])
    df["eff"] = df["eff_all"]
    df = df[df["shelf"] > 0]
    df["ym"] = df["date"].dt.strftime("%Y-%m")
    df["key"] = df["chain"] + "|" + df["barcode"]
    return df


def _aggregate(rel: pd.DataFrame) -> float:
    """rel: columns cbs_code, lr (log relative). Weighted geometric mean of sub-item Jevons, in %."""
    s = rel.groupby("cbs_code")["lr"].mean()
    s = s[[c for c in s.index if c in W]]
    if s.empty:
        return np.nan
    w = np.array([W[c] for c in s.index], float)
    return float(np.exp((w * s.values).sum() / w.sum()) - 1) * 100


def _boot_se(rel: pd.DataFrame, n: int = 200, seed: int = 7) -> float:
    rng = np.random.default_rng(seed)
    groups = [(c, g["lr"].values) for c, g in rel.groupby("cbs_code") if c in W]
    if not groups:
        return np.nan
    w = np.array([W[c] for c, _ in groups], float)
    out = []
    for _ in range(n):
        m = np.array([rng.choice(v, len(v)).mean() for _, v in groups])
        out.append(np.exp((w * m).sum() / w.sum()) - 1)
    return float(np.std(out)) * 100


def matched_pairs(df: pd.DataFrame, m0: str, m1: str, col: str, min0: int, min1: int) -> pd.DataFrame:
    a = df[df.ym == m0].groupby("key")[col].agg(["mean", "count"])
    b = df[df.ym == m1].groupby("key")[col].agg(["mean", "count"])
    j = a.join(b, lsuffix="0", rsuffix="1", how="inner")
    j = j[(j.count0 >= min0) & (j.count1 >= min1) & (j.mean0 > 0) & (j.mean1 > 0)].copy()
    j["lr"] = np.log(j.mean1 / j.mean0)
    meta = df.drop_duplicates("key").set_index("key")[["group", "cbs_code", "chain", "product_name"]]
    return j.join(meta)


def monthly_table(df: pd.DataFrame):
    """Month-on-month change per group and price concept, with pairs, SE and promotion statistics."""
    months = sorted(df.ym.unique())
    last = months[-1]
    days_in = df.groupby("ym")["date"].nunique()
    rows, subs = [], []
    for m0, m1 in zip(months[:-1], months[1:]):
        full1 = not (m1 == last and days_in[m1] < 25)
        min0 = min(MIN_DAYS, max(1, int(days_in[m0] // 2)))
        min1 = MIN_DAYS if full1 else MIN_DAYS_CUR
        for grp in ("food", "fv"):
            r = {"ym": m1, "group": grp, "days": int(days_in[m1]), "days_prev": int(days_in[m0]), "full_month": full1}
            for col in CONCEPTS:
                j = matched_pairs(df, m0, m1, col, min0, min1)
                j = j[j.group == grp]
                r[col] = _aggregate(j)
                r[col + "_se"] = _boot_se(j)
                if col == "shelf":
                    r["pairs"] = len(j)
                    r["chains"] = j.chain.nunique()
                    r["changed_pct"] = float((j.lr.abs() > 0.005).mean() * 100) if len(j) else np.nan
                for c, g in j.groupby("cbs_code"):
                    subs.append({"ym": m1, "group": grp, "cbs_code": c, "concept": col, "mom": float(np.exp(g.lr.mean()) - 1) * 100, "n": len(g)})
            d1 = df[(df.ym == m1) & (df.group == grp)]
            r["promo_share1"] = float((d1.eff1 < d1.shelf - 1e-9).mean() * 100)
            r["promo_share_all"] = float((d1.eff_all < d1.shelf - 1e-9).mean() * 100)
            r["avg_discount_all"] = float((d1.eff_all / d1.shelf - 1).mean() * 100)
            rows.append(r)
    mt = pd.DataFrame(rows)
    for col in CONCEPTS:  # chained index, first month = 100
        mt[col + "_index"] = mt.groupby("group")[col].transform(lambda s: 100 * (1 + s.fillna(0) / 100).cumprod())
    return mt, pd.DataFrame(subs)


def daily_chained(df: pd.DataFrame) -> pd.DataFrame:
    """Day-on-day Jevons on products present on both days, chained. Monitoring only."""
    dates = sorted(df["date"].unique())
    rows = []
    level = {(g, c): 100.0 for g in ("food", "fv") for c in CONCEPTS}
    for g in ("food", "fv"):
        rows.append({"date": dates[0], "group": g, **{c: 100.0 for c in CONCEPTS}})
    piv = {c: df.pivot_table(index="key", columns="date", values=c, aggfunc="mean") for c in CONCEPTS}
    meta = df.drop_duplicates("key").set_index("key")[["group", "cbs_code"]]
    for d0, d1 in zip(dates[:-1], dates[1:]):
        for g in ("food", "fv"):
            r = {"date": d1, "group": g}
            for c in CONCEPTS:
                p = piv[c][[d0, d1]].dropna()
                p = p[(p[d0] > 0) & (p[d1] > 0)]
                j = meta.loc[p.index].copy()
                j["lr"] = np.log(p[d1] / p[d0]).values
                ch = _aggregate(j[j.group == g])
                level[(g, c)] *= 1 + (0 if np.isnan(ch) else ch) / 100
                r[c] = level[(g, c)]
            rows.append(r)
    return pd.DataFrame(rows).sort_values(["group", "date"])


def month_to_date(df: pd.DataFrame) -> pd.DataFrame:
    """Current month so far (up to each day) vs the previous full month, matched products."""
    months = sorted(df.ym.unique())
    if len(months) < 2:
        return pd.DataFrame()
    m0, m1 = months[-2], months[-1]
    cur = df[df.ym == m1]
    prev = df[df.ym == m0]
    rows = []
    for dt in sorted(cur["date"].unique()):
        part = pd.concat([prev, cur[cur["date"] <= dt]])
        nd = part[part.ym == m1]["date"].nunique()
        for g in ("food", "fv"):
            r = {"date": dt, "group": g, "days": nd}
            for c in ("shelf", "eff1"):
                j = matched_pairs(part, m0, m1, c, MIN_DAYS, min(MIN_DAYS_CUR, nd))
                r[c] = _aggregate(j[j.group == g])
            rows.append(r)
    return pd.DataFrame(rows)


def collection_status(df: pd.DataFrame) -> pd.DataFrame:
    basket = pd.read_csv(ROOT / "collector" / "basket.csv", dtype={"barcode": str})
    last = df["date"].max()
    win = pd.date_range(last - pd.Timedelta(days=29), last)
    rows = []
    for ch in sorted(basket.chain.unique()):
        d = df[df.chain == ch]
        seen = set(d["date"])
        rows.append({
            "רשת": ch,
            "יום אחרון שנאסף": d["date"].max().strftime("%Y-%m-%d") if len(d) else "אין נתונים",
            "ימים חסרים ב-30 הימים האחרונים": int(sum(x not in seen for x in win)),
            "מוצרים בסל": int((basket.chain == ch).sum()),
            "נמצאו ביום האחרון": int(d[d["date"] == last]["barcode"].nunique()) if len(d) else 0,
            "מצב": "תקין" if len(d) and d["date"].max() == last else "לא נאסף ביום האחרון",
        })
    return pd.DataFrame(rows)


def build_workbook(df, mt, subs, daily, mtd, status):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils.dataframe import dataframe_to_rows

    wb = Workbook()
    hdr = Font(bold=True, color="FFFFFF")
    fill = PatternFill("solid", fgColor="2F5597")
    gname = GNAME

    def sheet(title, dfin, note=None, freeze="A2"):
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
        from openpyxl.utils import get_column_letter
        for j, c in enumerate(dfin.columns, 1):
            body = dfin.iloc[:, j - 1].astype(str).head(200).tolist()
            L = max([len(str(c))] + [len(str(x)) for x in body])
            ws.column_dimensions[get_column_letter(j)].width = min(max(L + 2, 10), 46)
        return ws

    wb.remove(wb.active)
    last_day = pd.to_datetime(df["date"].max()).strftime("%d/%m/%Y")

    # השוואה חודשית (the headline table)
    m = mt.copy()
    mm = pd.DataFrame({
        "חודש": m["ym"], "קבוצה": m["group"].map(gname),
        "מחיר מדף % (ראשי)": m["shelf"], "טעות דגימה ±": m["shelf_se"],
        "כולל מבצע ליחידה %": m["eff1"], "טעות ±": m["eff1_se"],
        "כולל כל המבצעים %": m["eff_all"], "טעות  ±": m["eff_all_se"],
        "מוצרים תואמים": m["pairs"], "רשתות": m["chains"], "% ששינו מחיר מדף": m["changed_pct"],
        "% במבצע ליחידה": m["promo_share1"], "% במבצע כלשהו": m["promo_share_all"], "הנחה ממוצעת %": m["avg_discount_all"],
        "ימים בחודש": m["days"], "חודש מלא": m["full_month"].map({True: "כן", False: "חלקי"}),
    })
    sheet("השוואה חודשית", mm.round(2),
          note="שינוי חודשי במוצרים תואמים (ממוצע מחיר חודשי מול החודש הקודם). המדד הראשי הוא מחיר המדף. חודש חלקי = מתחילת החודש עד היום האחרון שנאסף.")

    # מהחודש עד היום
    if len(mtd):
        t = mtd.pivot(index="date", columns="group", values=["shelf", "eff1"]).reset_index()
        t.columns = ["תאריך"] + [f"{gname[g]} - {CONCEPTS[c]} %" for c, g in t.columns[1:]]
        t["תאריך"] = pd.to_datetime(t["תאריך"]).dt.strftime("%Y-%m-%d")
        sheet("מתחילת החודש", t.round(2), note="החודש הנוכחי עד כל יום מול ממוצע החודש הקודם כולו, מוצרים תואמים. זו האינדיקציה המתעדכנת לחודש.")

    # מדד יומי (monitoring)
    dw = daily.pivot(index="date", columns="group", values=["shelf", "eff1"]).reset_index()
    dw.columns = ["תאריך"] + [f"{gname[g]} - {CONCEPTS[c]}" for c, g in dw.columns[1:]]
    dw["תאריך"] = pd.to_datetime(dw["תאריך"]).dt.strftime("%Y-%m-%d")
    sheet("מדד יומי", dw.round(3), note="מדד יומי משורשר (100 = היום הראשון): שינוי יומי במוצרים שנצפו בשני הימים. למעקב בלבד; האינדיקציה למדד היא בגיליון 'השוואה חודשית'.")

    # תת-סעיפים: last two months, shelf and single-unit promo
    if len(subs):
        months = sorted(subs.ym.unique())[-2:]
        sp = subs[subs.ym.isin(months) & subs.concept.isin(["shelf", "eff1"])].copy()
        wide = sp.pivot_table(index=["group", "cbs_code"], columns=["ym", "concept"], values="mom").reset_index()
        wide.columns = ["group", "cbs_code"] + [f"{ym} {CONCEPTS[c]} %" for ym, c in wide.columns[2:]]
        n = sp[sp.concept == "shelf"].groupby(["cbs_code"])["n"].last()
        wide.insert(2, "תת-סעיף", wide["cbs_code"].map(NAMES))
        wide.insert(3, "משקל ‰", wide["cbs_code"].map(W))
        wide.insert(4, "מוצרים תואמים", wide["cbs_code"].map(n))
        wide["group"] = wide["group"].map(gname)
        wide = wide.rename(columns={"group": "קבוצה", "cbs_code": "קוד"})
        sheet("תת-סעיפים", wide.round(2), note="שינוי חודשי לפי תת-סעיף בשני החודשים האחרונים. במדגם קטן תת-סעיף בודד אינו אמין; המספר המצרפי אמין יותר.")

    # מצב איסוף
    sheet("מצב איסוף", status, note=f"מצב האיסוף ליום {last_day}. רשת שלא נאספה ביום האחרון מסומנת, וריצת האיסוף נכשלת כדי שתישלח התראה.")

    # כיסוי
    cov = (df[df.date == df.date.max()].groupby(["group", "cbs_code", "cbs_name", "chain"])
           .agg(מוצרים=("barcode", "nunique"), במבצע=("eff_all", lambda s: 0)).reset_index())
    last = df[df.date == df.date.max()]
    onp = last[last.eff_all < last.shelf - 1e-9].groupby(["cbs_code", "chain"])["barcode"].nunique()
    cov["במבצע"] = [int(onp.get((c, ch), 0)) for c, ch in zip(cov.cbs_code, cov.chain)]
    cov.columns = ["קבוצה", "קוד", "תת-סעיף", "רשת", "מוצרים", "במבצע"]
    sheet("כיסוי", cov, note="מספר מוצרים שנמצאו וכמה מהם במבצע פתוח לכל, לפי רשת ותת-סעיף, ליום האחרון.")

    # בסיס נתונים
    raw = df[["date", "chain", "group", "cbs_code", "cbs_name", "product_name", "barcode",
              "shelf", "promo_price", "promo_min_qty", "eff1", "eff_all"]].copy()
    raw["date"] = raw["date"].dt.strftime("%Y-%m-%d")
    raw.columns = ["תאריך", "רשת", "קבוצה", "קוד", "תת-סעיף", "מוצר", "ברקוד", "מחיר מדף", "מחיר מבצע", "כמות מינימום למבצע",
                   "מחיר כולל מבצע ליחידה", "מחיר כולל כל המבצעים"]
    sheet("בסיס נתונים", raw, note="כל התצפיות היומיות. מבצע ליחידה = מבצע פתוח לכל שאינו מותנה בקניית יותר מיחידה אחת.")

    # הסל
    basket = pd.read_csv(ROOT / "collector" / "basket.csv", dtype={"barcode": str})
    basket = basket[["group", "cbs_code", "cbs_name", "product_name", "barcode", "brand", "chain", "kind"]]
    basket.columns = ["קבוצה", "קוד", "תת-סעיף", "מוצר", "ברקוד", "מותג", "רשת", "סוג"]
    sheet("הסל", basket, note="הרכב הסל.")

    # מתודולוגיה
    ws = wb.create_sheet("מתודולוגיה"); ws.sheet_view.rightToLeft = True
    meth = [
        "מעקב מחירי מזון יומי — אינדיקציה מקדימה למדד המחירים לצרכן (שיטה מעודכנת, 17.12.2026)",
        "",
        "מקור: קבצי שקיפות המחירים היומיים (חוק שקיפות המחירים). סניף קבוע לכל רשת.",
        "המדד הראשי: מחיר המדף. לצדו שני מדדי מבצעים: מבצע ליחידה אחת (פתוח לכל, בלי תנאי כמות) וכל המבצעים (כולל '2 ב-' ו'השני ב-50%').",
        "למה: בגרסה הראשונה המחיר היה המינימום בין מדף לכל מבצע, מול יום בסיס אחד (16.9.2026, בתקופת מבצעי החגים). המדד הראה 3.6%+ באוקטובר ו-2.1%+ בנובמבר, והלמ\"ס פרסמה 0.1%+ ו-0.1%+.",
        "",
        "שיטת החישוב:",
        "1. מוצר (רשת × ברקוד) נכנס לחישוב החודש רק אם נצפה לפחות 8 ימים בחודש הזה ובחודש הקודם (3 ימים בחודש שעוד לא הסתיים).",
        "2. לכל מוצר: ממוצע המחיר בחודש חלקי ממוצע המחיר בחודש הקודם.",
        "3. תת-סעיף: ממוצע גאומטרי של יחסי המוצרים, מכל הרשתות יחד.",
        "4. הסל: ממוצע גאומטרי משוקלל במשקולות הלמ\"ס. רשת או מוצר שנעלמים אינם מזיזים את המדד.",
        "5. טעות דגימה: סטיית תקן בדגימה חוזרת של המוצרים בתוך כל תת-סעיף. מספר שקטן מטעות הדגימה שלו אינו איתות.",
        "",
        "פרשנות: גיליון 'השוואה חודשית' הוא האינדיקציה למדד; 'מתחילת החודש' מעדכן אותה כל יום; 'מדד יומי' למעקב בלבד.",
        "מגבלות: הסל קטן (2–3 ברקודים לתת-סעיף) ומוטה למותגים ארוזים. ארוחות בחוץ (31.7‰) אינן נדגמות. פו\"ר: סל קבוע שאינו תופס חילופי עונה.",
    ]
    for i, line in enumerate(meth, 1):
        c = ws.cell(i, 1, line)
        if i == 1:
            c.font = Font(bold=True, size=13)
        elif line.endswith(":") or line.startswith(("מקור", "המדד", "למה", "פרשנות", "מגבלות")):
            c.font = Font(bold=True)
    ws.column_dimensions["A"].width = 150

    order = ["השוואה חודשית", "מתחילת החודש", "מדד יומי", "תת-סעיפים", "מצב איסוף", "כיסוי", "בסיס נתונים", "הסל", "מתודולוגיה"]
    wb._sheets.sort(key=lambda s: order.index(s.title) if s.title in order else 99)
    fn = OUT / "מעקב מחירי מזון.xlsx"
    wb.save(fn)
    return fn


if __name__ == "__main__":
    df = load_prices()
    if df.empty:
        print("no price data yet"); raise SystemExit
    mt, subs = monthly_table(df)
    daily = daily_chained(df)
    mtd = month_to_date(df)
    status = collection_status(df)
    fn = build_workbook(df, mt, subs, daily, mtd, status)
    daily.to_csv(DATA / "index_daily.csv", index=False, encoding="utf-8-sig")
    mt.to_csv(DATA / "index_monthly.csv", index=False, encoding="utf-8-sig")
    print("days:", df["date"].nunique())
    print(mt[["ym", "group", "shelf", "shelf_se", "eff1", "eff1_se", "eff_all", "eff_all_se", "pairs", "chains"]].round(2).to_string(index=False))
    print(status.to_string(index=False))
    print("workbook ->", fn)
