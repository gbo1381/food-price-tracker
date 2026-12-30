"""
Chain adapters for the Israeli price-transparency files (חוק שקיפות המחירים).

Each adapter exposes:
    list_files(kind)  -> list of dicts {name, url, store_id, store_name, size, updated}
                         kind in {"PriceFull", "PromoFull", "Stores"}
    fetch(url)        -> bytes (raw file, may be gz / zip / xml)

Parsing helpers (parse_prices / parse_promos) are chain-agnostic: all chains use the
same government XML schema with small case/field variations.
"""
from __future__ import annotations

import gzip
import io
import json
import os
import random
import re
import time
import zipfile
from datetime import datetime, date
from typing import Iterable

import requests
from lxml import etree

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) food-price-tracker/1.0 (research; CPI nowcast)"}
TIMEOUT = 90


def _session(retries: int = 4) -> requests.Session:
    """Session that retries timeouts, dropped connections and 5xx answers with a growing pause
    (5, 10, 20, 40 s). Shufersal's listing page times out on some mornings; one retry is usually enough."""
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    s = requests.Session()
    s.headers.update(UA)
    retry = Retry(total=retries, connect=retries, read=retries, status=retries, backoff_factor=5,
                  status_forcelist=(429, 500, 502, 503, 504), allowed_methods=None, raise_on_status=False)
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.mount("http://", HTTPAdapter(max_retries=retry))
    return s


# --------------------------------------------------------------------------- decoding
def decode_payload(raw: bytes) -> bytes:
    """Return XML bytes from gz / zip / plain payload."""
    if raw[:2] == b"\x1f\x8b":
        return gzip.decompress(raw)
    if raw[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            names = [n for n in z.namelist() if not n.endswith("/")]
            return z.read(names[0])
    return raw


def _txt(el, *names, default=None):
    """Case-insensitive child text lookup."""
    if el is None:
        return default
    lower = {c.tag.lower(): c for c in el if isinstance(c.tag, str)}
    for n in names:
        c = lower.get(n.lower())
        if c is not None and c.text is not None:
            return c.text.strip()
    return default


def _iter(el, name) -> Iterable:
    name = name.lower()
    for c in el.iter():
        if isinstance(c.tag, str) and c.tag.lower() == name:
            yield c


def kind_store_from_name(fname: str):
    """Return (kind, store_id) from a transparency file name.

    Two published structures share the same field order:
      <Kind><chainid>-<subchain>-<store>-<YYYYMMDD>-<HHMMSS>   (5 dash-parts, "new")
      <Kind><chainid>-<store>-<YYYYMMDD>-<HHMMSS>              (4 dash-parts, "old")
    The kind prefix is stripped first so the leading chain id is a pure number.
    """
    m = re.match(r"(PriceFull|PromoFull|Price|Promo|Stores)(.+?)\.(?:gz|xml|zip)$", fname, re.I)
    if not m:
        m = re.match(r"(PriceFull|PromoFull|Price|Promo|Stores)(.+)$", fname, re.I)
        if not m:
            return None, None
    kind = m.group(1)
    parts = m.group(2).split("-")
    nums = [p for p in parts if p.isdigit()]
    # nums = [chainid, (subchain,) store, date, time]; store is the one before the 8-digit date
    date_idx = next((i for i, p in enumerate(nums) if len(p) == 8 and p.startswith("2")), None)
    if date_idx is not None and date_idx >= 1:
        return kind, int(nums[date_idx - 1])
    if len(nums) >= 3:
        return kind, int(nums[-3])
    return kind, None


def _f(x, default=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def parse_prices(xml_bytes: bytes) -> list[dict]:
    root = etree.fromstring(xml_bytes, parser=etree.XMLParser(recover=True, huge_tree=True))
    out = []
    for it in _iter(root, "Item"):
        code = _txt(it, "ItemCode")
        if not code:
            continue
        out.append(
            {
                "barcode": code.strip(),
                "name": _txt(it, "ItemName", "ItemNm", default=""),
                "manufacturer": _txt(it, "ManufacturerName", "ManufactureName", default=""),
                "manuf_desc": _txt(it, "ManufacturerItemDescription", default=""),
                "unit_qty": _txt(it, "UnitQty", default=""),
                "quantity": _f(_txt(it, "Quantity")),
                "unit_of_measure": _txt(it, "UnitOfMeasure", default=""),
                "is_weighted": _txt(it, "bIsWeighted", "BisWeighted", default="0"),
                "qty_in_package": _txt(it, "QtyInPackage", default=""),
                "price": _f(_txt(it, "ItemPrice")),
                "unit_price": _f(_txt(it, "UnitOfMeasurePrice")),
                "allow_discount": _txt(it, "AllowDiscount", default=""),
                "status": _txt(it, "ItemStatus", "ItemType", default=""),
                "price_update": _txt(it, "PriceUpdateDate", default=""),
            }
        )
    return out


def parse_stores(xml_bytes: bytes) -> list[dict]:
    """Stores file -> [{store_id, name, city, address, subchain}] (field names vary by chain)."""
    root = etree.fromstring(xml_bytes, parser=etree.XMLParser(recover=True, huge_tree=True))
    out = []
    for st in _iter(root, "Store"):
        sid = _txt(st, "StoreId", "StoreID")
        if not sid or not sid.strip().isdigit():
            continue
        out.append({
            "store_id": int(sid),
            "name": _txt(st, "StoreName", default=""),
            "city": _txt(st, "City", default=""),
            "address": _txt(st, "Address", default=""),
            "subchain": _txt(st, "SubChainName", "SubChainId", default=""),
        })
    return out


def file_date(fname: str):
    """Date embedded in a transparency file name (…-YYYYMMDD-HHMMSS…), or None."""
    m = re.search(r"-(20\d{6})(?:-?\d{4,6})?", fname or "")
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%Y%m%d").date()
    except ValueError:
        return None


def _parse_dt(s: str | None):
    if not s:
        return None
    s = s.strip()
    s = s.split(".")[0]  # drop fractional seconds (2026-09-16T00:00:00.000)
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(s[:19])
    except ValueError:
        return None


def _direct_text(el, *names, default=None):
    """Text of a direct child (not descendant), case-insensitive, first match."""
    if el is None:
        return default
    low = {n.lower() for n in names}
    for c in el:
        if isinstance(c.tag, str) and c.tag.lower() in low and c.text is not None:
            return c.text.strip()
    return default


def parse_promos(xml_bytes: bytes) -> list[dict]:
    """Flatten promotions to one row per (promotion, item).

    Handles the observed variants: reward fields (MinQty/DiscountedPrice/DiscountRate/RewardType)
    may sit on the Promotion or on each PromotionItem; dates are PromotionStart/EndDate(Time);
    clubs are ClubId/ClubID with values like '0 - כלל הלקוחות'.
    """
    root = etree.fromstring(xml_bytes, parser=etree.XMLParser(recover=True, huge_tree=True))
    rows = []
    for pr in _iter(root, "Promotion"):
        clubs = [c.text.strip() for c in pr.iter() if isinstance(c.tag, str) and c.tag.lower() in ("clubid",) and c.text]
        base = {
            "promo_id": _direct_text(pr, "PromotionId", "PromotionID"),
            "promo_desc": _direct_text(pr, "PromotionDescription", default=""),
            "start": _direct_text(pr, "PromotionStartDate", "PromotionStartDateTime"),
            "end": _direct_text(pr, "PromotionEndDate", "PromotionEndDateTime"),
            "reward_type_p": _direct_text(pr, "RewardType"),
            "min_qty_p": _f(_direct_text(pr, "MinQty")),
            "discount_rate_p": _f(_direct_text(pr, "DiscountRate")),
            "discount_type": _direct_text(pr, "DiscountType"),
            "discounted_price_p": _f(_direct_text(pr, "DiscountedPrice")),
            "min_purchase": _f(_direct_text(pr, "MinPurchaseAmnt", "MinPurchaseAmount"), 0.0) or 0.0,
            "min_items_offered": _f(_direct_text(pr, "MinNoOfItemOfered", "MinNoOfItemOffered")),
            "clubs": ",".join(clubs),
            "is_coupon": _direct_text(pr, "AdditionalIsCoupon", "IsCoupon", default="0"),
            "is_total": _direct_text(pr, "AdditionalIsTotal", "IsTotal", default="0"),
            "min_basket": _f(_direct_text(pr, "AdditionalMinBasketAmount"), 0.0) or 0.0,
            "allow_multi": _direct_text(pr, "AllowMultipleDiscounts", default=""),
        }
        items = list(_iter(pr, "PromotionItem")) or list(_iter(pr, "Item"))
        for it in items:
            code = _direct_text(it, "ItemCode")
            if not code:
                continue
            r = dict(base)
            r["barcode"] = code.strip()
            r["is_gift"] = _direct_text(it, "IsGiftItem", default="0")
            # per-item reward fields override promotion-level
            r["min_qty"] = _f(_direct_text(it, "MinQty"), base["min_qty_p"]) or base["min_qty_p"] or 1.0
            r["max_qty"] = _f(_direct_text(it, "MaxQty"))
            r["discount_rate"] = _f(_direct_text(it, "DiscountRate"), base["discount_rate_p"])
            r["discounted_price"] = _f(_direct_text(it, "DiscountedPrice"), base["discounted_price_p"])
            r["discounted_price_per_mida"] = _f(_direct_text(it, "DiscountedPricePerMida"))
            r["reward_type"] = _direct_text(it, "RewardType", default=base["reward_type_p"])
            rows.append(r)
    return rows


def _club_is_all(c: str) -> bool:
    """A club token counts as 'all customers' iff its leading id is 0 (e.g. '0 - כלל הלקוחות')."""
    c = c.strip()
    if not c:
        return True
    lead = re.match(r"\s*(\d+)", c)
    return lead is not None and lead.group(1) == "0"


def promo_open_to_all(p: dict) -> bool:
    """CBS-style rule: promotion any consumer gets at the till, no club/coupon/basket condition."""
    clubs = [c for c in p["clubs"].split(",") if c.strip()]
    if clubs and not all(_club_is_all(c) for c in clubs):
        return False
    if str(p.get("is_coupon") or "0").strip() not in ("0", "false", "False"):
        return False
    if "קופון" in (p.get("promo_desc") or ""):
        return False
    if str(p.get("is_total") or "0").strip() not in ("0", "false", "False"):
        return False
    if (p.get("min_purchase") or 0) > 0 or (p.get("min_basket") or 0) > 0:
        return False
    if str(p.get("is_gift") or "0").strip() not in ("0", "false", "False", ""):
        return False
    if p.get("min_qty") and p["min_qty"] > 3:
        return False
    return True


def promo_unit_price(p: dict, shelf: float | None) -> float | None:
    """Per-unit price implied by a promotion. Returns None if it cannot be derived."""
    q = p["min_qty"] or 1.0
    dp = p["discounted_price"]
    rate = p["discount_rate"]
    dtype = (p["discount_type"] or "").strip()
    # percentage discount
    if dp is None and rate is not None and shelf:
        if dtype == "1" or rate <= 100:
            return round(shelf * (1 - rate / 100.0), 4) if rate <= 100 else None
        return None
    if dp is None:
        return None
    if q <= 1:
        return dp
    # q>1: files are inconsistent about whether DiscountedPrice is the total for q units
    # or the unit price. Disambiguate against the shelf price when available.
    if shelf:
        if dp / q <= shelf < dp * 1.05:  # total for q units
            return dp / q
        if dp <= shelf:  # already a unit price
            return dp
        return dp / q
    return dp / q


def promo_active(p: dict, on: date) -> bool:
    s, e = _parse_dt(p["start"]), _parse_dt(p["end"])
    if s and s.date() > on:
        return False
    if e and e.date() < on:
        return False
    return True


# --------------------------------------------------------------------------- Shufersal
class Shufersal:
    """prices.shufersal.co.il — HTML listing, files on Azure blob storage."""

    chain = "shufersal"
    BASE = "https://prices.shufersal.co.il"
    CAT = {"All": 0, "Price": 1, "PriceFull": 2, "Promo": 3, "PromoFull": 4, "Stores": 5}

    def __init__(self):
        self.s = _session()

    def list_files(self, kind: str, store_id: int = 0, max_pages: int = 60) -> list[dict]:
        out, page = [], 1
        seen_names = set()
        max_pages = 8 if store_id else max_pages  # a single store fits in a page or two
        while page <= max_pages:
            url = f"{self.BASE}/FileObject/UpdateCategory?catID={self.CAT[kind]}&storeId={store_id}&page={page}"
            r = self.s.get(url, timeout=TIMEOUT)
            r.raise_for_status()
            rows = re.findall(r"<tr[^>]*>(.*?)</tr>", r.text, flags=re.S | re.I)
            found = 0
            for row in rows:
                m = re.search(r'href="(https?://[^"]+\.(?:gz|xml|zip)[^"]*)"', row, flags=re.I)
                if not m:
                    continue
                cells = [re.sub(r"<[^>]+>", " ", c).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", row, flags=re.S | re.I)]
                href = m.group(1).replace("&amp;", "&")
                fname = href.split("/")[-1].split("?")[0]
                if fname in seen_names:
                    continue
                seen_names.add(fname)
                _, store = kind_store_from_name(fname)
                out.append(
                    {
                        "name": fname,
                        "url": href,
                        "store_id": store,
                        "store_name": next((c for c in cells if "-" in c and any("֐" <= ch <= "ת" for ch in c)), ""),
                        "size": next((c for c in cells if re.search(r"\d", c) and ("KB" in c or "MB" in c)), ""),
                        "updated": next((c for c in cells if re.search(r"\d{1,2}/\d{1,2}/\d{4}", c)), ""),
                    }
                )
                found += 1
            if found == 0:
                break
            page += 1
        # de-dup by name
        seen, uniq = set(), []
        for f in out:
            if f["name"] not in seen:
                seen.add(f["name"])
                uniq.append(f)
        return uniq

    def fetch(self, url: str) -> bytes:
        r = self.s.get(url, timeout=TIMEOUT)
        r.raise_for_status()
        return r.content


# --------------------------------------------------------------------------- publishedprices (Cerberus)
class PublishedPrices:
    """url.publishedprices.co.il — Rami Levy (RamiLevi), Tiv Taam (TivTaam) and others.
    Login with username, empty password."""

    BASE = "https://url.publishedprices.co.il"

    def __init__(self, chain: str, username: str, password: str = ""):
        self.chain = chain
        self.username = username
        self.password = password
        self.s = _session()
        self._logged = False

    def _csrf(self, html: str) -> str | None:
        m = re.search(r'name="csrftoken"\s+content="([^"]+)"', html) or re.search(r'csrftoken["\']?\s*[:=]\s*["\']([^"\']+)', html)
        return m.group(1) if m else None

    def _login_once(self):
        r = self.s.get(f"{self.BASE}/login", timeout=TIMEOUT)
        r.raise_for_status()
        tok = self._csrf(r.text)
        data = {"username": self.username, "password": self.password, "r": "", "csrftoken": tok or ""}
        r = self.s.post(f"{self.BASE}/login/user", data=data, timeout=TIMEOUT, allow_redirects=True)
        r.raise_for_status()
        r = self.s.get(f"{self.BASE}/file", timeout=TIMEOUT)
        r.raise_for_status()
        self.token = self._csrf(r.text)
        if not self.token:
            raise RuntimeError(f"{self.chain}: login failed (no csrf token after login)")
        self._logged = True

    def login(self, attempts: int = 5):
        """Log in, riding out the portal's intermittent refused/dropped connections.

        url.publishedprices.co.il often refuses or drops TCP connections for a few minutes at a time
        during the 02:00-07:00 publishing window (the GitHub runner then sees "Max retries exceeded ...
        NewConnectionError" on GET /login). The per-request urllib3 retry (~75 s) is too short for that,
        so wrap the whole login in a minute-scale retry with jitter. A fresh Session is used on each
        attempt so a half-open connection from a failed try is not reused."""
        last = None
        for i in range(attempts):
            try:
                self._login_once()
                return
            except Exception as e:  # noqa
                last = e
                self._logged = False
                self.s = _session()  # drop any poisoned connection pool
                if i < attempts - 1:
                    wait = min(30 * (i + 1), 90) + random.uniform(0, 15)  # 30,60,90,90s + jitter
                    time.sleep(wait)
        raise RuntimeError(f"{self.chain}: login failed after {attempts} attempts ({last})")

    def _raw_dir(self, kind: str = "") -> dict:
        data = {
            "sEcho": 1,
            "iColumns": 5,
            "sColumns": ",,,,",
            "iDisplayStart": 0,
            "iDisplayLength": 100000,
            "mDataProp_0": "fname",
            "mDataProp_1": "typeLabel",
            "mDataProp_2": "size",
            "mDataProp_3": "ftime",
            "mDataProp_4": "",
            "sSearch": kind,
            "bRegex": "false",
            "iSortingCols": 0,
            "cd": "/",
            "csrftoken": self.token,
        }
        r = self.s.post(f"{self.BASE}/file/json/dir", data=data, timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()

    def discover(self) -> dict:
        self.login()
        js = self._raw_dir("")
        rows = js.get("aaData", [])
        names = [(r.get("fname") or r.get("name")) for r in rows]
        return {
            "n_rows": len(rows),
            "sample_rows": rows[:8],
            "pricefull_names": [n for n in names if n and n.startswith("PriceFull")][:20],
            "promofull_names": [n for n in names if n and n.startswith("PromoFull")][:8],
        }

    _store_from_name = staticmethod(lambda fname: kind_store_from_name(fname))

    def list_files(self, kind: str, store_id=None) -> list[dict]:
        if not self._logged:
            self.login()
        js = self._raw_dir(kind)
        out = []
        for row in js.get("aaData", []):
            fname = row.get("fname") or row.get("name")
            if not fname:
                continue
            k, st = self._store_from_name(fname)
            if k != kind:
                continue
            if store_id is not None and st != int(store_id):
                continue
            out.append(
                {
                    "name": fname,
                    "url": f"{self.BASE}/file/d/{fname}",
                    "store_id": st,
                    "store_name": "",
                    "size": row.get("size", ""),
                    "updated": row.get("ftime", ""),
                }
            )
        return out

    def fetch(self, url: str) -> bytes:
        if not self._logged:
            self.login()
        r = self.s.get(url, timeout=TIMEOUT)
        r.raise_for_status()
        return r.content


# --------------------------------------------------------------------------- Carrefour (u-code platform)
class Carrefour:
    """prices.carrefour.co.il — u-code.net listing. Discovery-first: the adapter tries
    the known u-code JSON/HTML endpoints and falls back to scraping anchor tags."""

    chain = "carrefour"
    BASE = "https://prices.carrefour.co.il"

    def __init__(self):
        self.s = _session(retries=1)
        # prices.carrefour.co.il blocks GitHub's runner IPs; route only Carrefour through a proxy
        # (set the CARREFOUR_PROXY secret to an allowed, ideally Israeli, endpoint). Empty -> direct.
        proxy = os.environ.get("CARREFOUR_PROXY", "").strip()
        if proxy:
            self.s.proxies.update({"http": proxy, "https": proxy})

    def _links_from_html(self, html: str) -> list[dict]:
        out = []
        for m in re.finditer(r'href="([^"]+\.(?:gz|xml|zip)(?:\?[^"]*)?)"', html, flags=re.I):
            href = m.group(1).replace("&amp;", "&")
            if href.startswith("/"):
                href = self.BASE + href
            fname = href.split("/")[-1].split("?")[0]
            mm = re.match(r"(Price|PriceFull|Promo|PromoFull|Stores)(\d+)-(\d+)-(\d{8,12})", fname)
            out.append({"name": fname, "url": href, "kind": mm.group(1) if mm else None, "store_id": int(mm.group(3)) if mm else None, "store_name": "", "size": "", "updated": ""})
        return out

    def discover(self) -> dict:
        """Return raw material for adapter design: index html + any JSON endpoints that answer."""
        info = {}
        r = self.s.get(self.BASE + "/", timeout=(15, TIMEOUT))
        info["index_status"] = r.status_code
        info["index_html"] = r.text
        for ep in ["/api/files", "/files", "/file", "/list", "/api/list", "/getfiles", "/api/getfiles", "/?page=1", "/Prices", "/prices"]:
            try:
                rr = self.s.get(self.BASE + ep, timeout=(15, TIMEOUT))
                info[ep] = {"status": rr.status_code, "ctype": rr.headers.get("content-type", ""), "head": rr.text[:3000]}
            except Exception as e:  # noqa
                info[ep] = {"error": str(e)}
        return info

    def list_files(self, kind: str, store_id=None, max_pages: int = 80) -> list[dict]:
        # The index page embeds the full day's file list as a JS array:
        #   const path = 'YYYYMMDD';  const files = [{name,size,modified}, ...];
        # download link = origin + '/' + path + '/' + filename
        r = self.s.get(self.BASE + "/", timeout=(15, TIMEOUT))
        r.raise_for_status()
        html = r.text
        mp = re.search(r"const path\s*=\s*'([^']+)'", html)
        ma = re.search(r"const files\s*=\s*(\[.*?\]);", html, flags=re.S)
        if not (mp and ma):
            return []
        path = mp.group(1)
        files = json.loads(ma.group(1))
        out = []
        for f in files:
            name = f["name"]
            k, st = kind_store_from_name(name)
            if k != kind:
                continue
            if store_id is not None and st != int(store_id):
                continue
            out.append(
                {
                    "name": name,
                    "url": f"{self.BASE}/{path}/{name}",
                    "store_id": st,
                    "store_name": "",
                    "size": f.get("size", ""),
                    "updated": f.get("modified", ""),
                }
            )
        return out

    def fetch(self, url: str) -> bytes:
        r = self.s.get(url, timeout=(15, TIMEOUT))
        r.raise_for_status()
        return r.content


def make_adapters(cfg: dict) -> dict:
    ads = {}
    for ch in cfg["chains"]:
        name = ch["chain"]
        if name in ("shufersal", "shufersal_online"):
            ads[name] = Shufersal()
            ads[name].chain = name
        elif name == "carrefour":
            ads[name] = Carrefour()
        elif ch.get("platform") == "publishedprices":
            ads[name] = PublishedPrices(name, ch["username"], ch.get("password", ""))
        else:
            raise ValueError(f"unknown chain config: {ch}")
    return ads
