# food-price-tracker

Daily sampling of a CPI-representative food basket and a fruit & vegetables basket from the
Israeli price-transparency files (Shufersal, Rami Levy, Tiv Taam, Carrefour), for nowcasting the
food and F&V items of the Israeli CPI.

* `collector/` – collector code, chain config, basket definition (`basket.csv`), CBS weights.
* `data/prices/YYYY-MM.csv` – daily observations of the original fixed basket (shelf price, best open-to-all promotion).
* `data/wide/` – the wide basket: every CPI-food item of 3-4 stores per chain, one file per chain and day; item names in `items_<chain>.csv`; frozen monthly aggregates in `agg/`.
* `collector/classify.py` – maps an item name to a CBS food sub-item.
* `data/workbook/` – the tracking workbook (monthly indicator, month to date, daily, sub-items, collection status).
* `data/catalog/` – full product lists of the sampled stores (for basket maintenance).
* `data/discover/` – raw listing material from the discovery run.

Runs: GitHub Actions, daily 04:40 UTC; push-triggered runs use `collector/run_mode.txt`.
