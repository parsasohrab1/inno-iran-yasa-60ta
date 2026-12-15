# Real-data sources (downloaded for maturity level 5)

| Source | Relevance | Licence | Status | SHA-256 (zip) |
|---|---|---|---|---|
| [KolektorSDD2](https://www.vicos.si/resources/kolektorsdd2/) (`https://go.vicos.si/kolektorsdd2`) | Real industrial surface defects with pixel GT; primary held-out validation | CC BY-NC-SA 4.0 | downloaded → `data/real/kolektorsdd2/` | see `kolektorsdd2.sha256` / `provenance.json` |
| [Magnetic Tile Defect](https://github.com/abin24/Magnetic-tile-defect-datasets.) | External domain (tile surface defects); zeroshot + in-domain checks | Research use (cite Huang et al.) | downloaded → `data/real/magnetic-tile/` | see `magnetic-tile.sha256` / `provenance.json` |

**Not used (mutex with siblings):** PHMSA pipeline incident tables (reserved for techinco-RBI / corrosion-60ta tabular integrity studies).

**Not used (blocked automation):** Roboflow Universe O-ring sets (HTTP 403 / account export required).

These public sets are **not** Iran Yasa rubber compounds; they validate the inspection-analytics software stack under domain shift. Class mapping to the SRS 8-class rubber taxonomy is out of scope for this public-data study (binary / surface-defect screening).

Provenance file: `data/real/provenance.json` (URL, licence, checksum, download UTC date).
