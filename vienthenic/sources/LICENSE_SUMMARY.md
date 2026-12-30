# LacViet-MT — License Summary

_Upstream licences checked on 2026-12-12. This is not legal advice._

LacViet-MT is a **compilation**. Every row keeps the licence of its upstream source (`license_spdx` column). No single licence covers the whole dataset.

## 1. By source

| `source_id` | Upstream work | Licence (SPDX) | Commercial use | ShareAlike | Subsets | Pairs |
| :--- | :--- | :--- | :--- | :---: | :--- | ---: |
| `cocoon_pangloss` | [Pangloss Collection — Tai Yo (Thái Yo) proverbs, songs and manuscript readings](https://pangloss.cnrs.fr/) | [`CC-BY-NC-SA-2.5`](https://creativecommons.org/licenses/by-nc-sa/2.5/) | No (NC) | yes | `thai_yo-vi` | 448 |
| `ebible_open` | [Hrê New Testament (Baq Thi, 2024) + Vietnamese Bible 1923/1934 (Cadman)](https://ebible.org/Scriptures/details.php?id=hrebt) | [`CC-BY-SA-4.0`](https://creativecommons.org/licenses/by-sa/4.0/) | Yes | yes | `hre-vi` | 13,314 |
| `hf_nirvlab_rhade` | [Rhade (Ê-đê)–Vietnamese MT corpus](https://huggingface.co/datasets/NIRVLab/rhade-vietnamese-mt) | [`CC-BY-NC-4.0`](https://creativecommons.org/licenses/by-nc/4.0/) | No (NC) | no | `ede-vi` | 15,746 |
| `udhr_xml` | [Universal Declaration of Human Rights — UDHR in Unicode (khm, hnj/blu, blt, vie)](https://github.com/eric-muller/udhr) | [`LicenseRef-OHCHR-UDHR`](https://www.ohchr.org/en/human-rights/universal-declaration/translations) | Unclear | no | `hmong-vi`, `khmer-vi`, `thai_den-vi` | 119 |
| `vi_wiktionary` | [Wiktionary tiếng Việt — entries in Vietnam's ethnic-minority languages](https://vi.wiktionary.org/) | [`CC-BY-SA-4.0`](https://creativecommons.org/licenses/by-sa/4.0/) | Yes | yes | `bru-vi`, `cham_latin-vi`, `cham_tay-vi`, `choro-vi`, `churu-vi`, `chut-vi`, `co-vi`, `cotu-vi`, `ede-vi`, `giarai-vi`, `giay-vi`, `gie_trieng-vi`, `hanhi-vi`, `hmong_do-vi`, `hre-vi`, `khang-vi`, `khmer-vi`, `ma-vi`, `ma_lieng-vi`, `muong-vi`, `nguon-vi`, `nung-vi`, `o_du-vi`, `ro_mam-vi`, `san_chay-vi`, `taoi-vi`, `thai_den-vi`, `thai_trang-vi`, `tho-vi`, `xodang-vi`, `xtieng-vi` | 6,884 |

## 2. By subset (`config_name`)

| Subset | Licences of the rows inside | Commercial use |
| :--- | :--- | :--- |
| `bru-vi` | `CC-BY-SA-4.0` | Yes |
| `cham_latin-vi` | `CC-BY-SA-4.0` | Yes |
| `cham_tay-vi` | `CC-BY-SA-4.0` | Yes |
| `choro-vi` | `CC-BY-SA-4.0` | Yes |
| `churu-vi` | `CC-BY-SA-4.0` | Yes |
| `chut-vi` | `CC-BY-SA-4.0` | Yes |
| `co-vi` | `CC-BY-SA-4.0` | Yes |
| `cotu-vi` | `CC-BY-SA-4.0` | Yes |
| `ede-vi` | `CC-BY-NC-4.0`, `CC-BY-SA-4.0` | No (contains NC rows) |
| `giarai-vi` | `CC-BY-SA-4.0` | Yes |
| `giay-vi` | `CC-BY-SA-4.0` | Yes |
| `gie_trieng-vi` | `CC-BY-SA-4.0` | Yes |
| `hanhi-vi` | `CC-BY-SA-4.0` | Yes |
| `hmong-vi` | `LicenseRef-OHCHR-UDHR` | Unclear (no explicit commercial terms upstream) |
| `hmong_do-vi` | `CC-BY-SA-4.0` | Yes |
| `hre-vi` | `CC-BY-SA-4.0` | Yes |
| `khang-vi` | `CC-BY-SA-4.0` | Yes |
| `khmer-vi` | `CC-BY-SA-4.0`, `LicenseRef-OHCHR-UDHR` | Only after filtering by `license_spdx` |
| `ma-vi` | `CC-BY-SA-4.0` | Yes |
| `ma_lieng-vi` | `CC-BY-SA-4.0` | Yes |
| `multilingual` | `CC-BY-NC-4.0`, `CC-BY-NC-SA-2.5`, `CC-BY-SA-4.0`, `LicenseRef-OHCHR-UDHR` | No (contains NC rows) |
| `muong-vi` | `CC-BY-SA-4.0` | Yes |
| `nguon-vi` | `CC-BY-SA-4.0` | Yes |
| `nung-vi` | `CC-BY-SA-4.0` | Yes |
| `o_du-vi` | `CC-BY-SA-4.0` | Yes |
| `ro_mam-vi` | `CC-BY-SA-4.0` | Yes |
| `san_chay-vi` | `CC-BY-SA-4.0` | Yes |
| `taoi-vi` | `CC-BY-SA-4.0` | Yes |
| `thai_den-vi` | `CC-BY-SA-4.0`, `LicenseRef-OHCHR-UDHR` | Only after filtering by `license_spdx` |
| `thai_trang-vi` | `CC-BY-SA-4.0` | Yes |
| `thai_yo-vi` | `CC-BY-NC-SA-2.5` | No (contains NC rows) |
| `tho-vi` | `CC-BY-SA-4.0` | Yes |
| `xodang-vi` | `CC-BY-SA-4.0` | Yes |
| `xtieng-vi` | `CC-BY-SA-4.0` | Yes |

## 3. LacViet's own contributions

- Pipeline code (crawling, alignment, scoring, packaging): **MIT**.
- Added metadata (`align_score`, `align_score_method`, `unit_type`, `domain`, split assignment, `id`): **CC-BY-4.0**. Text columns keep their upstream licence.

## 4. How to comply

- **Commercial use:** keep only rows whose source is marked commercial use = yes in table 1. `LicenseRef-OHCHR-UDHR` rows have no explicit commercial terms upstream.
- **ShareAlike (`CC-BY-SA-*`):** if you redistribute those rows or a dataset derived from them, release it under the same licence. Whether model weights count as an adaptation is unsettled; please attribute anyway.
- **NonCommercial (`CC-BY-NC-4.0`):** no commercial use of those rows or of products built mainly on them.
- **Attribution:** credit each upstream source with the text in [NOTICE.md](NOTICE.md) and cite LacViet-MT.

## 5. Not redistributed (reproducible only)

Pairs that LacViet crawled and aligned from copyrighted pages (Wycliffe/eBible restricted Bibles, VOV4 and TTXVN state media) are **not** in the Parquet files. `reproducible_only/` holds only hashes and a script that rebuilds them locally from the original sites. Pre-aligned corpora made by other people are neither re-released nor listed.
