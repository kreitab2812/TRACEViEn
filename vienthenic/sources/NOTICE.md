# LacViet-MT — NOTICE & Attributions

This dataset redistributes material from the works below under their own licences. Credit them when you use the corresponding rows.

## `cocoon_pangloss` — Pangloss Collection — Tai Yo (Thái Yo) proverbs, songs and manuscript readings

- **Creator(s):** Pangloss Collection (LACITO, CNRS), deposited via CoCoON / Huma-Num
- **Homepage:** <https://pangloss.cnrs.fr/>
- **Licence:** Creative Commons Attribution-NonCommercial-ShareAlike 2.5 — `CC-BY-NC-SA-2.5` — <https://creativecommons.org/licenses/by-nc-sa/2.5/>
- **Commercial use:** No (NC); **ShareAlike:** yes
- **Required attribution:** Pangloss Collection (LACITO-CNRS), Tai Yo documents; cite each document by the DOI in the row's `source_url`. CC BY-NC-SA 2.5.
- **Evidence (2026-12-12):** Licence statement in each document's CoCoON metadata record (crawled 2026-12-12). One proverb reading is CC BY-SA 2.5; its sentences duplicate the CC BY-NC-SA 2.5 reading, so the stricter licence is applied to all rows.
- **Caveats:** Only text in Tai Yo community orthography is used; phonetic (IPA) word lists from other Pangloss documents are not included.
- **Rows in this release:** 448

## `ebible_open` — Hrê New Testament (Baq Thi, 2024) + Vietnamese Bible 1923/1934 (Cadman)

- **Creator(s):** Baq Thi (Hrê text); William Cadman / Christian and Missionary Alliance (Vietnamese)
- **Homepage:** <https://ebible.org/Scriptures/details.php?id=hrebt>
- **Licence:** Hrê side: CC BY-SA 4.0; Vietnamese side: Public Domain — `CC-BY-SA-4.0` — <https://creativecommons.org/licenses/by-sa/4.0/>
- **Commercial use:** Yes; **ShareAlike:** yes
- **Required attribution:** Hrê New Testament © 2024 Baq Thi, CC BY-SA 4.0, via eBible.org; Vietnamese Bible 1923 (vie1934), public domain, via eBible.org.
- **Evidence (2026-12-12):** eBible details pages for `hrebt` (CC BY-SA 4.0) and `vie1934` (public domain).
- **Caveats:** ShareAlike: redistributed or adapted versions of these rows must stay CC BY-SA 4.0 (or a compatible licence).
- **Rows in this release:** 13,314

## `hf_nirvlab_rhade` — Rhade (Ê-đê)–Vietnamese MT corpus

- **Creator(s):** NIRVLab (LacViet maintainer)
- **Homepage:** <https://huggingface.co/datasets/NIRVLab/rhade-vietnamese-mt>
- **Licence:** Creative Commons Attribution-NonCommercial 4.0 — `CC-BY-NC-4.0` — <https://creativecommons.org/licenses/by-nc/4.0/>
- **Commercial use:** No (NC); **ShareAlike:** no
- **Required attribution:** Rhade–Vietnamese MT corpus by NIRVLab (LacViet maintainer), CC BY-NC 4.0.
- **Evidence (2026-12-12):** Hugging Face dataset card licence field: cc-by-nc-4.0.
- **Caveats:** Built by the maintainer from VOV4 Ê-đê broadcasts, the RVV11 Bible and Rhade texts; released under CC BY-NC 4.0.
- **Rows in this release:** 15,746

## `udhr_xml` — Universal Declaration of Human Rights — UDHR in Unicode (khm, hnj/blu, blt, vie)

- **Creator(s):** OHCHR (translations); Unicode UDHR project / Eric Muller (XML encoding)
- **Homepage:** <https://github.com/eric-muller/udhr>
- **Licence:** UDHR translations © OHCHR; XML compilation by the UDHR in Unicode project — `LicenseRef-OHCHR-UDHR` — <https://www.ohchr.org/en/human-rights/universal-declaration/translations>
- **Commercial use:** Unclear; **ShareAlike:** no
- **Required attribution:** Universal Declaration of Human Rights translations © OHCHR, encoded by the UDHR in Unicode project.
- **Evidence (2026-12-12):** UDHR XML headers credit OHCHR. The repository has no LICENSE file, and we found no explicit OHCHR reuse terms for plain-text translations.
- **Caveats:** Widely redistributed (NLTK, HF `community-datasets/udhr`), but commercial reuse terms are not explicitly stated upstream. Treat as non-commercial if in doubt.
- **Rows in this release:** 119

## `vi_wiktionary` — Wiktionary tiếng Việt — entries in Vietnam's ethnic-minority languages

- **Creator(s):** Wiktionary contributors
- **Homepage:** <https://vi.wiktionary.org/>
- **Licence:** Creative Commons Attribution-ShareAlike 4.0 — `CC-BY-SA-4.0` — <https://creativecommons.org/licenses/by-sa/4.0/>
- **Commercial use:** Yes; **ShareAlike:** yes
- **Required attribution:** Wiktionary contributors, vi.wiktionary.org, CC BY-SA 4.0. Each row's `source_url` is the page it was taken from (its history lists the authors).
- **Evidence (2026-12-12):** Wikimedia Terms of Use and the footer of every vi.wiktionary.org page: text is available under CC BY-SA 4.0. Page and revision ids are kept in the raw crawl.
- **Caveats:** Many entries cite printed dictionaries as references; only the wiki text itself is used. ShareAlike applies.
- **Rows in this release:** 6,884

## Changes made

Unicode NFC normalization, whitespace cleanup, sentence segmentation and alignment, filtering, de-duplication, decontamination across splits, and added metadata. No text was machine-translated or generated.
