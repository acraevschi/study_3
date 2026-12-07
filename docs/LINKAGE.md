# GeLaTo Population–Language Linkage Rules

This document specifies how GeLaTo / Human Origins populations are linked to language-level Glottocodes (Glottolog v5.3) to produce the canonical linkage table [`analyses/common/data/analysis_links.csv`](../analyses/common/data/analysis_links.csv) and its confirmed human decision sheet [`analyses/common/data/gelato_link_review.csv`](../analyses/common/data/gelato_link_review.csv). Both **Track 1** ([`analyses/grambank/`](../analyses/grambank/README.md)) and **Track 2** ([`analyses/paradigm/`](../analyses/paradigm/README.md)) join population-genetic measures to linguistic outcomes strictly through this table.

---

## 1. Pinned Sources

| Source | Pin / Version | Files Used | Location |
| :--- | :--- | :--- | :--- |
| **Glottolog CLDF** (`glottolog/glottolog-cldf`) | `v5.3` (`072ca0d0410039fb8b779be8fc165bac575d2cda`) | `cldf/languages.csv` (`Level`, `Language_ID`, `Family_ID`, `Macroarea`); `cldf/values.csv` (`classification` for group map-down; `aes` for endangerment flag) | `external/glottolog-cldf/` |
| **Grambank CLDF** (`grambank/grambank`) | `v1.0.3` (`7ae000cf740f93cdb3e4ec67010668d6795337a9`) | `cldf/values.csv`, `cldf/parameters.csv`, `cldf/codes.csv`, `cldf/languages.csv` | `external/grambank/` |
| **GeLaTo (`main_397`)** | `gelato-data` commit `c625fdc` | `cldf/populations.csv` | `analyses/common/sources/gelato_c625fdc/` |
| **GeLaTo (`expanded_558`)** | Graff et al. (2025), *Sci. Adv.* 11(35): eadv7521 (Zenodo [`15263706`](https://doi.org/10.5281/zenodo.15263706), CC BY 4.0) | `tables/tableS1.csv`, `input/GeLaTo-population-glottocode-mapping.csv` | `analyses/common/sources/zenodo_15263706/` |
| **Confirmed decision sheet** | Tracked in repository | `gelato_link_review.csv` | [`analyses/common/data/gelato_link_review.csv`](../analyses/common/data/gelato_link_review.csv) |

---

## 2. Unit of Observation & Resolution Rules

The canonical join key across all empirical tracks is the **language-level Glottocode** (`glottocode`, Glottolog v5.3 `Level == language`).

Each GeLaTo population carries its *own* Glottocode (main-panel `Glottocode` and/or Table S1 `GeLaTo_Glottocode`, which never conflict across the 397 shared populations). Own codes are resolved against Glottolog v5.3 as follows:

| Own Code Level | Resolution Rule | `link_basis` | Initial Status |
| :--- | :--- | :--- | :--- |
| `language` | Code itself | `exact` | `candidate` |
| `dialect` | Roll up to Glottolog `Language_ID` | `dialect_rollup` | `candidate` |
| `family` / `group` (1 Grambank descendant) | Map down to the unique language-level descendant (`classification`) coded in Grambank | `group_map_down` | `candidate` |
| `family` / `group` (>1 Grambank descendants) | No automatic match; candidates listed for human review | `group_ambiguous` | `ambiguous` (no `glottocode`) |
| `family` / `group` (0 Grambank descendants) | No automatic match | `group_no_grambank_descendant` | `unmatched` (no `glottocode`) |
| `NA`, empty, or absent from Glottolog v5.3 | None | `unresolved` | `unmatched` |
| Manual override in decision sheet | Relinked to `decision_glottocode` | `manual` | `candidate` |

Table S1 database proxies (`GBI_Glottocode` for Grambank, `TLI_Glottocode` for WALS/AUTOTYP) are resolved by the same rules. A proxy resolving to a different language-level code than the population's own code creates a separate link row (`proxy_gbi`, `proxy_tli`, or `proxy_gbi_tli`; `is_proxy = True`).

---

## 3. Acceptance Rules & Human Decision Sheet

Link acceptance combines deterministic rules with a single audited human decision sheet:

1. **Accepted by rule (`accepted_by_rule`):**
   - `exact`, `dialect_rollup`, `group_map_down`, and `graff_gbi_stand_in`.
   - `graff_gbi_stand_in` applies Graff et al.'s Grambank-side (`GBI`) stand-in **only** when a population has no own link to a Grambank language. WALS/AUTOTYP-side (`TLI`) stand-ins are never accepted by rule (they substitute for languages missing from WALS, not Grambank — e.g., Sicilian stays linked to Sicilian rather than Italian).
2. **Confirmed decision sheet ([`analyses/common/data/gelato_link_review.csv`](../analyses/common/data/gelato_link_review.csv)):**
   - Keyed by `(population, link_glottocode)`.
   - Allowed `decision` values: `accept`, `relink` (replaces link with `decision_glottocode`), `exclude`, or `ambiguous`.
   - A human decision takes effect **only** when both `confirmed_by` and `confirmed_date` are populated.
   - Handles cases rules cannot settle: ambiguous group codes without a Graff choice (e.g., `Buka → Halia`, `Yi → Sichuan Yi`, `Vanuatu_Ambrym → North Ambrym`, `Vanuatu_Banks → Mwotlap`, `Vanuatu_Malekula → ambiguous`), the Yukaghir swap (`Yukagir_Tundra` → Northern Yukaghir), population doubt labels, and the **5 confirmed upstream GeLaTo/Graff population–language remappings** (`2026-12-01` audit, also mirrored as `GELATO_POPULATION_REMAPPINGS` in `analyses/common/genetics.py` and `analyses/common/f3.R` while leaving the raw Graff CSV untouched as immutable provenance):
     1. `Cypriot`: `cypr1248` (`afro1255`, Cypriot Arabic) → **`cypr1249`** (`indo1319`, Cypriot Greek; `0/195` in Grambank). Fixes cross-family misclassification that previously affected out-of-family `f3_fixed` donor selection (`best_pop3`) and $F_{ST}$ neighbor regimes.
     2. `Syrian`: `turo1239`/`mlah1239` (Neo-Aramaic) → **`nort3139`** (`afro1255`, Levantine Arabic; `158/195` in Grambank), matching `Jordanian`/`Lebanese` `diaspora` handling (`n = 129` across 7 populations) and dropping spurious `mlah1239`.
     3. `Mixe`: `olut1240` (Veracruz Oluta Popoluca, promoted by `group_map_down`) → **`tlah1239`** (`mixe1284`, Oaxaca Tlahuitoltepec Mixe; `0/195` in Grambank).
     4. `Altaian_Kizhi`: `nort2686` (Northern Altai via `tuba1280`) → **`sout2694`** (`turk1311`, Southern Altai; `0/195` in Grambank, matching `Altaian`/`Altaian_Telengit`).
     5. `Kaitag`: `darg1241` (North-Central Dargwa) → **`kajt1238`** (`nakh1245`, Kajtak; `0/195` in Grambank; `darg1241` remains in Grambank `main` & `strict` via `Darginian`, `n = 8`).
   - **Intentionally retained Grambank sister proxies (NOT remapped):** `Albanian` → `gheg1238` (Gheg Albanian proxying `tosk1239`; kept untouched per PI), `Yemen_Ad_Dali` (`n = 5`) and `Yemen_Ibb` (`n = 2`, excluded by $n_A \ge 3$) → `sana1295` (Sanaani Arabic proxying `taiz1242`, `0/195` in Grambank), and `Guarani_GN` (`n = 7`) and `Guarani_KW` (`n = 9`) → `mbya1239` (Mbyá Guaraní proxying `chir1286`/`kaiw1246`, `0/195` in Grambank; dropped in `no_doubtful_language`/`strict`).

---

## 4. Main & Sensitivity Analysis Sets (`analysis_links.csv`)

[`analyses/common/data/analysis_links.csv`](../analyses/common/data/analysis_links.csv) stores the exact population–language link rows for the primary `main` set and three nested sensitivity subsets. Sensitivity sets only drop flagged `main` links; they never add links.

| Analysis Set | Flagged Links Dropped |
| :--- | :--- |
| `main` | None (all rule-accepted and confirmed human-accepted links) |
| `no_doubtful_language` | `endangered`, `diaspora`, `wrong_code`, `group_choice` |
| `no_other_language_stand_ins` | `stand_in_other_language` |
| `strict` | All of the above (`endangered`, `diaspora`, `wrong_code`, `group_choice`, `stand_in_other_language`) |

**Sensitivity flag definitions:**
- **`endangered`:** Linked language has Glottolog v5.3 AES $\ge 4$ (moribund or extinct), where the genotyped community may have shifted to another language.
- **`diaspora`:** Graff et al. mapping location indicates migrants collected outside the language's homeland (`migrants_collected_in_...`).
- **`wrong_code`:** Source-check doubt label from the decision sheet.
- **`group_choice`:** A human selected one language from an ambiguous group code (for island-only labels, following Graff et al.'s majority-speaker rule where unambiguous).
- **`stand_in_other_language`:** A Graff `GBI` stand-in replaces the population's own distinct language (e.g., Saudi → Gulf Arabic), as opposed to `stand_in_no_own_language` where the population's own code is a group (e.g., Greek → Modern Greek).

Sample size (`n_individuals`) is **not** used as a linkage exclusion flag; downstream Stage-1 exposure models propagate sampling uncertainty and apply explicit $n_A \ge 3$ (primary) and $n_A \ge 5$ (sensitivity) cutoffs.

---

## 5. Edge Cases & Ancestry Firewall

- **Multiple populations per language:** Populations linked to the same language remain separate rows in `analysis_links.csv` and are never pre-averaged; Stage-1 hierarchical exposure models (`analyses/common/stage1_exposure.R`) pool populations and individuals to the language level with posterior uncertainty.
- **Grambank dialect substitution:** Only language-level Glottocodes are outcome rows. When a language has no language-level Grambank v1.0.3 entry, it may be represented by the single non-language-level Grambank entry rolling up to it with the most coded features (ties broken by lowest ID; entries are never merged). This brings Karelian (via Northern Karelian), Selkup (via Southern Selkup), and Terena-Kinikinao-Chane (via Kinikinao) into coverage.
- **Ancestry firewall:** All linkage rules, Grambank dialect substitutions, and human decisions in `gelato_link_review.csv` were finalized strictly from linguistic and population metadata without reading ancestry matrices (`*.Q`), $F_{ST}$, $f_3$/$f_4$, or effective population sizes ($N_e$).
