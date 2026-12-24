# PhD Study 3: Morphological Complexity & Population-Genetic Admixture

Reproducible cross-linguistic repository testing whether population-genetic admixture (GeLaTo / Human Origins panel) predicts morphological simplification across two complementary empirical tracks linked via language-level Glottocodes ([`docs/LINKAGE.md`](docs/LINKAGE.md)) and shared genetic, demographic, and phylogenetic infrastructure (`analyses/common/`):

1. **Track 1 — Typological Inflectional Complexity ([`analyses/grambank/`](analyses/grambank/README.md)):**
   Harmonized five-domain typological architecture built from **Grambank v1.0.3** and **GeLaTo** across **$N = 222$ linked languages** (`59` Glottolog v5.3 families, `361` `main` populations, `3,140` genotyped individuals; `189` languages / `300` populations / `2,629` individuals under `strict` links), separating `29` clean binary morphological features (`5,333` observations, plus `151` non-morphological documentation-coverage control features) into **Verb breadth** (`v_breadth`, $k=9$), **Noun breadth** (`n_breadth`, $k=5$), domain-conditioned **Verb irregularity** (`v_irreg`, $k=5$), domain-conditioned **Noun irregularity** (`n_irreg`, $k=3$), and **Contextual NP agreement** (`np_agr`, $k=7$). Evaluates fixed-reference cross-family admixture (`f3_fixed`, $n_A \ge 3$ primary and $n_A \ge 5$ sensitivity, plus Block-2 genetic, phylogenetic, demographic, and sample robustness checks) via focal item-level **2PL IRT-SEMs & joint within-POS 2-factor SEMs** (`latent_sem/fit_domain_sem.R`, `64` models), **two-stage Berkson Beta-Binomial regressions** (`fit_stage2_bb.R`, `108` models), and a six-figure publication suite (`figures/make_fig1..6*.R`). *(The earlier exploratory $N = 202$ phase is recoverable at git commit `e082562`.)*
2. **Track 2 — Morphological Paradigm Predictability / *i-Complexity* ([`analyses/paradigm/`](analyses/paradigm/README.md)):**
   Cross-validated conditional cross-entropy ($H_{\text{tree}}$ in bits) of predicting inflected wordforms across **`56` GeLaTo-linked languages** (`106` paradigm units: `94` orthographic + `12` Gold phonemic IPA; `12` Glottolog v5.3 families), evaluated symmetrically by a zero-language-tuned **Multi-Locus Autosegmental Vowel-Tier Minimal Generalization Learner (MGL)** across four regimes (`uniform120`, `uniform120_malouf`, `topfreq120`, `uniform480`) and a **3-seed Hard-Monotonic Neural BiLSTM Transducer** across all `106` `uniform120` units ($r = 0.84, \rho = 0.88$). Links paradigm predictability from both learners (`--learner=mgl|neural`) to `f3_fixed` via strictly separated Verb (`V`) and Noun (`N`) Stage-2 precision-weighted phylogenetic + 3D spherical GP Berkson regressions (`stage2/fit_stage2.R`), two-level within-language token-frequency entrenchment & `Admixture × Frequency` interaction models across `45,844` lemmas (`stage2/fit_entrenchment.R`), and a ten-figure publication suite (`figures/make_fig1..10*.R`).

---

## Documentation Index

| Document | Scope |
| :--- | :--- |
| [`analyses/README.md`](analyses/README.md) | Master navigation guide & outputs map (tracked summary tables vs. gitignored local `.rds` fits/caches) for `common/`, Track 1 (`grambank/`), and Track 2 (`paradigm/`) |
| [`data_fetching/README.md`](data_fetching/README.md) | Centralized external repository, paradigm, and token-frequency fetchers (`fetch_external.sh`, `fetch_sources.py`, `fetch_frequencies.py`, `mgn_language_map.py`) |
| [`docs/LINKAGE.md`](docs/LINKAGE.md) | GeLaTo population–language linkage rules, decision sheet (`analyses/common/data/gelato_link_review.csv`), sensitivity sets, and ancestry firewall |
| [`analyses/grambank/README.md`](analyses/grambank/README.md) | Track 1 (`grambank/`): 5-domain `f3_fixed` architecture, headline 2PL IRT-SEM & Beta-Binomial results, and reproduction commands |
| [`analyses/grambank/latent_sem/README.md`](analyses/grambank/latent_sem/README.md) | Track 1 focal 2PL IRT-SEM & 2-factor within-POS SEM (`fit_domain_sem.R`) |
| [`analyses/grambank/figures/README.md`](analyses/grambank/figures/README.md) | Track 1 publication figures (`fig1..6`), captions, alt text, and standalone CSV fallback |
| [`analyses/paradigm/README.md`](analyses/paradigm/README.md) | Track 2 (`paradigm/`): MGL & Neural *i-complexity* pipelines, reproduction commands, and headline Stage-2 & entrenchment tables |
| [`analyses/paradigm/ingestion/README.md`](analyses/paradigm/ingestion/README.md) | Track 2 paradigm acquisition, NFC hygiene, cognate grouping, harmony pre-abstraction, and CV splits |
| [`analyses/paradigm/frequencies/README.md`](analyses/paradigm/frequencies/README.md) | Track 2 open-corpus token frequency acquisition (UD v2.15, Leipzig, `wordfreq`) and EM homograph matching |
| [`analyses/paradigm/stage2/README.md`](analyses/paradigm/stage2/README.md) | Track 2 Stage-2 Berkson `f3_fixed` regressions, equivalence (`BF_01`/ROPE), sampler notes, and frequency-entrenchment models |
| [`analyses/paradigm/figures/README.md`](analyses/paradigm/figures/README.md) | Track 2 publication figures (`fig1..10`), captions, alt text, and standalone CSV fallback |

---

## Setup & Quick Verification

### Software Dependencies

- **Python (`>= 3.12`):** Exact versions pinned in [`requirements.lock`](requirements.lock), plus `languages-of-the-world` (`0.2.0`) installed from `./external/languages-of-the-world`.
- **R & CmdStan:**
  - *Core Bayesian modeling & phylogenetics:* `cmdstanr`, `brms`, `posterior`, `loo`, `ape`, `nlme`, `parallel`, `tools` (optional `logspline` with `stats::density` fallback).
  - *Population-genetic $f_3$/$f_4$ computation (`analyses/common/f3.R` only):* `admixtools` (`v2.0.9`).
  - *Publication figures & visual QC:* `ggplot2`, `patchwork`, `grid`, `maps`, `png`.

### Quick Verification

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

# 1. Clone pinned external repositories (Grambank v1.0.3, Glottolog CLDF v5.3, languages-of-the-world, etc.)
bash data_fetching/fetch_external.sh

# 2. Create Python environment (Python >= 3.12) and install pinned dependencies
python3 -m venv .venv
.venv/bin/pip install -r requirements.lock
.venv/bin/pip install ./external/languages-of-the-world

# 3. Run the automated regression test suite (common, Track 1, Track 2)
.venv/bin/python -m pytest -m "not slow"

# 4. Validate Track 1 (Grambank 5-domain data prep, Beta-Binomial & 2PL IRT-SEM dry runs)
.venv/bin/python analyses/grambank/prepare.py
BB_DRY=1 Rscript analyses/grambank/fit_stage2_bb.R
SEM_DRY=1 Rscript analyses/grambank/latent_sem/fit_domain_sem.R

# 5. Validate Track 2 (Stage-2 data prep, MGL & BiLSTM Berkson regression & frequency-entrenchment dry runs)
.venv/bin/python analyses/paradigm/stage2/prepare_stage2.py
PARA_DRY=1 Rscript analyses/paradigm/stage2/fit_stage2.R --learner=mgl
PARA_DRY=1 Rscript analyses/paradigm/stage2/fit_stage2.R --learner=neural
ENT_DRY=1 Rscript analyses/paradigm/stage2/fit_entrenchment.R --learner=mgl
ENT_DRY=1 Rscript analyses/paradigm/stage2/fit_entrenchment.R --learner=neural

# 6. Reproduce publication figures from tracked summary CSVs without local .rds fits
FORCE_CSV_FALLBACK=1 Rscript analyses/grambank/figures/make_fig6_grambank_maximal_effects.R
FORCE_CSV_FALLBACK=1 Rscript analyses/paradigm/figures/make_fig5_mgl_frequency_entrenchment.R
FORCE_CSV_FALLBACK=1 Rscript analyses/paradigm/figures/make_fig6_mgl_maximal_effects.R
FORCE_CSV_FALLBACK=1 Rscript analyses/paradigm/figures/make_fig10_mgl_vs_lstm_regressions.R
```

---

## Repository Layout

```text
study_3/
├── README.md                                 <- Project overview, setup, repository layout, data provenance
├── requirements.lock                         <- Exact Python package versions
├── pytest.ini                                <- Test configuration
│
├── analyses/                                 <- Primary empirical tracks & shared library (see analyses/README.md)
│   ├── common/                               <- Shared genetics (f3_fixed, f4, FST regimes, ADMIXTURE Q),
│   │   │                                        audited demography, Glottolog/Bouckaert phylogeny & Stage-1 exposure
│   │   ├── data/                             <- Canonical analysis_links.csv, gelato_link_review.csv, f3_fixed_scores.csv,
│   │   │                                        fst_neighbor_regimes.csv, discrete_k_diagnostics.csv, bouckaert_v2.nwk
│   │   └── sources/                          <- Pinned GeLaTo (c625fdc) & Graff et al. (2025) Zenodo 15263706 subsets
│   ├── grambank/                             <- Track 1: Admixture -> Grambank 5 Clean Domains (N = 222)
│   │   ├── prepare.py / data/                <- Standalone 5-domain preparation & canonical CSV/NWK tables
│   │   ├── fit_stage2_bb.R / results/        <- Primary Beta-Binomial two-block runner (108 models) & summaries
│   │   ├── fits/                             <- Local gitignored BB .rds fits (bb/) & CmdStan cache (stan_cache_bb/)
│   │   ├── latent_sem/                       <- Focal 2PL IRT-SEM & 2-factor SEM (fit_domain_sem.R, stan/, results_domain/, fits/domain/)
│   │   └── figures/                          <- Track 1 publication figures (fig1..6) & visual QC
│   └── paradigm/                             <- Track 2: Admixture -> Paradigm Predictability (56 langs, 106 units)
│       ├── ingestion/                        <- Paradigm cleaning, cognate grouping, harmony pre-abstraction & CV splits
│       ├── frequencies/                      <- Script-pure UD-POS + EM homograph frequency matching & topfreq120 splits
│       ├── mgl/                              <- Multi-Locus Autosegmental Vowel-Tier MGL evaluator
│       ├── neural/                           <- 3-seed Hard-Monotonic Neural BiLSTM Transducer (106 units)
│       ├── stage2/                           <- Separate V & N Berkson Stage-2 f3_fixed & entrenchment pipelines
│       ├── data/ / results/                  <- Provenance manifests, unit outcomes, Stage-2 & entrenchment CSVs (local fits gitignored)
│       └── figures/                          <- Track 2 publication figures (fig1..10) & visual QC
│
├── data_fetching/                            <- External repo, paradigm & frequency fetchers (see data_fetching/README.md)
├── docs/                                     <- GeLaTo linkage specification (LINKAGE.md)
├── tests/                                    <- Automated pytest suite (common, Track 1, Track 2)
├── external/                                 <- Pinned external clones & fetched sources (gitignored; see data_fetching/)
└── papers/                                   <- Local gitignored reference PDFs
```

---

## Data Provenance

All data used here come from third-party sources, listed below with the versions used.

| Source | What we use | Version | Where |
| :--- | :--- | :--- | :--- |
| GeLaTo | population metadata, Glottocodes, sample sizes, effective population sizes ($N_e$) | `gelato-data` `c625fdc` | `analyses/common/sources/gelato_c625fdc/` |
| Graff et al. (2025) archive | population–language mapping, Human Origins ADMIXTURE runs ($K = 12\text{--}30$), `tableS2.csv`; derived $f_3$/$f_4$ & $F_{ST}$ neighbor regimes | Zenodo `15263706` (`CC BY 4.0`) | `analyses/common/sources/zenodo_15263706/`; derived tables in `analyses/common/data/{f3_fixed_scores,fst_neighbor_regimes}.csv` |
| Grambank (Skirgård et al. 2023) | `29` clean morphological items across 5 domains + `151` non-morphological doc features | `v1.0.3` (`7ae000c`) | `external/grambank/` |
| Glottolog CLDF | language roll-up, family taxonomy, macroareas, coordinates, endangerment (AES) | `v5.3` (`072ca0d`) | `external/glottolog-cldf/` |
| Bouckaert global language tree | time-calibrated within-family phylogenies (`bouckaert_stem`, `bouckaert_crown`) | `v2.0.0` (`MIT`) | `analyses/common/data/bouckaert_v2.nwk` |
| Speaker demography & range area | audited L1 speaker counts & measured polygon range areas (Bromham, Koplenig, Ethnologue multi-ISO) | pinned tables | `analyses/common/demography_sources/` |
| Track 2 morphological paradigms | UniMorph, Paralex, Morph-it!, PoliMorf, VESUM, CELEX English verbs (`external/paradigm_sources/celex/english-v.csv`) | SHA-256 pinned | `analyses/paradigm/data/provenance_manifest.csv` |
| Track 2 token frequencies | Universal Dependencies `v2.15` (`@r2.15`), Leipzig Corpora Collection, `wordfreq` `v3.1.1` | SHA-256 pinned | `analyses/paradigm/data/freq_provenance.csv` |
| `languages-of-the-world` | ISO 639-3 $\to$ Glottocode & Glottolog tree utilities | `d319631` (`0.2.0`) | `external/languages-of-the-world/` |

### Primary Genetic Data Citation & Licensing

- **Paper:** Graff, A., Blasi, D. E., Ringen, E. J., Bajić, V., Bavelier, D., Shimizu, K. K., Pakendorf, B., Barbieri, C., & Bickel, B. (2025). Patterns of genetic admixture reveal similar rates of borrowing across diverse scenarios of language contact. *Science Advances*, 11(35), eadv7521. https://doi.org/10.1126/sciadv.adv7521
- **Dataset:** Zenodo record `15263706` (https://doi.org/10.5281/zenodo.15263706, `geneticAdmixture-linguisticDiffusion.zip`, CC BY 4.0). Precomputed $F_2$ blocks from Zenodo `15263706` are **not** redistributed locally in this repository; the derived cross-family `f3_fixed` and `f4` scores are shared directly in [`analyses/common/data/f3_fixed_scores.csv`](analyses/common/data/f3_fixed_scores.csv) (to recompute from scratch with `analyses/common/f3.R`, download `F2results/` from Zenodo `15263706`).
- **Third-party licences:** `analyses/common/sources/` redistributes subsets of GeLaTo (`gelato-org/gelato-data`, CC BY-NC 4.0) and Graff et al. (2025) Zenodo `15263706` (CC BY 4.0); the pruned global language tree in `analyses/common/data/bouckaert_v2.nwk` (`rbouckaert/global-language-tree-pipeline`) is MIT-licensed. External paradigm, corpus, Grambank, and Glottolog sources are fetched programmatically via [`data_fetching/`](data_fetching/README.md) (`data_fetching/fetch_external.sh`, `data_fetching/fetch_sources.py`, `data_fetching/fetch_frequencies.py`) rather than redistributed here.
