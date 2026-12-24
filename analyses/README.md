# Analyses Directory — PhD Study 3 (Morphological Complexity & Genetic Admixture)

This directory contains the shared language-set-agnostic modeling library and the two primary empirical tracks of PhD Study 3:

1. **Track 1 ([`grambank/`](grambank/README.md)):** GeLaTo population-genetic admixture (`f3_fixed`) $\to$ Grambank v1.0.3 five clean morphological domains (`v_breadth`, `n_breadth`, `v_irreg`, `n_irreg`, `np_agr`; `29` items, `5,333` observations, `151` non-morphological documentation control features) across **$N = 222$ linked languages** (`59` families, `361` `main` populations, `3,140` individuals; `189` languages under `strict` links), modeled via two-stage Beta-Binomial regressions (`fit_stage2_bb.R`) and focal item-level 2PL IRT-SEM & joint within-POS 2-factor SEMs (`latent_sem/fit_domain_sem.R`).
2. **Track 2 ([`paradigm/`](paradigm/README.md)):** GeLaTo population-genetic admixture (`f3_fixed`) $\to$ cross-validated morphological paradigm predictability (*i-complexity*, $H_{\text{tree}}$ in bits) across **`56` linked languages** (`106` paradigm units, `12` families), evaluated with a zero-language-tuned Multi-Locus Autosegmental Vowel-Tier MGL and 3-seed Hard-Monotonic Neural Transducer, paired with separate Verb (`V`) and Noun (`N`) Stage-2 Berkson regressions (`stage2/fit_stage2.R`) and two-level token-frequency entrenchment models (`stage2/fit_entrenchment.R`).

Both primary tracks share a single, language-set-agnostic library in [`common/`](common/) for fixed-reference cross-family $f_3$/$f_4$ (derived from Graff et al. 2025, *Science Advances* 11(35): eadv7521, Zenodo `15263706`), neighbor $F_{ST}$ regimes, discrete-$K$ ADMIXTURE diagnostics, audited speaker demography and range area, Glottolog v5.3 and time-calibrated Bouckaert v2.0.0 phylogenies, and Stage-1 hierarchical `brms` exposure shrinkage.

---

## Directory Layout

```text
analyses/
├── README.md                     <- Master navigation guide & outputs map (this file)
├── common/                       <- Shared, language-set-agnostic library for Track 1 & Track 2
│   ├── __init__.py
│   ├── genetics.py               <- Loads f3_fixed, f4, FST neighbor regimes, discrete-K diagnostics,
│   │                                ADMIXTURE Q (K=12..30), bootstrap SEs & GeLaTo Ne for ANY link table
│   ├── f3.R                      <- admixtools f3/f4 computation (fixed clade-stratified f3_fixed, f4_est,
│   │                                plus legacy all-triple & k-nearest f3)
│   ├── demography.py             <- Audited population_l1 & area_km2 lookup for ANY Glottocode
│   ├── demography_sources/       <- Bromham, Ethnologue multi-ISO, and Koplenig source tables
│   ├── phylogeny.py              <- Glottolog v5.3 tree & Newick builder for any set of Glottocodes
│   ├── phylogeny.R               <- Grafen (A_Grafen) & time-calibrated Bouckaert v2.0.0 (stem/crown/kyr)
│   │                                phylogenetic correlation matrices
│   ├── stage1_exposure.R         <- Reusable Stage-1 hierarchical brms exposure fitter (pop/ind -> language
│   │                                posterior mean & SD; supports f3_fixed, f4_est, neigh_flow_out, etc.)
│   ├── sources/                  <- Pinned third-party GeLaTo (c625fdc) & Graff et al. (2025) Zenodo 15263706
│   │                                ADMIXTURE/mapping/tableS2 subsets
│   └── data/                     <- Shared canonical tables:
│                                    • analysis_links.csv (1,959 rows across main & 3 sensitivity sets)
│                                    • gelato_link_review.csv (confirmed human linkage decision sheet)
│                                    • f3_fixed_scores.csv (517 populations: fixed-reference f3 & f4)
│                                    • fst_neighbor_regimes.csv (558 populations: FST neighbor regimes)
│                                    • discrete_k_diagnostics.csv (558 populations: K=12,20,30 diagnostics)
│                                    • bouckaert_v2.nwk (canonical tracked time-calibrated global phylogeny)
│                                    • gelato_populations_summary.csv (558 GeLaTo populations)
│                                    • f3_scores.csv & f3_scores_k5.csv (335 rows; legacy N = 202 tables)
│
├── grambank/                     <- Track 1: Admixture -> Grambank 5 Clean Domains (N = 222)
│   ├── README.md                 <- Track 1 overview, scientific rationale, headline results & reproduction
│   ├── prepare.py                <- Standalone 5-domain data builder via analyses.common & pinned CLDFs
│   ├── data/                     <- Canonical N = 222 / 29-item / 5,333-obs tables & phylo_tree.nwk
│   ├── fit_stage2_bb.R           <- Primary two-block Beta-Binomial runner (108 models across 5 domains)
│   ├── results/                  <- Canonical Track 1 Beta-Binomial outputs (stage2_bb_results.csv, etc.)
│   ├── fits/                     <- Local gitignored BB .rds fits (bb/) & CmdStan cache (stan_cache_bb/)
│   ├── latent_sem/               <- Focal 2PL IRT-SEM & 2-factor within-POS SEM (fit_domain_sem.R,
│   │                                stan/item_domain_sem.stan, stan/item_pos_2factor_sem.stan,
│   │                                results_domain/, fits/domain/)
│   └── figures/                  <- Publication figure suite (fig1..6_grambank_*.{png,pdf}, run_qc.R)
│
└── paradigm/                     <- Track 2: Admixture -> Paradigm Predictability (56 langs, 106 units)
    ├── README.md                 <- Track 2 overview, reproduction commands & headline summary tables
    ├── ingestion/                <- Orthographic/NFC hygiene, cognate grouping, harmony pre-abstraction & CV splits
    ├── frequencies/              <- Script-pure UD-POS + EM homograph frequency matching & topfreq120 splits
    ├── mgl/                      <- Multi-Locus Autosegmental Vowel-Tier MGL evaluator
    ├── neural/                   <- 3-seed Hard-Monotonic Neural BiLSTM Transducer (106 units)
    ├── stage2/                   <- Separate V & N prepare_stage2.py, fit_stage2.R, fit_entrenchment.R
    ├── data/                     <- SHA-256 manifests, unit_summary.csv, cell_maps/ (lexicons & splits gitignored)
    ├── results/                  <- Tracked MGL, Neural, Stage-2 & entrenchment summary CSVs (fits & caches gitignored)
    └── figures/                  <- Publication figure suite (fig1..10, run_qc.R)
```

---

## Where Active Outputs Live

All active Track 1 and Track 2 pipelines write their outputs directly inside their respective `analyses/` subdirectories (lightweight summary tables and figures are git-tracked; large MCMC `.rds` fits, compiled Stan caches, and intermediate paradigm/split tables are gitignored locally).

### Shared Infrastructure (`common/`)

| Path | Git Status | Contents |
| :--- | :--- | :--- |
| [`common/data/`](common/data/) | **Tracked** | Canonical linkage & genetic tables (`analysis_links.csv`, `gelato_link_review.csv`, `f3_fixed_scores.csv`, `fst_neighbor_regimes.csv`, `discrete_k_diagnostics.csv`, `gelato_populations_summary.csv`, `bouckaert_v2.nwk`) |
| [`common/sources/`](common/sources/) | **Tracked** | Pinned third-party GeLaTo (`gelato_c625fdc/`) and Graff et al. (2025) Zenodo `15263706` (`zenodo_15263706/`) subsets |
| [`common/demography_sources/`](common/demography_sources/) | **Tracked** | Audited speaker population & geographic range area tables (Bromham, Ethnologue multi-ISO, Koplenig) |

### Track 1 — Typological Inflectional Complexity (`grambank/`)

| Path | Git Status | Contents |
| :--- | :--- | :--- |
| [`grambank/data/`](grambank/data/) | **Tracked** | Canonical $N = 222$ / 5-domain tables (`language_data.csv`, `language_table.csv`, `populations.csv`, `individuals.csv`, `items_metadata.csv`, `item_observations.csv`, `phylo_tree.nwk`, `prep_summary.json`, `latent_prep_summary.json`) |
| [`grambank/results/`](grambank/results/) | **Tracked** | Two-stage Beta-Binomial summaries (`stage2_bb_results.csv`, `exposure_bb_all.csv`, `stage1_bb_diagnostics.csv`) |
| `grambank/fits/bb/` | **Gitignored (local)** | Fitted Stage-1 & Stage-2 Beta-Binomial `.rds` objects (`fit_stage2_bb.R`; Stage-1 caches shared with `fit_domain_sem.R`) |
| `grambank/fits/stan_cache_bb/` | **Gitignored (local)** | Compiled CmdStan / `brms` executables for `fit_stage2_bb.R` |
| [`grambank/latent_sem/results_domain/`](grambank/latent_sem/results_domain/) | **Tracked** | Focal 2PL IRT-SEM & 2-factor within-POS SEM summaries (`sem_1factor_results.csv`, `sem_2factor_pos_results.csv`, `sem_item_dif.csv`, `sem_latent_eap.csv`, `exposure_sem_f3_fixed.csv`, `maximal_anatomy_summary.csv`) |
| `grambank/latent_sem/fits/domain/` | **Gitignored (local)** | Fitted CmdStan 2PL IRT-SEM & 2-factor SEM `.rds` objects (`fit_domain_sem.R`) |
| [`grambank/figures/`](grambank/figures/) | **Tracked** | Publication figures (`fig1..6_grambank_*.{png,pdf}`), R scripts, and `run_qc.R` (reproducible standalone via `FORCE_CSV_FALLBACK=1`) |

### Track 2 — Morphological Paradigm Predictability (`paradigm/`)

| Path | Git Status | Contents |
| :--- | :--- | :--- |
| [`paradigm/data/`](paradigm/data/) | **Mixed** | **Tracked:** `provenance_manifest.csv`, `freq_provenance.csv`, `unit_summary.csv`, `frequencies/freq_summary.csv`, `cell_maps/`. **Gitignored (local):** `lexicons/`, `lexicons_malouf/`, `splits/`, `frequencies/*_freq.csv`, `splits_freq/`. |
| [`paradigm/results/mgl/`](paradigm/results/mgl/) | **Mixed** | **Tracked:** `unit_outcomes_{uniform120,uniform120_malouf,topfreq120,uniform480}.csv`. **Gitignored (local):** `per_unit_cache/`, `lemma_outcomes_*.csv`. |
| [`paradigm/results/neural/`](paradigm/results/neural/) | **Mixed** | **Tracked:** `unit_outcomes_uniform120.csv`. **Gitignored (local):** `per_unit_cache/`, `lemma_outcomes_*.csv`. |
| [`paradigm/results/stage2/`](paradigm/results/stage2/) | **Mixed** | **Tracked:** `stage2_{results,neural_results}_{V,N}.csv`, `entrenchment_{results,neural_results}_{V,N}.csv`, `language_entrenchment_{slopes,neural_slopes}_{V,N}.csv`, `cross_track_correlations.csv`, `maximal_{anatomy,neural_anatomy}_summary.csv`, `entrenchment_{fig5,neural_fig5}_summary.csv`. **Gitignored (local):** `fits/`, `stan_cache_*`, `prepared/`. |
| [`paradigm/figures/`](paradigm/figures/) | **Tracked** | Publication figures (`fig1..10_*.{png,pdf}`), R scripts, and `run_qc.R` (reproducible standalone via `FORCE_CSV_FALLBACK=1`) |

---

## Quick Verification Commands

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

# 1. Run the automated Python regression suite (common, Track 1, Track 2)
.venv/bin/python -m pytest -m "not slow"

# 2. Track 1 (Grambank 5 domains): regenerate canonical tables & validate BB + 2PL IRT-SEM Stan blocks
.venv/bin/python analyses/grambank/prepare.py
BB_DRY=1 Rscript analyses/grambank/fit_stage2_bb.R
SEM_DRY=1 Rscript analyses/grambank/latent_sem/fit_domain_sem.R

# 3. Track 2 (Paradigm predictability): regenerate Stage-2 tables & validate MGL + BiLSTM Stan blocks
.venv/bin/python analyses/paradigm/stage2/prepare_stage2.py
PARA_DRY=1 Rscript analyses/paradigm/stage2/fit_stage2.R --learner=mgl
PARA_DRY=1 Rscript analyses/paradigm/stage2/fit_stage2.R --learner=neural
ENT_DRY=1 Rscript analyses/paradigm/stage2/fit_entrenchment.R --learner=mgl
ENT_DRY=1 Rscript analyses/paradigm/stage2/fit_entrenchment.R --learner=neural
```

*Provenance note: The earlier exploratory $N = 202$ Track 1 (`38`-item `cat12`/`flex26`/`irreg13`) phase is archived outside the active tree and remains recoverable at git commit `e082562`.*
