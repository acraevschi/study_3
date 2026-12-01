# Stage-2 Bayesian Berkson, Equivalence & Entrenchment Pipeline (`analyses/paradigm/stage2/`)

Two-stage Bayesian phylogenetic, spatial, equivalence ($\text{BF}_{01}$ / ROPE), cross-track validation, and token-frequency entrenchment pipeline for Study 3 Track 2 (Morphological Paradigm Predictability / *i-complexity*), strictly separated into **Verb (`V`)** and **Noun (`N`)** 1-row-per-`glottocode` pipelines and harmonized with Track 1 ([`analyses/grambank/fit_stage2_bb.R`](../../grambank/fit_stage2_bb.R) and [`analyses/common/stage1_exposure.R`](../../common/stage1_exposure.R)).

---

## 1. Scripts

1. **`prepare_stage2.py`:**
   - Merges full MGL (`106` units) and 3-seed Neural BiLSTM (`106` units: `45` V + `49` N `orth`, `7` V + `5` N `phon`) outcomes (`uniform120`, `uniform480`, `topfreq120`, `phon`, `malouf`), `unit_summary.csv`, `frequencies/{unit_id}_freq.csv`, `analyses/common/data/analysis_links.csv` (all 4 link sets), `analyses.common` (`genetics`, `demography`, `phylogeny`, `f3_fixed_scores.csv`, `fst_neighbor_regimes.csv`), and all **5 Track-1 Grambank clean domains** (`v_breadth`, `n_breadth`, `v_irreg`, `n_irreg`, `np_agr`) plus focal 2PL IRT-SEM latent EAPs (`analyses/grambank/latent_sem/results_domain/sem_latent_eap.csv`) into `analyses/paradigm/results/stage2/prepared/` (including symmetric `lemma_freq_data_{V,N}.csv` and `lemma_freq_data_neural_{V,N}.csv`).
2. **`fit_stage2.R` (`--learner=mgl|neural`, `PARA_LEARNER`, default `mgl`):**
   - Runs outcome-blind `fit_stage1_exposure` for fixed-reference cross-family **`f3_fixed`** (`min_n_ind = 3` primary, `5` sensitivity) and Block-2 genetic SI benchmarks (`f3_all_fixed`, `f3_fixed_iso`, `f3_fixed_maxp`, `f3_fixed_raw`, `f4_est`, `neigh_flow_out`), standardizes `eta_mean` on the exact active Stage-2 language set (**Berkson `plain` mode**), and includes both a classical measurement-error benchmark (`me_baseline`) and a 20-draw Stage-1 posterior-imputation propagation check (`berkson_20draw`).
   - Fits precision-weighted Gaussian regressions `y | se(se_y, sigma = TRUE)` (`Normal(0, 0.5)` slope priors, regularized 3D spherical spatial GP `sdgp ~ exponential(1)`, `lscale ~ inv_gamma(3, 0.4)` on `gp(sx, sy, sz)`) across a 1-to-1 symmetric two-block grid for both Vowel-Tier MGL (`stage2_results_{V,N}.csv`, `maximal_anatomy_summary.csv`) and Neural BiLSTM (`stage2_neural_results_{V,N}.csv`, `maximal_neural_anatomy_summary.csv`):
     - **Block 1 (locked complete-case maximal & LOO ablations):** `maximal`, `loo_no_space`, `loo_no_cdist`, `loo_no_demog`, `loo_no_lexprov`, `mundlak_wb`, and `null_baseline`.
     - **Block 2 (sample, phylogeny, learner/regime, and genetics SI checks):** `full_sample_PS`, `cutoff_n5`, `strict_links`, `bouckaert_stem`, `bouckaert_crown`, `no_inner_asia`, `pcfp_k1`, `pcfp_k3`, `reliability`, cross-learner benchmark (`neural_monotonic` for MGL / `mgl_reference` for BiLSTM), MGL-specific split/harmony checks (`tier2_uniform480`, `topfreq120`, `malouf_harmony`), and genetics SI checks (`f3_all_fixed`, `f3_fixed_iso`, `f3_fixed_maxp`, `f3_fixed_raw`, `f4_est`, `neigh_flow_out`, `drop_regime_a`, `drop_regime_b`, `plus_regime_b`, `me_baseline`, `berkson_20draw`).
   - Computes Savage–Dickey $\text{BF}_{01}$ (Gaussian & KDE), ROPE `[-0.15, +0.15]` SD, $P(\beta < 0.44)$, and `105` symmetric empirical & PGLS construct-validity correlations (`cross_track_correlations.csv`) linking `h_tree_bits`, `h_tree_neural_bits`, and `log_C_distinct` to all 5 Track-1 Grambank domain proportions, Track-1 2PL latent EAPs (`sem_latent_eap.csv`), and cross-regime MGL/BiLSTM benchmarks.
3. **`fit_entrenchment.R` (`--learner=mgl|neural`, `ENT_LEARNER`, default `mgl`):**
   - Fits two-level within-language token-frequency entrenchment + cross-level `f3_fixed × Frequency` interaction regressions (`y_lemma ~ 1 + x_adm * z_freq_within + z_log_navail + (1 | gr(glottocode, cov = A_phylo)) + (1 + z_freq_within | lang_id)`) across `all_lemmas` and `attested_only` at $n_A \ge 3$ and $n_A \ge 5$, writing `entrenchment_{results,neural_results}_{V,N}.csv`, `language_entrenchment_{slopes,neural_slopes}_{V,N}.csv`, and standalone `entrenchment_{fig5,neural_fig5}_summary.csv`.

---

## 2. Headline Results: MGL vs. Neural BiLSTM (`f3_fixed`, `main`, $n_A \ge 3$)

### Stage-2 Cross-Linguistic Regressions (`stage2_results_{V,N}.csv` & `stage2_neural_results_{V,N}.csv`)

| POS | Spec (`f3_fixed`) | $N$ | MGL $\beta$ [95% CrI] ($\text{BF}_{01}$, ROPE) | BiLSTM $\beta$ [95% CrI] ($\text{BF}_{01}$, ROPE) |
| :--- | :--- | :---: | :---: | :---: |
| **Verbs (`V`)** | **`maximal`** | `42` | `-0.157 [-0.333, +0.072]` (`1.51`, `0.429`) | `-0.153 [-0.456, +0.191]` (`1.98`, `0.435`) |
| **Verbs (`V`)** | `mundlak_wb` | `42` | `-0.197 [-0.392, +0.016]` (`0.76`, `0.300`) | `-0.313 [-0.635, +0.016]` (`0.48`, `0.143`) |
| **Verbs (`V`)** | `berkson_20draw` | `42` | `-0.153 [-0.344, +0.076]` (`1.65`, `0.452`) | `-0.162 [-0.481, +0.202]` (`1.86`, `0.407`) |
| **Verbs (`V`)** | `me_baseline` | `42` | `-0.182 [-0.402, +0.076]` (`1.30`, `0.355`) | `-0.178 [-0.523, +0.219]` (`1.70`, `0.369`) |
| **Verbs (`V`)** | `strict_links` | `37` | `-0.058 [-0.343, +0.209]` (`3.28`, `0.694`) | `-0.200 [-0.600, +0.174]` (`1.52`, `0.378`) |
| **Verbs (`V`)** | `f4_est` (SI) | `33` | `-0.167 [-0.483, +0.126]` (`1.79`, `0.445`) | `-0.456 [-0.812, -0.083]` (`0.12`, `0.049`) |
| **Nouns (`N`)** | **`maximal`** | `47` | `+0.085 [-0.231, +0.412]` (`2.66`, `0.576`) | `+0.165 [-0.156, +0.492]` (`1.84`, `0.445`) |
| **Nouns (`N`)** | `mundlak_wb` | `47` | `+0.062 [-0.299, +0.414]` (`2.64`, `0.583`) | `+0.112 [-0.254, +0.454]` (`2.29`, `0.499`) |
| **Nouns (`N`)** | `berkson_20draw` | `47` | `+0.078 [-0.254, +0.409]` (`2.67`, `0.584`) | `+0.148 [-0.199, +0.479]` (`2.01`, `0.456`) |
| **Nouns (`N`)** | `me_baseline` | `47` | `+0.104 [-0.249, +0.457]` (`2.36`, `0.528`) | `+0.183 [-0.178, +0.544]` (`1.65`, `0.391`) |
| **Nouns (`N`)** | `strict_links` | `42` | `+0.073 [-0.212, +0.369]` (`3.01`, `0.644`) | `+0.058 [-0.260, +0.366]` (`2.97`, `0.630`) |
| **Nouns (`N`)** | `f4_est` (SI) | `42` | `-0.065 [-0.436, +0.300]` (`2.53`, `0.555`) | `-0.218 [-0.609, +0.178]` (`1.38`, `0.331`) |

- **Zero-inclusion rates:** Across native-learner entropy models, MGL `27/28` Verb and `28/28` Noun `95%` CrIs—and BiLSTM `24/25` Verb and `24/25` Noun `95%` CrIs (`100%` of `f3_fixed` models under both learners; `28/29` & `29/29` MGL and `25/26` & `25/26` BiLSTM including the cross-learner reference row)—include `0`.
- **Paradigm economy (`log |C|` in `maximal` Verbs):** MGL `-0.362 [-0.579, -0.167]` SD vs. BiLSTM `-0.356 [-0.650, -0.070]` SD.

### Two-Level Token-Frequency Entrenchment (`entrenchment_{results,neural_results}_{V,N}.csv`, `all_lemmas`, $n_A \ge 3$)

- **Verbs (`V`, `42` langs / `19,784` lemmas):**
  - **MGL:** $b_{\text{freq}} = +0.095\;[+0.050, +0.140]$ ($\text{BF}_{10} = 322$, $P > 0 = 1.0000$, `37/42 > 0`); $b_{\text{int}} = -0.002\;[-0.044, +0.041]$ ($\text{BF}_{01} = 22.40$, $\text{ROPE} = 1.000$).
  - **BiLSTM:** $b_{\text{freq}} = +0.093\;[+0.064, +0.122]$ ($P > 0 = 1.0000$, `39/42 > 0`); $b_{\text{int}} = -0.020\;[-0.050, +0.009]$ ($\text{BF}_{01} = 13.26$, $\text{ROPE} = 1.000$).
- **Nouns (`N`, `44` langs / `26,060` lemmas):**
  - **MGL:** $b_{\text{freq}} = +0.031\;[+0.014, +0.048]$ ($\text{BF}_{10} = 11.05$, $P > 0 = 0.9996$, `42/44 > 0`); $b_{\text{int}} = -0.002\;[-0.019, +0.016]$ ($\text{BF}_{01} = 55.35$, $\text{ROPE} = 1.000$).
  - **BiLSTM:** $b_{\text{freq}} = +0.037\;[+0.014, +0.060]$ ($P > 0 = 0.9986$, `36/44 > 0`); $b_{\text{int}} = +0.006\;[-0.017, +0.031]$ ($\text{BF}_{01} = 36.11$, $\text{ROPE} = 1.000$).

---

## 3. Methodological Note on HMC Sampler Diagnostics

Across all single-fit (non-Berkson) Track-2 Stage-2 models (`V` and `N`), focal admixture slope convergence is tight (**MGL:** `b_rhat <= 1.0071`, `b_ess_bulk >= 985`; **BiLSTM:** `b_rhat <= 1.0087` on `V` and `<= 1.0032` on `N`, `b_ess_bulk >= 599` on `V` / `>= 2470` on `N`, with **`0` divergent transitions** on both `maximal` models and `24/27` neural Noun single-fit models [`23/26` non-null + `null_baseline`]), and all `16` two-level entrenchment models (`8` MGL + `8` BiLSTM) converge with **`0` divergent transitions** (`max_rhat <= 1.022` overall; `<= 1.017` across all BiLSTM and `all_lemmas` models). However, in small-$N$ ($N = 22\text{--}47$) precision-weighted Gaussian models (`y | se(se_y, sigma = TRUE)`) that simultaneously include a phylogenetic random effect `(1 | gr(lang, cov = A))` and a 3D spherical spatial Gaussian process `gp(sx, sy, sz)`, posterior funnel geometry near the `sigma -> 0` vs. phylogenetic variance boundary can still produce residual HMC divergences on hierarchical variance parameters (e.g., `bouckaert_crown` or summed across the 20 independent fits in `berkson_20draw`). Users inspecting diagnostics or refitting custom subsets can increase `adapt_delta` or tighten initialization via `PARA_ADAPT_DELTA` (e.g., `0.999`) and `PARA_INIT` (e.g., `0.2`), or increase `max_treedepth` as needed.

---

## 4. Usage & Environment Variables

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

# 1. Prepare Stage-2 tables (both MGL & BiLSTM unit + lemma tables)
.venv/bin/python analyses/paradigm/stage2/prepare_stage2.py

# 2. Validate all Stan code & data blocks without MCMC sampling (fast dry-run)
PARA_DRY=1 PARA_POS=V,N Rscript analyses/paradigm/stage2/fit_stage2.R --learner=mgl
PARA_DRY=1 PARA_POS=V,N Rscript analyses/paradigm/stage2/fit_stage2.R --learner=neural
ENT_DRY=1 ENT_POS=V,N Rscript analyses/paradigm/stage2/fit_entrenchment.R --learner=mgl
ENT_DRY=1 ENT_POS=V,N Rscript analyses/paradigm/stage2/fit_entrenchment.R --learner=neural

# 3. Full MCMC run (scale PARA_CORES / ENT_CORES or pass --cores=N; --pos=BOTH also supported)
PARA_CORES=4 PARA_POS=V,N Rscript analyses/paradigm/stage2/fit_stage2.R --learner=mgl
PARA_CORES=4 PARA_POS=V,N Rscript analyses/paradigm/stage2/fit_stage2.R --learner=neural
ENT_CORES=4 ENT_POS=V,N Rscript analyses/paradigm/stage2/fit_entrenchment.R --learner=mgl
ENT_CORES=4 ENT_POS=V,N Rscript analyses/paradigm/stage2/fit_entrenchment.R --learner=neural
```

Key environment variables & CLI flags:
- **`fit_stage2.R`:** `PARA_DRY=1`, `PARA_SMOKE=1`, `PARA_LEARNER=mgl|neural` (or `--learner=mgl|neural`, default `mgl`), `PARA_POS=V,N` (or `--pos=BOTH` / `--pos=V`), `PARA_CORES` (or `--cores=N`, default `4`), `PARA_THREADS` (or `--threads=N`, default `1`), `PARA_SETS=main`, `PARA_MEASURES=f3_fixed`, `PARA_MIN_N_IND=3`, `PARA_N_IMP=20`, `PARA_ADAPT_DELTA`, `PARA_INIT`, `PARA_FILE_REFIT` (`never` default), `PARA_DATA_DIR`, `PARA_OUT_DIR`.
- **`fit_entrenchment.R`:** `ENT_DRY=1`, `ENT_SMOKE=1`, `ENT_LEARNER=mgl|neural` (or `--learner=mgl|neural`, default `mgl`), `ENT_POS=V,N` (or `--pos=BOTH`), `ENT_CORES` (or `--cores=N`, default `4`), `ENT_THREADS` (or `--threads=N`, default `1`), `ENT_MEASURES=f3_fixed`, `ENT_CUTOFFS=3,5`, `ENT_FILE_REFIT` (`on_change` default), `ENT_DATA_DIR`, `ENT_OUT_DIR` (all fall back to `PARA_*` equivalents when unset).
