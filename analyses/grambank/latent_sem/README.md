# Latent-Variable and Multi-Item Morphological Models (`analyses/grambank/latent_sem/`)

## Primary Pipeline: 5 Clean Domains 2PL IRT-SEM & Within-POS 2-Factor SEM (`fit_domain_sem.R`)

The canonical Track 1 item-level modeling pipeline is implemented in [`fit_domain_sem.R`](fit_domain_sem.R) over the harmonized **$N = 222$ language, `29`-item, `5,333`-observation** five-domain schema (`analyses/grambank/data/`; see [`../README.md`](../README.md)), using fixed-reference cross-family **`f3_fixed`** (`min_n_ind = 3` primary, `5` sensitivity; Stage-1 exposure caches shared with `analyses/grambank/fits/bb/`) with regularized 3D spherical spatial GP (`lscale ~ inv_gamma(3, 0.4)`), Glottolog/Bouckaert phylogeny, audited speaker demography (`z_pop`, `z_area`), and non-morphological Grambank documentation coverage (`z_doc`):

- **1-Factor 2PL IRT-SEM & Item-DIF (`stan/item_domain_sem.stan`, `60` models $\to$ `results_domain/sem_1factor_results.csv`, `sem_item_dif.csv`, `sem_latent_eap.csv`):**
  Fits `MA_2pl` across each of the 5 clean domains (`v_breadth`, `n_breadth`, `v_irreg`, `n_irreg`, `np_agr`) for Block-1 locked complete-case specifications (`maximal`, `loo_no_space`, `loo_no_demog`, `loo_no_doccov`, `mundlak_wb`) and Block-2 robustness checks (`full_sample_PS`, `cutoff_n5`, `strict_links`, `bouckaert_stem`, `bouckaert_crown`, `no_inner_asia`), plus 1 `MB_2pl` item-varying-slope DIF fit per domain (`55` `MA_2pl` + `5` `MB_2pl` = `60` models).
- **Joint Within-POS 2-Factor 2PL SEM (`stan/item_pos_2factor_sem.stan`, `4` models $\to$ `results_domain/sem_2factor_pos_results.csv`):**
  Jointly models `Verb_2fac` (`v_breadth` + `v_irreg`) and `Noun_2fac` (`n_breadth` + `n_irreg`) at $n_A \ge 3$ and $n_A \ge 5$, directly estimating `b_breadth`, `b_irreg`, the contrast $\Delta\beta = \beta_{\text{breadth}} - \beta_{\text{irreg}}$, and residual latent correlation $\rho_{\text{latent}}$.
- **Additional tracked outputs in `results_domain/`:** `exposure_sem_f3_fixed.csv` (Stage-1 `f3_fixed` language posteriors) and `maximal_anatomy_summary.csv` (fixed effects, variance decomposition, and spatial GP correlation decay curves powering Figure 6). Local fitted CmdStan `.rds` objects are stored in `fits/domain/` (gitignored).

### Headline Focal 2PL IRT-SEM Results (`main`, `f3_fixed`, $n_A \ge 3$, `maximal`)

| Model / Domain | $N$ | Slope $\beta$ [95% CI] | $\text{BF}_{01}$ | ROPE `[-0.15, +0.15]` | Contrast / Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`v_breadth`** (`MA_2pl`, $k=9$) | `167` | `+0.088 [-0.181, +0.352]` | `2.99` | `0.636` | `0` divergences, $\max \hat{R} \le 1.018$ |
| **`n_breadth`** (`MA_2pl`, $k=5$) | `168` | `+0.265 [-0.075, +0.636]` | `0.95` | `0.258` | `0` divergences, $\max \hat{R} \le 1.018$ |
| **`v_irreg`** (`MA_2pl`, $k=5$) | `135` | `-0.236 [-0.704, +0.228]` | `1.28` | `0.309` | `0` divergences, $\max \hat{R} \le 1.018$ |
| **`n_irreg`** (`MA_2pl`, $k=3$) | `108` | `-0.227 [-0.735, +0.267]` | `1.32` | `0.325` | `0` divergences, $\max \hat{R} \le 1.018$ |
| **`np_agr`** (`MA_2pl`, $k=7$) | `158` | `-0.239 [-0.660, +0.182]` | `1.25` | `0.296` | `0` divergences, $\max \hat{R} \le 1.018$ |
| **`Verb_2fac`** (`v_breadth` + `v_irreg`) | `168` | $\beta_{\text{br}} = +0.084$, $\beta_{\text{ir}} = -0.229$ | — | — | $\Delta\beta = +0.313\;[-0.237, +0.864]$ ($P>0=0.870$), $\rho_{\text{latent}} = -0.020$ |
| **`Noun_2fac`** (`n_breadth` + `n_irreg`) | `169` | $\beta_{\text{br}} = +0.244$, $\beta_{\text{ir}} = -0.238$ | — | — | $\Delta\beta = +0.481\;[-0.159, +1.123]$ ($P>0=0.927$), $\rho_{\text{latent}} = -0.272$ |

### Usage & Environment Variables (`fit_domain_sem.R`)

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

# 1. Regenerate canonical 5-domain tables
.venv/bin/python analyses/grambank/prepare.py

# 2. Dry-run validation (compiles both Stan models & validates all 64 Stan data blocks; zero MCMC)
SEM_DRY=1 Rscript analyses/grambank/latent_sem/fit_domain_sem.R

# 3. Fast smoke test (400 iterations, 2 chains into fits/domain_smoke/ & results_domain_smoke/)
SEM_SMOKE=1 SEM_CORES=4 Rscript analyses/grambank/latent_sem/fit_domain_sem.R

# 4. Full canonical run (scale SEM_CORES or pass --cores=N as appropriate)
SEM_CORES=4 Rscript analyses/grambank/latent_sem/fit_domain_sem.R
```

Supported environment variables: `SEM_DRY=1`, `SEM_SMOKE=1`, `SEM_CORES` (or `--cores=N`, default `4`), `SEM_THREADS` (or `--threads=N`, default `1`), `SEM_DOMAINS` (comma-separated subset of the 5 domains), `SEM_RUN_2FAC` (`1` default), and `SEM_TAG` (optional output suffix).

---

*Provenance note: The earlier exploratory $N = 202$ (`38`-item `cat12`/`flex26`/`irreg13`) item-level SEM scripts and tables have been archived outside the active repository and remain recoverable at git commit `e082562`.*
