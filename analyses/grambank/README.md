# Track 1: GeLaTo Genetic Admixture $\to$ Grambank Morphology ($N = 222$, 5 Clean Domains)

This directory implements **Track 1** of PhD Study 3, testing whether population-genetic admixture in the GeLaTo / Human Origins panel predicts typological morphological complexity across **$N = 222$ GeLaTo-linked Grambank v1.0.3 languages** (`59` Glottolog v5.3 families, `361` `main` populations, `3,140` genotyped individuals; `189` languages / `300` populations / `2,629` individuals under `strict` links).

All canonical data preparation is unified in [`prepare.py`](prepare.py), which builds the 5-domain schema from [`analyses/common/data/analysis_links.csv`](../common/data/analysis_links.csv) (see [`docs/LINKAGE.md`](../../docs/LINKAGE.md)), pinned CLDF repositories (`external/grambank`, `external/glottolog-cldf`), and [`../common/`](../common/) (`genetics.py`, `demography.py`, `phylogeny.py`), writing canonical tables into [`data/`](data/).

---

## 1. Scientific Rationale: From Pooled Sums & Discrete-$K$ `.Q` to 5 Clean Domains & `f3_fixed`

The primary Track 1 architecture resolves two methodological confounds identified during the earlier exploratory $N = 202$ phase (recoverable at git commit `e082562`):

1. **Decomposing pooled complexity sums (`cat12` / `irreg13`) into 5 clean, domain-conditioned domains (`29` items, `5,333` observations):**
   Early pooled category counts (`cat12`) combined *inherent* verbal and nominal inflectional categories (which trend weakly positive with admixture) with *contextual* NP modifier agreement (`gender_agreement`, `number_agreement`, which trends weakly negative), masking opposing signals inside a single sum score. Similarly, unconditioned irregularity counts (`irreg13`) coded isolating languages that lack verbal/nominal morphology as `0` ("regular"), conflating the absence of a morphological domain with paradigmatic regularity. The harmonized schema splits `29` clean binary Grambank features into five theoretically distinct domains—**Verb breadth** (`v_breadth`, $k=9$), **Noun breadth** (`n_breadth`, $k=5$), **Verb irregularity** (`v_irreg`, $k=5$, prerequisite NA-masked to languages with verbal inflection), **Noun irregularity** (`n_irreg`, $k=3$, prerequisite NA-masked to languages with nominal number/gender), and **Contextual NP agreement** (`np_agr`, $k=7$)—and pairs every model with a non-morphological Grambank documentation-coverage covariate (`151` features).
2. **Replacing discrete-$K$ ADMIXTURE `.Q` scalars (`ent`, `sqrt_het`) with fixed-reference cross-family `f3_fixed`:**
   Reference-free ADMIXTURE entropy (`ent`) and within-population spread (`sqrt_het`) depend on panel composition, choice of $K$, and isolation-by-distance clines rather than specifically indexing cross-family gene flow. Fixed-reference `f3_fixed` directly tests three-population allele sharing $f_3(A; B^*, C^*)$ between each target population $A$, a fixed clade-stratified same-family source $B^*$, and a fixed out-of-family source $C^*$ (using `n_A >= 3` primary and `n_A >= 5` sensitivity cutoffs, cross-checked against `f3_all_fixed`, `f3_fixed_iso`, `f3_fixed_maxp`, `f3_fixed_raw`, `f4_est`, `neigh_flow_out`, and $F_{ST}$ neighbor regimes).

---

## 2. Primary 5-Domain `f3_fixed` Pipeline

| Component | Script(s) | Outputs | Scope |
|---|---|---|---|
| **Data preparation** | [`prepare.py`](prepare.py) | [`data/`](data/) (`language_data.csv`, `language_table.csv`, `populations.csv`, `individuals.csv`, `items_metadata.csv`, `item_observations.csv`, `phylo_tree.nwk`, `prep_summary.json`, `latent_prep_summary.json`) | `222` languages (`59` families), `361` `main` pops (`3,140` inds), `29` clean items (`5,333` obs), `151` non-morph doc features, audited L1 pop (`217`) & measured area (`214`) |
| **Focal 2PL IRT-SEM & Within-POS 2-Factor SEM** | [`latent_sem/fit_domain_sem.R`](latent_sem/fit_domain_sem.R) (`stan/item_domain_sem.stan`, `stan/item_pos_2factor_sem.stan`) | [`latent_sem/results_domain/`](latent_sem/results_domain/) (`sem_1factor_results.csv`, `sem_2factor_pos_results.csv`, `sem_item_dif.csv`, `sem_latent_eap.csv`, `exposure_sem_f3_fixed.csv`, `maximal_anatomy_summary.csv`) | `60` 1-factor models (`55` `MA_2pl` Block 1 + Block 2 + `5` `MB_2pl` item-DIF) + `4` joint within-POS 2-factor SEMs (`Verb_2fac`, `Noun_2fac` at $n_A \ge 3, 5$) |
| **Two-Stage Beta-Binomial Suite** | [`fit_stage2_bb.R`](fit_stage2_bb.R) | [`results/`](results/) (`stage2_bb_results.csv`, `exposure_bb_all.csv`, `stage1_bb_diagnostics.csv`); local `.rds` fits & Stan cache in `fits/bb/` and `fits/stan_cache_bb/` (gitignored) | `108` models across all 5 domains (Block 1 locked complete-case maximal + variable ablations + Mundlak; Block 2 sample, Bouckaert phylogeny, raw unmasked zeros, genetics SI benchmarks, classical `me`, and 20-draw Berkson check) |
| **Publication Figures & QC** | [`figures/make_fig1..6*.R`](figures/README.md), [`figures/run_qc.R`](figures/run_qc.R) | [`figures/fig1..6_grambank_*.{png,pdf}`](figures/README.md) | Six publication figures (`6.5 in`, `300 DPI` PNG + vector PDF) with standalone CSV fallback (`FORCE_CSV_FALLBACK=1`) |

### Five Clean Morphological Domains (`data/items_metadata.csv`)

| Domain | Items ($k$) | Coding Floor ($\ge 60\%$) | Eligible (`main`) | With `f3_fixed` ($n_A \ge 3$) | Maximal Complete-Case ($N$) | Features |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `v_breadth` | `9` | `>= 6` | `210` | `174` | `167` | Present/past/future tense (`GB082`–`084`), aspect (`GB086`), mood (`GB312`), S/A & P indexing (`GB089`–`094`), bound negation (`GB107`), bound polar Q (`GB286`) |
| `n_breadth` | `5` | `>= 3` | `214` | `175` | `168` | Productive plural (`GB044`), dual (`GB043`), core & oblique noun case (`GB070`, `GB072`), possessed-noun affix (`GB431`/`GB433`) |
| `v_irreg` | `5` | `>= 3` | `169` | `138` | `135` | Prerequisite NA-masked conjugation classes (`GB111`), TAM suppletion (`GB110`), person stem alternation (`GB099`), participant-number suppletion (`GB109`), lexical verb suppletion (`GB300`/`GB402`/`GB403`) |
| `n_irreg` | `3` | `>= 2` | `128` | `111` | `108` | Prerequisite NA-masked noun-number allomorphy (`GB039`), noun-number suppletion (`GB041`), unpredictable gender/noun class (`GB321`) |
| `np_agr` | `7` | `>= 5` | `195` | `165` | `158` | Adnominal gender agreement (`GB170`–`172`, `GB198`) and adnominal number agreement (`GB184`–`186`) |

---

## 3. Headline Results (Block-1 Maximal Model, `main`, `f3_fixed`, $n_A \ge 3$)

Standardized posterior slopes per 1 SD of cross-family `f3_fixed` under the locked complete-case maximal specification (Phylogeny + 3D spherical spatial GP + $\log$ speaker population + $\log$ geographic range area + non-morphological documentation coverage, `Normal(0, 0.5)` slope prior, ROPE `[-0.15, +0.15]`):

### 3.1 Single-Domain 2PL IRT-SEM (`MA_2pl`) & Beta-Binomial Slopes

| Domain | $N$ | Focal 2PL IRT-SEM $\beta$ [95% CI] | $\text{BF}_{01}$ | ROPE | Beta-Binomial $\beta$ [95% CI] | BB $\text{BF}_{01}$ | BB ROPE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v_breadth`** ($k=9$) | `167` | `+0.088 [-0.181, +0.352]` | `2.99` | `0.636` | `+0.043 [-0.140, +0.219]` | `4.85` | `0.861` |
| **`n_breadth`** ($k=5$) | `168` | `+0.265 [-0.075, +0.636]` | `0.95` | `0.258` | `+0.140 [-0.069, +0.346]` | `1.97` | `0.538` |
| **`v_irreg`** ($k=5$) | `135` | `-0.236 [-0.704, +0.228]` | `1.28` | `0.309` | `-0.264 [-0.668, +0.116]` | `1.05` | `0.277` |
| **`n_irreg`** ($k=3$) | `108` | `-0.227 [-0.735, +0.267]` | `1.32` | `0.325` | `-0.188 [-0.600, +0.200]` | `1.60` | `0.390` |
| **`np_agr`** ($k=7$) | `158` | `-0.239 [-0.660, +0.182]` | `1.25` | `0.296` | `-0.174 [-0.425, +0.076]` | `1.55` | `0.422` |

*Across all `163` fitted Track 1 models (`55` `MA_2pl` + `108` Beta-Binomial), `0/163` 95% credible intervals exclude zero, while directional point estimates consistently separate weakly positive enumerative breadth from weakly negative irregularity and contextual NP agreement.*

### 3.2 Joint Within-POS 2-Factor 2PL SEMs (`sem_2factor_pos_results.csv`, $n_A \ge 3$)

| Model | $N$ | Breadth $\beta_{\text{breadth}}$ [95% CI] | Irregularity $\beta_{\text{irreg}}$ [95% CI] | Contrast $\Delta\beta = \beta_{\text{br}} - \beta_{\text{ir}}$ [95% CI] | $P(\Delta\beta > 0)$ | Residual $\rho_{\text{latent}}$ [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Verb_2fac`** (`v_breadth` + `v_irreg`) | `168` | `+0.084 [-0.176, +0.350]` | `-0.229 [-0.706, +0.248]` | `+0.313 [-0.237, +0.864]` | `0.870` | `-0.020 [-0.498, +0.488]` |
| **`Noun_2fac`** (`n_breadth` + `n_irreg`) | `169` | `+0.244 [-0.106, +0.607]` | `-0.238 [-0.779, +0.314]` | `+0.481 [-0.159, +1.123]` | `0.927` | `-0.272 [-0.835, +0.458]` |

---

## 4. Reproducing the Primary Track 1 Pipeline

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

# 0. Regenerate canonical N = 222 / 5-domain tables in analyses/grambank/data/
.venv/bin/python analyses/grambank/prepare.py

# 1. Dry-run validation (compiles/validates all Stan code & data blocks; zero MCMC sampling)
BB_DRY=1 Rscript analyses/grambank/fit_stage2_bb.R
SEM_DRY=1 Rscript analyses/grambank/latent_sem/fit_domain_sem.R

# 2. Full MCMC runs (scale BB_CORES / SEM_CORES or pass --cores=N as appropriate for your machine)
BB_CORES=4 Rscript analyses/grambank/fit_stage2_bb.R
SEM_CORES=4 Rscript analyses/grambank/latent_sem/fit_domain_sem.R

# 3. Render publication figures (Figs 1–6; works standalone from tracked CSVs via FORCE_CSV_FALLBACK=1)
for s in analyses/grambank/figures/make_fig*.R; do
  FORCE_CSV_FALLBACK=1 Rscript "$s"
done
```

---

*Provenance note: The earlier exploratory $N = 202$ (`38`-item `cat12`/`flex26`/`irreg13`, ADMIXTURE `ent`/`sqrt_het`/`f3k_est_pos`) phase has been archived outside the active repository and remains recoverable at git commit `e082562`.*
