# Track 2 — Morphological Paradigm Predictability (*i-Complexity*) (`analyses/paradigm/`)

End-to-end reproducible pipeline evaluating **integrative morphological complexity** (*i-complexity*: Ackerman & Malouf 2013; Cotterell et al. 2018; Wu et al. 2019)—the cross-validated conditional cross-entropy (in bits) of predicting inflected wordforms across paradigms—and its relationship with fixed-reference cross-family population-genetic admixture (`f3_fixed`) and lexical token frequency across **56 GeLaTo-linked languages** (**106 paradigm units**, **12 linguistic families**).

---

## 1. Directory Layout

| Path | Description |
| :--- | :--- |
| [`ingestion/`](ingestion/) | NFC/orthographic hygiene, syncretism deduplication, 3-rule Union-Find root-cognate grouping (`grouping.py`), unsupervised vowel-harmony pre-abstraction (`harmony_malouf.py`; Sukhotin 1962, Goldsmith & Xanthos 2009, and this pipeline's affix-vowel archiphoneme check; name retained for backward-compatible artifact naming), and deterministic SHA-256 CV splits (`splits.py`); raw downloads live in [`data_fetching/fetch_sources.py`](../../data_fetching/fetch_sources.py). |
| [`frequencies/`](frequencies/) | Script-pure UD-POS + 5-step EM homograph matching (`match_paradigms.py`) and `topfreq120` splits; corpus downloads live in [`data_fetching/fetch_frequencies.py`](../../data_fetching/fetch_frequencies.py) (with [`data_fetching/mgn_language_map.py`](../../data_fetching/mgn_language_map.py)). |
| [`mgl/`](mgl/) | Zero-language-tuned **Multi-Locus Autosegmental Vowel-Tier Minimal Generalization Learner** (Albright & Hayes 2002/2003 Mikheev $\pi_L(0.75)$ + residue impugnment $\pi_U(0.95)$ + proper Dirichlet escape over $\Sigma^*$) and Chu–Liu–Edmonds / $k=3$ PoE paradigm topology evaluator (`evaluate_mgl.py`). |
| [`neural/`](neural/) | **3-Seed Hard-Monotonic Neural Transducer** (Wu & Cotterell 2019 exact anti-diagonal wavefront forward DP over $\Sigma^*$ + batched string-marginal beam search on `mps`/`cuda`/`cpu`). |
| [`stage2/`](stage2/) | Separate 1-row-per-`glottocode` Verb (`V`) & Noun (`N`) data assembly (`prepare_stage2.py`), precision-weighted phylogenetic/spatial Berkson Stage-2 `f3_fixed` regressions (`fit_stage2.R`), and two-level token-frequency entrenchment models (`fit_entrenchment.R`). |
| [`data/`](data/) | Cryptographic provenance manifests (`provenance_manifest.csv`, `freq_provenance.csv`), `unit_summary.csv`, `frequencies/freq_summary.csv`, `cell_maps/` (`*_cells.csv`, `*_sounds.csv`), plus gitignored `lexicons/`, `lexicons_malouf/`, `splits/`, `frequencies/*_freq.csv`, `splits_freq/`. |
| [`results/`](results/) | Tracked unit-level MGL (`results/mgl/unit_outcomes_*.csv`) & Neural (`results/neural/unit_outcomes_uniform120.csv`) outcomes and Stage-2 / Entrenchment / Figure-fallback summary CSVs (`results/stage2/*.csv`). |
| [`figures/`](figures/) | Publication-grade cross-linguistic, validation, specification-curve, family-trajectory, entrenchment, maximal-model anatomy, and MGL-vs-BiLSTM synthesis/validity/replication figures (`fig1`–`fig10`; see [`figures/README.md`](figures/README.md)). |

---

## 2. End-to-End Reproduction Commands

All Python and R scripts run with explicit single-thread BLAS/OpenMP caps:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

# 0. Clone pinned external repositories (external/glottolog-cldf, external/grambank, external/languages-of-the-world)
bash data_fetching/fetch_external.sh

# 1. Fetch & SHA-256-verify paradigm sources + build lexicons, harmony pre-abstraction tables (`lexicons_malouf`), and CV splits
.venv/bin/python data_fetching/fetch_sources.py --workers 4
.venv/bin/python analyses/paradigm/ingestion/build_lexicons.py

# 2. Fetch & SHA-256-verify open token-frequency corpora + match onto paradigms & build topfreq120 splits
.venv/bin/python data_fetching/fetch_frequencies.py --workers 2
.venv/bin/python analyses/paradigm/frequencies/match_paradigms.py

# 3. Evaluate Multi-Locus Vowel-Tier MGL across all 4 regimes
.venv/bin/python -m analyses.paradigm.mgl.evaluate_mgl --regime uniform120 --max-workers 6
.venv/bin/python -m analyses.paradigm.mgl.evaluate_mgl --regime uniform120 --lexicons-dir analyses/paradigm/data/lexicons_malouf --model-name malouf --max-workers 6
.venv/bin/python -m analyses.paradigm.mgl.evaluate_mgl --regime topfreq120 --splits-dir analyses/paradigm/data/splits_freq --max-workers 6
.venv/bin/python -m analyses.paradigm.mgl.evaluate_mgl --regime uniform480 --max-workers 6

# 4. Evaluate 3-seed Hard-Monotonic Neural Transducer across all 106 units (94 orth + 12 phon; --units optional)
TORCH_NUM_THREADS=2 .venv/bin/python -m analyses.paradigm.neural.train_eval \
  --regime uniform120 --device auto --num-threads 2

# 5. Prepare Stage-2 datasets, run dry-run validation, and fit Bayesian Berkson + entrenchment models (MGL & BiLSTM)
.venv/bin/python analyses/paradigm/stage2/prepare_stage2.py
PARA_DRY=1 PARA_POS=V,N Rscript analyses/paradigm/stage2/fit_stage2.R --learner=mgl
PARA_DRY=1 PARA_POS=V,N Rscript analyses/paradigm/stage2/fit_stage2.R --learner=neural
ENT_DRY=1 ENT_POS=V,N Rscript analyses/paradigm/stage2/fit_entrenchment.R --learner=mgl
ENT_DRY=1 ENT_POS=V,N Rscript analyses/paradigm/stage2/fit_entrenchment.R --learner=neural
PARA_CORES=4 PARA_POS=V,N Rscript analyses/paradigm/stage2/fit_stage2.R --learner=mgl
PARA_CORES=4 PARA_POS=V,N Rscript analyses/paradigm/stage2/fit_stage2.R --learner=neural
ENT_CORES=4 ENT_POS=V,N Rscript analyses/paradigm/stage2/fit_entrenchment.R --learner=mgl
ENT_CORES=4 ENT_POS=V,N Rscript analyses/paradigm/stage2/fit_entrenchment.R --learner=neural

# 6. Render publication figures (Figs 1–10; works standalone from tracked CSVs via FORCE_CSV_FALLBACK=1)
for s in analyses/paradigm/figures/make_fig*.R; do
  FORCE_CSV_FALLBACK=1 Rscript "$s"
done

# 7. Run automated repository test suite (common, Track 1, and Track 2 tests)
.venv/bin/python -m pytest -m "not slow"
```

---

## 3. Headline Empirical Summary Tables

### 3.1 Multi-Regime Paradigm Predictability & Validation (`results/mgl/` & `results/neural/`)

| Regime / Model | Units | Held-Out Lemmas | Median $H_{\text{tree}}$ (IQR) [bits] | Median $\text{Rel}_{\text{tree}}$ | Median $\text{Acc}_{\text{tree}}$ | Key Validation Result |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **MGL `uniform120`** (Primary) | `106` (`94` orth + `12` phon) | `58,896` | `0.5924` (`0.3050–1.3759`) | `0.9479` | `0.9652` | Baseline cross-linguistic *i-complexity* across 56 languages / 12 families |
| **MGL `uniform120_malouf`** | `33` (`29` orth + `4` phon) | `18,655` | `0.3679` (`0.2065–0.8222`) | `0.9630` | `0.9740` | $r = 0.9879$ ($0.9917$ `orth`) vs. raw Vowel-Tier MGL |
| **MGL `topfreq120`** | `74` (`74` orth) | `28,454` | `0.7635` (`0.3362–1.5743`) | `0.9332` | `0.9532` | $r = 0.9801$ vs. `uniform120`; higher $H_{\text{tree}}$ in `70.3%` (`52/74`) of units |
| **MGL `uniform480`** | `73` (`61` orth + `12` phon) | `83,588` | `0.4351` (`0.2235–0.7441`) | `0.9709` | `0.9774` | $r = 0.9375$ vs. `uniform120`; lower $H_{\text{tree}}$ in `90.4%` (`66/73`) of units |
| **Neural BiLSTM `uniform120`** (3-seed) | `106` (`94` orth + `12` phon) | `58,896` | `0.5950` (`0.2630–1.1863`) | `0.8672` | `0.9236` | $r = 0.8393$, Spearman $\rho = 0.8768$ vs. Vowel-Tier MGL (`94` orth: $r = 0.8391$, $\rho = 0.8789$) |

### 3.2 Stage-2 Cross-Linguistic `f3_fixed` Regressions: MGL vs. Neural BiLSTM (`results/stage2/stage2_{results,neural_results}_{V,N}.csv`)

Standardized posterior slopes per 1 SD of cross-family `f3_fixed` under the maximal Phylogenetic + 3D spherical GP specification (`y | se(se_y, sigma = TRUE) ~ 1 + x + z_log_C_distinct + z_log_navail + source_prov + z_pop + z_area + (1 | gr(lang, cov = A)) + gp(sx, sy, sz)`, `Normal(0, 0.5)` slope prior, ROPE `[-0.15, +0.15]`):

| POS | Specification (`f3_fixed`) | $N$ | MGL $\beta$ [95% CI] | MGL $\text{BF}_{01}$ / ROPE | BiLSTM $\beta$ [95% CI] | BiLSTM $\text{BF}_{01}$ / ROPE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Verbs (`V`)** | **`maximal`** (`main`, $n_A \ge 3$) | `42` | `-0.159 [-0.349, +0.066]` | `1.52` / `0.418` | `-0.150 [-0.457, +0.203]` | `2.01` / `0.434` |
| **Verbs (`V`)** | `mundlak_wb` (within-family) | `42` | `-0.199 [-0.389, +0.008]` | `0.70` / `0.292` | `-0.307 [-0.632, +0.027]` | `0.53` / `0.154` |
| **Verbs (`V`)** | `cutoff_n5` (`main`, $n_A \ge 5$) | `41` | `-0.171 [-0.358, +0.060]` | `1.29` / `0.387` | `-0.156 [-0.468, +0.213]` | `1.93` / `0.406` |
| **Verbs (`V`)** | `strict_links` (`strict`, $n_A \ge 3$) | `37` | `-0.071 [-0.351, +0.208]` | `3.11` / `0.662` | `-0.194 [-0.608, +0.199]` | `1.56` / `0.382` |
| **Verbs (`V`)** | `berkson_20draw` (20-draw Stage-1) | `42` | `-0.154 [-0.352, +0.083]` | `1.70` / `0.452` | `-0.144 [-0.456, +0.214]` | `2.05` / `0.443` |
| **Verbs (`V`)** | `me_baseline` (`me(x, x_sd)`) | `42` | `-0.180 [-0.392, +0.060]` | `1.22` / `0.354` | `-0.177 [-0.511, +0.212]` | `1.71` / `0.380` |
| **Nouns (`N`)** | **`maximal`** (`main`, $n_A \ge 3$) | `47` | `+0.091 [-0.236, +0.407]` | `2.61` / `0.566` | `+0.168 [-0.168, +0.490]` | `1.80` / `0.419` |
| **Nouns (`N`)** | `mundlak_wb` (within-family) | `47` | `+0.074 [-0.268, +0.410]` | `2.62` / `0.569` | `+0.116 [-0.245, +0.456]` | `2.28` / `0.505` |
| **Nouns (`N`)** | `cutoff_n5` (`main`, $n_A \ge 5$) | `46` | `+0.118 [-0.212, +0.438]` | `2.35` / `0.525` | `+0.197 [-0.145, +0.520]` | `1.50` / `0.367` |
| **Nouns (`N`)** | `strict_links` (`strict`, $n_A \ge 3$) | `42` | `+0.083 [-0.207, +0.379]` | `2.90` / `0.631` | `+0.066 [-0.245, +0.364]` | `2.92` / `0.617` |
| **Nouns (`N`)** | `berkson_20draw` (20-draw Stage-1) | `47` | `+0.079 [-0.253, +0.411]` | `2.65` / `0.577` | `+0.159 [-0.191, +0.496]` | `1.89` / `0.432` |
| **Nouns (`N`)** | `me_baseline` (`me(x, x_sd)`) | `47` | `+0.110 [-0.238, +0.465]` | `2.30` / `0.511` | `+0.186 [-0.179, +0.534]` | `1.63` / `0.377` |

*Across native-learner `f3_fixed` entropy models, `21/22` Verb (`19/20` `h_tree`, with the lone exception `loo_no_space` at `-0.189 [-0.350, -0.005]`) and `22/22` Noun (`20/20` `h_tree`) MGL `95%` CIs—and `19/19` Verb (`17/17` `h_tree`) and `19/19` Noun (`17/17` `h_tree`) BiLSTM `95%` CIs—include zero (see [`stage2/README.md`](stage2/README.md) for the full Block 1 / Block 2 grid and sampler diagnostics).*

### 3.3 Two-Level Token-Frequency Entrenchment: MGL vs. Neural BiLSTM (`results/stage2/entrenchment_{results,neural_results}_{V,N}.csv`, `all_lemmas`, `f3_fixed`, $n_A \ge 3$)

| Learner | POS Sample | Languages / Lemmas | Within-Language Frequency Slope $b_{\text{freq}}$ [95% CI] | $P(b_{\text{freq}} > 0)$ | Cross-Level `f3_fixed × Freq` ($b_{\text{int}}$) | $\text{BF}_{01}$ (`b_int = 0`) | ROPE (`b_int`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MGL** | **Verbs (`V`)** | `42` / `19,784` | `+0.096 [+0.053, +0.138]` SD | `1.0000` (`38/42 > 0`) | `-0.002 [-0.044, +0.041]` | `23.20` | `1.000` |
| **BiLSTM** | **Verbs (`V`)** | `42` / `19,784` | `+0.094 [+0.064, +0.122]` SD | `1.0000` (`39/42 > 0`) | `-0.021 [-0.049, +0.009]` | `12.88` | `1.000` |
| **MGL** | **Nouns (`N`)** | `44` / `26,060` | `+0.031 [+0.014, +0.047]` SD | `0.9992` (`42/44 > 0`) | `-0.001 [-0.019, +0.016]` | `55.05` | `1.000` |
| **BiLSTM** | **Nouns (`N`)** | `44` / `26,060` | `+0.037 [+0.014, +0.060]` SD | `0.9986` (`36/44 > 0`) | `+0.006 [-0.017, +0.030]` | `36.81` | `1.000` |
