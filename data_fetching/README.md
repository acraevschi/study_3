# External Data Acquisition (`data_fetching/`)

Centralized, reproducible download and cryptographic SHA-256 verification scripts for all third-party linguistic, morphological, and corpus resources used across **Track 1** ([`analyses/grambank/`](../analyses/grambank/README.md)) and **Track 2** ([`analyses/paradigm/`](../analyses/paradigm/README.md)). All downloaded assets land in the gitignored `external/` directory rather than being redistributed in git.

---

## Files

| File | Purpose | Outputs / Manifests |
| :--- | :--- | :--- |
| [`fetch_external.sh`](fetch_external.sh) | Clones pinned upstream repositories (`grambank/grambank` `v1.0.3`, `glottolog/glottolog-cldf` `v5.3`, `languages-of-the-world` `0.2.0`, `unimorph-fin`, `unimorph-ita`, `morph-it`) at exact commits. | `external/{grambank,glottolog-cldf,languages-of-the-world,unimorph-fin,unimorph-ita,morph-it}/` |
| [`fetch_sources.py`](fetch_sources.py) | Downloads and SHA-256-verifies Track 2 morphological paradigm sources (Paralex Zenodo packages, CELEX English verbs `external/paradigm_sources/celex/english-v.csv`, Morph-it! v0.48, PoliMorf 0.6.7, VESUM v6.8.6, UniMorph checkouts, SIGMORPHON 2020 Uralic tables). | `external/paradigm_sources/` + tracked [`analyses/paradigm/data/provenance_manifest.csv`](../analyses/paradigm/data/provenance_manifest.csv) |
| [`fetch_frequencies.py`](fetch_frequencies.py) | Downloads and SHA-256-verifies Track 2 open-corpus token frequency sources (Universal Dependencies `v2.15` `@r2.15`, Leipzig Corpora Collection static wordlists, `wordfreq` `v3.1.1`). | `external/freq_sources/` + tracked [`analyses/paradigm/data/freq_provenance.csv`](../analyses/paradigm/data/freq_provenance.csv) |
| [`mgn_language_map.py`](mgn_language_map.py) | Language-code canonicalization and living-language constants (`EXTINCT_BLACKLIST`, `MGN_LIVING_LANGS_64`, `canonical_iso`) used by `fetch_frequencies.py`. | Imported by `data_fetching/fetch_frequencies.py` |

---

## Reproduction Commands

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

# 1. Clone pinned external repositories (Grambank v1.0.3, Glottolog CLDF v5.3, languages-of-the-world, etc.)
bash data_fetching/fetch_external.sh

# 2. Fetch & SHA-256-verify Track 2 paradigm sources -> analyses/paradigm/data/provenance_manifest.csv
.venv/bin/python data_fetching/fetch_sources.py --workers 4

# 3. Fetch & SHA-256-verify Track 2 token-frequency corpora -> analyses/paradigm/data/freq_provenance.csv
.venv/bin/python data_fetching/fetch_frequencies.py --workers 2
```

---

## Population-Genetic $F_2$ Source Note (Offline `f3.R` Recomputation)

Derived cross-family `f3_fixed` and `f4` scores are tracked directly in [`analyses/common/data/f3_fixed_scores.csv`](../analyses/common/data/f3_fixed_scores.csv), so routine Track 1 and Track 2 runs do **not** require downloading raw $F_2$ blocks. To recompute `f3_fixed_scores.csv` from scratch via [`analyses/common/f3.R`](../analyses/common/f3.R), download the precomputed `F2results/` archive from:

- **Paper:** Graff, A., Blasi, D. E., Ringen, E. J., Bajić, V., Bavelier, D., Shimizu, K. K., Pakendorf, B., Barbieri, C., & Bickel, B. (2025). Patterns of genetic admixture reveal similar rates of borrowing across diverse scenarios of language contact. *Science Advances*, 11(35), eadv7521. https://doi.org/10.1126/sciadv.adv7521
- **Dataset:** Zenodo record `15263706` (https://doi.org/10.5281/zenodo.15263706, `geneticAdmixture-linguisticDiffusion.zip`, CC BY 4.0).
