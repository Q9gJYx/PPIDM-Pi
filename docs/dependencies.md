# Dependencies and attribution

## What is ours and what is not

| Component | Authored by | Status | Licence |
|---|---|---|---|
| Plausibility Index, audit gates, admissible set | this work | original | MIT |
| Two-stage PPIDM-Pi objective | this work | original | MIT |
| Tangent geometry and projective separation | this work | original | MIT |
| McSharry limit-cycle ECG generator | McSharry, Clifford, Tarassenko and Smith (2003) | clean reimplementation from the published equations and Table 1 | model is published, our code is MIT |
| VP-SDE and denoising score matching | Song et al. (2021) | standard formulation, reimplemented | our code is MIT |
| Tweedie one-step denoiser | standard result | reimplemented | our code is MIT |
| Score network and bin classifier | this work | implementation choice, **not specified by the paper** | MIT |
| MIMIC-IV-ECG | PhysioNet | **not redistributed**, see `docs/datasets.md` | PhysioNet credentialed DUA |

**No third-party source code is vendored in this repository.** The McSharry
generator is written from the equations in the published paper, not ported from
any implementation of it.

## Runtime dependencies

| Package | Floor | Used by |
|---|---|---|
| `numpy` | 1.24 | everything |
| `scipy` | 1.10 | `solve_ivp` in the generator |
| `torch` | 2.0 | plausibility, diffusion, networks |

`ppidm_pi.scaffold`, `ppidm_pi.geometry` and `ppidm_pi.admissible` import only
NumPy and SciPy. That is deliberate: `scripts/scaffold_geometry.py` regenerates
every Appendix B number, and it should not need a deep-learning install to do it.

Optional extras: `dev` adds pytest, ruff and mypy; `demo` adds matplotlib and
jupyter for the notebook.

## Provenance of the geometry script

`scripts/scaffold_geometry.py` corresponds to the script Appendix B refers to
when it says the script and its output are released with the code. It is a
rewrite that computes everything through `ppidm_pi`, rather than a second
independent implementation, and its report is byte-for-byte identical to the copy
held alongside the manuscript. That identity is the check: an earlier version of
this repository carried a separate McSharry integration with different solver
settings, a different grid length and a different angle convention, and a
reviewer asking which one produced a given figure would have got two answers.

## Citing the underlying model

```bibtex
@article{mcsharry2003dynamical,
  title   = {A dynamical model for generating synthetic electrocardiogram signals},
  author  = {McSharry, Patrick E. and Clifford, Gari D. and Tarassenko, Lionel
             and Smith, Leonard A.},
  journal = {IEEE Transactions on Biomedical Engineering},
  volume  = {50}, number = {3}, pages = {289--294}, year = {2003},
  doi     = {10.1109/TBME.2003.808805}
}
```
