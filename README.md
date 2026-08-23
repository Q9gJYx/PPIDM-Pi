# PPIDM-Pi: Auditing and Refining Partial-Physics Models

**A partial-physics model is only worth having if you can tell when its scaffold is wrong.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org)

Reference implementation for **"Auditing and Refining Partial-Physics Models: Scaffold
Adequacy, Local Identifiability and ECG-Based Electrolyte Inference"** by Juntang Wang,
Sheng'en Li, Yihan Wang, Duanduan Wang, Dongmian Zou and Shixin Xu (Zu Chongzhi Center,
Duke Kunshan University, and Dartmouth College). Equal contribution: Juntang Wang,
Sheng'en Li, Yihan Wang, Duanduan Wang. Corresponding author: Shixin Xu
(`shixin.xu@duke.edu`).

> Partial-physics models combine structural prior knowledge, uncertain closure relations
> and learned residual structure. Their value therefore depends on detecting when a
> specified scaffold is wrong and using that diagnosis to revise it. We develop this
> Audit-Refine view for electrocardiogram-based electrolyte inference. The executable
> scaffold is a reference-anchored, auditable concentration-to-morphology closure followed
> by a fixed phenomenological McSharry waveform generator. Electrophysiology and clinical
> ECG evidence specify admissible waveform regions, directions, reference points and
> smoothness constraints; they do not supply the missing serum-to-surface map. Orthogonal
> projection defines the Plausibility Index Pi. Rank-one Pi is a squared cosine on
> projective scaffold space, whereas its finite-rank extension requires rank-matched nulls.
> Local inverse information instead depends on the scaffold tangent and residual
> covariance. The audit therefore tests alignment, held-out concentration response,
> residual concentration dependence, tangent and Fisher information, inverse error, and
> robustness to representation, preprocessing and confounding. In analyte-specific
> MIMIC-IV-ECG cohorts, 4 of 7 analyte-scaffold evaluations pass their gate. Only the
> potassium reduced-rank spline is accepted: it lowers held-out MAE from 0.417 to 0.396
> mEq/L, a 5.0% relative reduction. Calcium and magnesium spline changes are smaller and
> unresolved. Fusing Pi with confidence reduces potassium AURC from 0.199 to 0.187,
> although a concentration-permutation control shows that only part of this gain is
> concentration specific. Low Pi is thus a prompt to audit the current forward model, not
> evidence that the ECG lacks information about an analyte.

## News

- **2026-08** Manuscript in preparation for the *Bulletin of Mathematical Biology* topical
  collection "Data-Driven and Theoretical Advances in Mathematical Biology".

## Method

1. **The executable scaffold.** A closure `q_phi` maps serum concentration to five lobe
   parameters, then a fixed McSharry generator turns those into a waveform. The generator
   is never refit. Prior physiology restricts which closures are admissible; it does not
   compute one.
2. **The Plausibility Index.** Orthogonal projection splits an observation into the part
   the scaffold represents and the part it does not, and Pi scores the split by energy
   share. At rank one this is exactly a squared cosine.
3. **Nulls, not raw scores.** A larger subspace scores higher for free, since
   `E[Pi_S] = r/L`. Everything reported is a null excess against a rank- and
   covariance-matched null.
4. **Audit then refine.** Five gates test alignment, biological validity, residual closure,
   inverse information and source attribution. A correction is proposed inside an
   admissible set and accepted only out of sample.

Beyond the paper, this repository adds one check the manuscript does not make. Every
synthetic signal here comes out of the scaffold, so any plausibility measured on it holds
by construction. `data/ptbxl_beats.npz` ships 64 real 12-lead beats from PTB-XL (CC BY 4.0)
so the scaffold can be pointed at hearts it did not generate: null excess is about +0.143,
the frontal limb leads score highest and V2 lowest, exactly as a single rotating dipole
predicts, and a quarter-beat phase error collapses Pi back toward the null. PTB-XL carries
no electrolyte labels, so this says the scaffold captures real ECG morphology and says
nothing about concentration inference. See [`data/README.md`](data/README.md).

## Installation

```bash
git clone https://github.com/Q9gJYx/PPIDM-Pi.git
cd PPIDM-Pi

# With conda
conda env create -f environment.yml
conda activate ppidm-pi

# Or with pip
pip install -e .

# Optional: notebook and plotting extras
pip install -e ".[demo]"
```

## Demo

Run the audit on Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Q9gJYx/PPIDM-Pi/blob/main/notebooks/demo_ppidm_pi.ipynb)

It builds the scaffold from scratch, verifies that Pi is a squared cosine, points the
scaffold at 64 real 12-lead beats it did not generate, shows a random rank-32 subspace
beating the true scaffold on raw Pi before null excess reverses the verdict, reproduces the
paper's Appendix B tangent numbers to every published digit, and runs the two-stage
PPIDM-Pi objective end to end. **Nothing is downloaded**: the scaffold is a synthetic ODE
and the 335 KB of real beats ship with the repository. About two minutes on a Colab CPU, no
GPU. See [`notebooks/demo_ppidm_pi.ipynb`](notebooks/demo_ppidm_pi.ipynb).

## Quick Start

```python
import torch
from ppidm_pi import (
    scaffold_at, as_scaffold, plausibility_index, null_excess, isotropic_null, convergence,
)

# t_phi(c): the closure at a concentration, then the fixed generator.
t = as_scaffold(scaffold_at("K+", 5.50))       # hyperkalaemic anchor, [256]
x = torch.randn(8, 12, 256)                    # a 12-lead batch

pi = plausibility_index(x, t)                  # [8], per lead then meaned
print(pi.shape, null_excess(pi.mean().item(), rank=1, length=256))
print("a rank-1 scaffold starts from", isotropic_null(1, 256))

# Tangent geometry: alignment and local information are different quantities.
g = convergence("K+")
print(f"J = {g['J']:.5g}   A = {g['A']:.6f}")  # 0.00020598   0.043507
```

## Substituting your own closure

Any callable `c -> (a, b, theta)` returning three length-5 arrays works, provided it
recovers the canonical morphology at the reference concentration:

```python
import numpy as np
from ppidm_pi.scaffold import A_I, B_I, THETA, waveform

def my_closure(c):
    a, b, theta = A_I.copy(), B_I.copy(), THETA.copy()
    a[4] = a[4] + 0.1125 * (c - 4.25)          # your rule here
    return a, b, theta

assert np.allclose(np.concatenate(my_closure(4.25)), np.concatenate((A_I, B_I, THETA)))
t = waveform(*my_closure(5.5))
```

See [`docs/scaffold.md`](docs/scaffold.md) for the full contract, including what the
admissible set requires of a correction.

## Repository Structure

```
PPIDM-Pi/
├── ppidm_pi/
│   ├── scaffold.py       # closure q_phi and the fixed McSharry generator G_M
│   ├── plausibility.py   # Pi, its finite-rank and whitened forms, matched nulls
│   ├── geometry.py       # tangent J and A, Fisher information, projective separation
│   ├── admissible.py     # residual localization and the constrained closure update
│   ├── diffusion.py      # VP-SDE, PPIDM objectives, the two-stage Pi bridge
│   ├── selective.py      # abstention, selective risk, normalized AURC
│   ├── nets.py           # score network and classifier; not specified by the paper
│   ├── simulate.py       # synthetic cohorts for the demo; no substitute for MIMIC
│   ├── ecg.py            # 64 open PTB-XL beats, so the audit can meet a real heart
│   └── data.py           # the MIMIC-IV-ECG boundary; nothing is redistributed
├── notebooks/
│   └── demo_ppidm_pi.ipynb    # Colab-runnable audit, outputs committed
├── scripts/
│   ├── scaffold_geometry.py   # regenerates every Appendix B number
│   ├── build_ptbxl_beats.py   # rebuilds data/ptbxl_beats.npz from PhysioNet
│   └── smoke_test.py          # the notebook's claims without Jupyter or a network
├── examples/demo.py           # two-stage PPIDM-Pi end to end, with a seed sweep
├── tests/                     # one module per source module, plus test_paper_numbers.py
├── data/
│   ├── ptbxl_beats.npz        # 64 real beats, PTB-XL, CC BY 4.0, 335 KB
│   └── README.md              # provenance, licence and what it cannot show
├── docs/
│   ├── scaffold.md            # the interface contract
│   ├── datasets.md            # MIMIC-IV-ECG access and the linkage protocol
│   ├── dependencies.md        # provenance and attribution
│   ├── reproducibility.md     # public and credentialed checks
│   └── scaffold_geometry.txt  # committed output of the geometry script
├── CITATION.cff   .zenodo.json   environment.yml   LICENSE
```

## Hyperparameters

| Parameter | Symbol | Value | Description |
|---|---|---|---|
| `beta_min`, `beta_max` | | 0.1, 20 | VP-SDE linear noise schedule, `t` in (0, 1] |
| training time | `t` | `U(1e-5, 1)` | sampling distribution |
| score weighting | `lambda(t)` | `sigma_t^2` | denoising score matching |
| physics weighting | `w(t)` | constant | `alpha` carries the scale |
| reverse steps | | 1000 | ancestral sampler |
| reconstruction time | `t*` | 0.258960 | **defined** by `alpha_t = sigma_t = 1/sqrt(2)`, not tuned |
| physics weight | `alpha` | 0.1 | Stage 1 |
| reweighting exponent | `beta` | 0.5 | Stage 2, validation selected (`beta = 1` is the candidate baseline) |
| coverage grid | `zeta` | 0.6, 0.7, 0.8, 0.9 | AURC is normalized by the 0.3 window width |
| seeds | | 42, 123, 456, 789, 1011 | algorithmic replicates within one fixed split |

## Development

```bash
pytest                                    # 346 tests, about 15 seconds
python scripts/scaffold_geometry.py       # regenerate the Appendix B report
python scripts/scaffold_geometry.py --check docs/scaffold_geometry.txt
python scripts/build_ptbxl_beats.py --check   # verify the shipped beats
python scripts/smoke_test.py              # no Jupyter, no network
python examples/demo.py                   # two-stage fit on synthetic beats
python examples/demo.py --seeds 42,123,456,789,1011   # the honest seed sweep
ruff check .
mypy ppidm_pi/
```

`tests/test_paper_numbers.py` is worth singling out: it checks the published tables against
each other and against the relations the manuscript states, so the repository cannot drift
from the paper without a test going red.

## Reproducibility

The scaffold is a synthetic ODE, so everything analytic in the paper regenerates here
exactly. `python scripts/scaffold_geometry.py --check docs/scaffold_geometry.txt` verifies
that every value the Appendix B report prints still matches, and it matches the copy
released with the manuscript too. The comparison is numeric rather than byte-wise: the
report prints a few quantities that are zero in exact arithmetic, such as the
finite-difference convergence spreads and the exact rank-two potassium degeneracy, and
those land wherever a given BLAS and SciPy build's roundoff puts them. Everything empirical
comes from MIMIC-IV-ECG under a data use agreement that requires credentialed access and
forbids redistribution. This public repository therefore does not redistribute protected
records or patient-level derived artifacts. It provides the reference implementation,
executable analytic checks and paper-number consistency tests;
[`docs/reproducibility.md`](docs/reproducibility.md) records the exact public/credentialed
boundary.

## Dependencies and Attribution

The McSharry generator is a clean reimplementation from the equations and Table 1 of
McSharry et al. (2003), not a port, and no third-party source is vendored here. The score
network and classifier are implementation choices: the manuscript specifies no
architecture, and nothing in `ppidm_pi/nets.py` should be read as part of the method. See
[`docs/dependencies.md`](docs/dependencies.md) for the full provenance table.

## Acknowledgments

We thank the authors of the McSharry dynamical ECG model, whose generator this work treats
as its fixed waveform stage, and the MIMIC-IV and MIMIC-IV-ECG teams at PhysioNet for
curating the records the empirical work depends on. The demo's real beats come from
PTB-XL (Wagner et al. 2020), released under CC BY 4.0.

## Citation

```bibtex
@article{wang2026auditing,
  title   = {Auditing and Refining Partial-Physics Models: Scaffold Adequacy,
             Local Identifiability and ECG-Based Electrolyte Inference},
  author  = {Wang, Juntang and Li, Sheng'en and Wang, Yihan and Wang, Duanduan
             and Zou, Dongmian and Xu, Shixin},
  year    = {2026},
  note    = {In preparation}
}
```

A machine-readable [CITATION.cff](CITATION.cff) is also provided, which GitHub renders into
a "Cite this repository" button on the project page.

## License

Released under the MIT License. See [LICENSE](LICENSE) for details.
