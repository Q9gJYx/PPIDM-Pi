# Data directory

Two things live here, and the distinction between them is the whole point.

## What is **not** here: the manuscript's cohorts

**No MIMIC recordings, no derived cohort, no checkpoints.**

The manuscript's cohorts come from MIMIC-IV-ECG v1.0 linked to MIMIC-IV
laboratory events. That distribution requires credentialed PhysioNet access and
completion of CITI human-subjects training, and its data use agreement forbids
redistribution, so nothing derived from it can be shipped here. Every empirical
table in the paper rests on it, and none of them are recomputed in this
repository.

See [`../docs/datasets.md`](../docs/datasets.md) for the access route, the
linkage and split protocol, and the expected on-disk shape if you do have
access.

## What **is** here: `ptbxl_beats.npz` (335 KB)

Sixty-four real 12-lead beats, so the audit can be pointed at hearts the
scaffold did not generate.

Every other signal in this repository comes out of `ppidm_pi.scaffold`, which
makes any plausibility computed on it circular: the scaffold aligns with its own
output by construction. These beats break that circle. They answer one question
the synthetic cohort cannot, namely whether the McSharry scaffold represents
real ECG morphology above chance, and they answer it on data anyone can
download.

They cannot answer anything about electrolytes. PTB-XL carries no serum
measurements, so it supports no claim about concentration inference. It is a
check on the scaffold, not a reproduction of the paper.

| | |
|---|---|
| Source | PTB-XL, a large publicly available electrocardiography dataset, v1.0.3 |
| Location | <https://physionet.org/content/ptb-xl/1.0.3/> |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| Redistribution | Permitted with attribution, which is why these beats are committed rather than downloaded |
| Selection | Report exactly `sinusrhythmus normales ekg`, human-validated, no annotation for baseline drift, static noise, burst noise, electrode problems, extra beats or pacing; sorted by ECG id; one record per patient; first 64 |
| Preprocessing | 100 Hz tranche, gain 1000 adu/mV, R peaks from lead II, cut R-to-R, resampled to L = 256, median across beats, per-lead DC removed |
| Storage | int16 with a per-record scale, as PTB-XL itself stores samples; round-trips to within 2e-8 of float64 |
| Rebuild | `python scripts/build_ptbxl_beats.py` |
| Verify | `python scripts/build_ptbxl_beats.py --check` |
| Load | `from ppidm_pi.ecg import load_ptbxl_beats` |

Index 0 of the sample axis is the R peak. That is the scaffold's own phase
convention: the McSharry generator integrates from theta = 0, where the R lobe
sits. A beat aligned any other way scores near the isotropic null however normal
it looks, which the notebook demonstrates directly.

### Attribution

> Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D., Lunze, F. I.,
> Samek, W., and Schaeffter, T. (2020). PTB-XL, a large publicly available
> electrocardiography dataset. *Scientific Data* 7, 154.
> <https://doi.org/10.1038/s41597-020-0495-6>

> Goldberger, A., Amaral, L., Glass, L., Hausdorff, J., Ivanov, P. C., Mark, R.,
> Mietus, J. E., Moody, G. B., Peng, C. K., and Stanley, H. E. (2000).
> PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research
> resource for complex physiologic signals. *Circulation* 101(23), e215-e220.

The paper itself does not use PTB-XL and makes no claim resting on it. This
artifact is a property of the repository, not of the manuscript.
