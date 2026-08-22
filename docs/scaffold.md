# The scaffold contract

Everything the audit does depends on one object: an executable map from
concentration to waveform. This page specifies it, so you can substitute your own
closure, your own generator, or both, without touching the rest of the package.

## What the scaffold is

The manuscript writes it as two stages (eq:implemented-scaffold):

```
c --q_phi--> {a_i(c), b_i(c), theta_i(c)}_{i in P,Q,R,S,T} --G_M(.;omega_0)--> t_phi(c)
```

| Stage | Function | Status | Rests on |
|---|---|---|---|
| Structural prior | admissible support, channel, sign, reference, rank, smoothness | **fixed** | Independent electrophysiology and clinical ECG evidence. Enters only through the admissible set. |
| Closure `q_phi(c)` | `ppidm_pi.scaffold.closure` | **initial, then fitted** | Channels and affine slopes prespecified; E1 audits the observed response; E4 fits and gates corrections. |
| Generator `G_M(.;omega_0)` | `ppidm_pi.scaffold.waveform` | **fixed** | Canonical McSharry parameters at 60 bpm. Never refit by any experiment. |
| Residual `U_phi` | learned | **learned** | Score model; audited for concentration structure. |

What is deliberately absent: no membrane state, no action-potential-duration
surrogate, no Nernst quantity is passed to the generator. Prior physiology
restricts which closures are admissible; it does not compute one.

## Substituting your own closure

A closure is any callable `c -> (a, b, theta)` returning three length-5 NumPy
arrays ordered `[P, Q, R, S, T]`. It must satisfy one hard requirement:

```python
a, b, theta = my_closure(c_ref)
assert np.allclose(a, A_I) and np.allclose(b, B_I) and np.allclose(theta, THETA)
```

that is, it recovers the canonical morphology at the reference concentration
(eq:closure-family). Everything downstream assumes it, and `tests/test_scaffold.py`
checks it for the closures shipped here.

The closure currently implemented is additive and moves exactly one channel per
analyte, all of them on the T lobe:

| Analyte | Channel | Rule | Slope | Reference | Unit |
|---|---|---|---|---|---|
| K+ | T amplitude | `a_T + s (c - c_ref)` | `+0.1125` | 4.25 | mEq/L |
| Ca2+ | T phase | `wrap[theta_T + s (c - c_ref)]` | `-0.020` | 9.50 | mg/dL |
| Mg2+ | T width | `b_T + s (c - c_ref)` | `+0.020` | 1.95 | mg/dL |

Those slope values were prespecified. They were not estimated from the MIMIC
cohort and were not derived from the Nernst relation.

The composition `t_phi(c)` is `ppidm_pi.scaffold.scaffold_at(analyte, c)`. It is
named `scaffold_at` rather than `scaffold` so that it does not shadow the module
of that name: `import ppidm_pi.scaffold as s` would otherwise hand you the
function instead of the module.

## Substituting your own generator

A generator is any callable `(a, b, theta) -> ndarray of shape (L,)`. If you
replace `waveform`, be aware that the integrator settings are not incidental:

```python
solve_ivp(rhs, (0, period), [1.0, 0.0, 0.0], t_eval=ts,
          rtol=1e-10, atol=1e-12, method="LSODA", max_step=period / 2000)
ts = np.linspace(0.0, period, n_eval, endpoint=False)
```

Appendix B reports `J` converging to a relative spread below `5e-5` and `A` to an
absolute spread below `2e-7` across three finite-difference step sizes. A looser
tolerance does not resolve that, and a different sampling grid changes `||t||^2`
in the fourth decimal. After any change to the generator, run
`python scripts/scaffold_geometry.py --check docs/scaffold_geometry.txt`, which
compares numerically rather than byte-wise for the reasons in
[`reproducibility.md`](reproducibility.md).

### The phase convention is part of the contract

`t_eval` starts at `0` and the integrator starts from `(u, v, z) = (1, 0, 0)`,
that is `theta = 0`, which is where the R lobe sits. **Index 0 of every returned
waveform is therefore the R peak**, and the grid runs one full cycle from there.

This matters the moment real data is involved, because Pi is not shift
invariant. A real beat has to be resampled R-locked onto the same grid or it
scores near the isotropic null however normal it looks;
`ppidm_pi.ecg` and `notebooks/demo_ppidm_pi.ipynb` both demonstrate the
collapse. If you replace the generator with one that starts elsewhere in the
cycle, say at the P wave, every downstream Pi changes and the shipped beats no
longer align with it.

## Constraining a correction

A candidate correction `B(c)` must lie in the admissible set of
eq:admissible-set:

| Condition | Meaning |
|---|---|
| `B(c_ref) = 0` | the correction vanishes at the reference |
| `supp B in W` | supported only on the nominated phase window |
| `rank B <= r_max` | low rank |
| `sign <B'(c), e_star> = s_star` | the direction the prior supports |
| `\|\|B(c)\|\| <= Lambda_0` | bounded magnitude |
| `\|\|B''(c)\|\| <= Lambda_2` | bounded curvature |
| separate input path | nuisance covariates never enter through `c` |

**These hold by construction, not by penalty.** `ppidm_pi.admissible.ReducedRankSpline`
is parameterized so every member of the family is already admissible, and
`check_membership` verifies that property rather than filtering candidates. A
penalty term that merely discourages violations would contradict the
manuscript's first contribution, which is that prior knowledge enters as a
restriction on admissible closures rather than as another loss.

The window `W` is nominated by residual localization (eq:residual-localization),
not chosen by hand. `phase_windows()` fixes the five boundaries in phase from the
canonical lobe angles, so they depend on the scaffold and not on the data.

## Related

- `docs/datasets.md` for the data boundary.
- `docs/reproducibility.md` for what this repository can and cannot regenerate.
