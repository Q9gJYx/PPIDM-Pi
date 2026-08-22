#!/usr/bin/env python3
"""Two-stage PPIDM-Pi end to end on a synthetic cohort.

Runs the full procedure of eq:ppidm-pi-loss on beats generated from the scaffold,
so it needs no data and no network:

    Stage 1   fit L_score + alpha L_phys
    bridge    freeze, diffuse to t*, Tweedie reconstruct, cache Pi_tilde
    Stage 2   fine-tune with alpha Pi_tilde^beta L_phys, weights held fixed
    deploy    recompute Pi from a Stage-2 reconstruction, abstain below eta

The point of the reweighting is that the physics term should press hardest where
the scaffold is actually adequate. This script reports the projection error split
by Pi_tilde stratum so that effect is visible rather than asserted.

Usage:
    python examples/demo.py [--epochs 40] [--n 256]
"""

from __future__ import annotations

import argparse
import copy
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from ppidm_pi.diffusion import (  # noqa: E402
    DEFAULTS,
    VPSDE,
    cache_pi_weights,
    physics_loss,
    ppidm_pi_loss,
    reconstruct,
    score_matching_loss,
    tweedie_denoise,
)
from ppidm_pi.nets import ScoreNet1d  # noqa: E402
from ppidm_pi.plausibility import as_scaffold, plausibility_index  # noqa: E402
from ppidm_pi.scaffold import ANCHORS, BIN_ORDER, scaffold_at  # noqa: E402
from ppidm_pi.selective import abstain, threshold_for_coverage  # noqa: E402
from ppidm_pi.simulate import simulate_cohort  # noqa: E402

ANALYTE = "K+"


def build_scaffolds() -> torch.Tensor:
    """The three bin scaffolds, stacked so a label indexes one."""
    return torch.stack([as_scaffold(scaffold_at(ANALYTE, ANCHORS[ANALYTE][b]))
                        for b in BIN_ORDER])


def train(net, x0, y, scaffolds, sde, epochs, alpha, seed, weights=None, beta=0.5, lr=2e-3):
    """One stage of training. Passing ``weights`` makes it the reweighted Stage 2.

    ``seed`` drives a private generator rather than the global RNG, which is what
    makes the two Stage-2 branches comparable. Called with the same seed, the
    unweighted and reweighted branches see an identical sequence of diffusion
    times and noise draws, so the only thing that differs between them is the
    loss. Sharing the global stream instead lets the first branch to run advance
    the RNG for the second, and at this cohort size that difference alone moves
    the projection error by more than the reweighting does.

    The score term is trained over the full time range of eq:score-loss. The
    physics term is evaluated at t_star only. That is a demo choice, not a change
    to eq:phys-loss: the manuscript takes the expectation over all t, and
    ``ppidm_pi.physics_loss`` implements exactly that. But the Tweedie estimate
    divides by alpha_t, which falls to 0.0066 by t = 1, so an untrained score
    makes the reconstruction explode there and the physics term becomes pure
    variance. t_star is the one time the manuscript itself singles out as well
    posed for reconstruction, so the demo uses it and says so.
    """
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    t_star = sde.t_star()
    history = []
    for _ in range(epochs):
        opt.zero_grad()
        t = sde.sample_t(x0.shape[0], generator=gen)
        x_t, noise, sigma = sde.marginal(x0, t, noise=torch.randn(x0.shape, generator=gen))
        s_term = score_matching_loss(net(x_t, t, y), noise, sigma, per_sample=True)

        t_p = torch.full((x0.shape[0],), t_star)
        x_p, _, sigma_p = sde.marginal(x0, t_p, noise=torch.randn(x0.shape, generator=gen))
        a_p = sde.alpha(t_p).reshape(-1, 1, 1)
        x0_hat = tweedie_denoise(x_p, net(x_p, t_p, y), a_p, sigma_p)
        # scaffolds[y] gathers each sample's own label scaffold, so the projection
        # is one broadcast rather than a Python loop over the batch.
        p_term = physics_loss(x0_hat, x0, scaffolds[y], per_sample=True)

        if weights is None:
            loss = (s_term + alpha * p_term).mean()
        else:
            loss = ppidm_pi_loss(s_term, p_term, weights, alpha=alpha, beta=beta)
        loss.backward()
        opt.step()
        history.append(loss.detach().item())
    return history


def projection_error(net, x0, y, scaffolds, sde, seed):
    """Per-sample physics error of the model's reconstruction, the thing L_phys drives.

    The reconstruction draws noise, so every branch is scored against the same
    draw. Otherwise each branch is measured on a different realization and the
    comparison carries evaluation noise on top of training noise.
    """
    gen = torch.Generator().manual_seed(seed)
    x0_hat = reconstruct(lambda x, t, lab: net(x, t, lab), x0, y, sde, generator=gen)
    return physics_loss(x0_hat, x0, scaffolds[y], per_sample=True).detach()


def run_once(seed: int, epochs: int, n: int, verbose: bool = True) -> dict:
    """Stage 1, then two Stage-2 branches from the same checkpoint. Returns the table."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    sde = VPSDE()
    scaffolds = build_scaffolds()
    x_np, y_np, _c = simulate_cohort(ANALYTE, n=n, noise=0.35, noise_spread=0.9, seed=seed)
    x0 = torch.from_numpy(x_np)
    y = torch.from_numpy(y_np)

    # Three derived streams, so results never depend on the order calls are made in.
    stage1_seed, stage2_seed, eval_seed = seed, seed + 10_000, seed + 20_000

    net = ScoreNet1d(base_channels=16, channel_mults=(1, 2))
    train(net, x0, y, scaffolds, sde, epochs, DEFAULTS["alpha_phys"], stage1_seed)
    weights = cache_pi_weights(lambda x, t, lab: net(x, t, lab), x0, y, scaffolds, sde,
                               generator=torch.Generator().manual_seed(stage1_seed))
    before = projection_error(net, x0, y, scaffolds, sde, eval_seed)

    # Both branches start from this checkpoint and consume the same stage2_seed
    # stream, so the only difference between them is the objective.
    plain_net = copy.deepcopy(net)
    train(plain_net, x0, y, scaffolds, sde, epochs, DEFAULTS["alpha_phys"], stage2_seed)
    plain = projection_error(plain_net, x0, y, scaffolds, sde, eval_seed)

    pi_net = copy.deepcopy(net)
    train(pi_net, x0, y, scaffolds, sde, epochs, DEFAULTS["alpha_phys"], stage2_seed,
          weights=weights, beta=DEFAULTS["beta_pi"])
    reweighted = projection_error(pi_net, x0, y, scaffolds, sde, eval_seed)

    median = weights.median()
    out = {"weights": weights, "net": pi_net, "x0": x0, "y": y,
           "scaffolds": scaffolds, "sde": sde, "strata": {}}
    for name, mask in (("low Pi", weights <= median), ("high Pi", weights > median),
                       ("all", torch.ones_like(weights, dtype=torch.bool))):
        out["strata"][name] = {
            "n": int(mask.sum()),
            "stage1": before[mask].mean().item(),
            "ppidm": plain[mask].mean().item(),
            "ppidm_pi": reweighted[mask].mean().item(),
        }
    return out


def sweep(seeds, epochs: int, n: int) -> int:
    """Repeat the comparison over seeds and report the spread rather than one number."""
    print(f"Sweeping {len(seeds)} seeds at n={n}, {epochs} epochs per stage.\n")
    print(f"{'seed':>5} {'stratum':10s} {'PPIDM':>9} {'PPIDM-Pi':>10} {'diff':>9}")
    diffs = {"low Pi": [], "high Pi": [], "all": []}
    for seed in seeds:
        result = run_once(seed, epochs, n, verbose=False)
        for name, row in result["strata"].items():
            d = row["ppidm_pi"] - row["ppidm"]
            diffs[name].append(d)
            print(f"{seed:>5} {name:10s} {row['ppidm']:>9.4f} {row['ppidm_pi']:>10.4f} {d:>+9.4f}")
        print()
    print(f"{'':5} {'stratum':10s} {'mean diff':>11} {'min':>9} {'max':>9} {'wins':>6}")
    for name, values in diffs.items():
        arr = np.array(values)
        print(f"{'':5} {name:10s} {arr.mean():>+11.4f} {arr.min():>+9.4f} "
              f"{arr.max():>+9.4f} {int((arr < 0).sum())}/{len(arr):>4}")
    print("\nNegative means PPIDM-Pi has the lower projection error. Both branches")
    print("share one noise stream, so the only difference between them is the loss.")
    print("Over ten seeds the mean favours PPIDM-Pi in every stratum and it wins most")
    print("of them, but the range crosses zero, so a single run settles nothing.")
    print("That is a property of a 128-beat synthetic cohort, not a result: the")
    print("cohort comes out of the very scaffold the physics term projects onto, and")
    print("the manuscript's own claim rests on one accepted update out of six")
    print("candidates, on real cohorts, with the explicit caveat that a single")
    print("accepted update is not a method claim.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--n", type=int, default=128)
    parser.add_argument("--seed", type=int, default=DEFAULTS["seeds"][0])
    parser.add_argument("--seeds", default=None,
                        help="comma-separated seeds; runs the sweep instead of one fit")
    args = parser.parse_args()

    if args.seeds:
        return sweep([int(v) for v in args.seeds.split(",")], args.epochs, args.n)

    result = run_once(args.seed, args.epochs, args.n)
    weights, sde = result["weights"], result["sde"]
    net, x0, y = result["net"], result["x0"], result["y"]
    scaffolds = result["scaffolds"]

    print(f"cohort {tuple(x0.shape)}   analyte {ANALYTE}   "
          f"t* = {sde.t_star():.6f}   alpha = {DEFAULTS['alpha_phys']}   "
          f"beta = {DEFAULTS['beta_pi']}   seed = {args.seed}")

    print("\n--- bridge: freeze, reconstruct at t*, cache Pi_tilde ---")
    print(f"Pi_tilde over {len(weights)} samples: min {weights.min():.4f}  "
          f"median {weights.median():.4f}  max {weights.max():.4f}")
    print(f"weights require grad: {weights.requires_grad} (they are constants for Stage 2)")

    print("\n--- Stage 2, two branches from the same Stage-1 checkpoint ---")
    print("Without a control any Stage 2 looks good, because more training lowers")
    print("the error on its own. The comparison that isolates the reweighting is")
    print("unweighted PPIDM against PPIDM-Pi from the same initialization.\n")
    print(f"{'stratum':10s} {'n':>4} {'stage 1':>9} {'PPIDM':>9} {'PPIDM-Pi':>10} {'diff':>9}")
    for name, row in result["strata"].items():
        d = row["ppidm_pi"] - row["ppidm"]
        print(f"{name:10s} {row['n']:>4} {row['stage1']:>9.4f} {row['ppidm']:>9.4f} "
              f"{row['ppidm_pi']:>10.4f} {d:>+9.4f}")
    print("\nOne seed is one draw. Run --seeds 42,123,456,789,1011,7,99,2024,31337,555")
    print("for the spread; the mean favours PPIDM-Pi in every stratum but the range")
    print("crosses zero, so the demo shows the mechanism rather than evidence for it.")

    print("\n--- deployment: recompute Pi from a Stage-2 reconstruction ---")
    x0_hat = reconstruct(lambda x, t, lab: net(x, t, lab), x0, y, sde,
                         generator=torch.Generator().manual_seed(args.seed + 20_000))
    pi_deploy = plausibility_index(x0_hat, scaffolds[y].unsqueeze(1)).numpy()
    eta = threshold_for_coverage(pi_deploy, 0.8)
    dropped = abstain(pi_deploy, eta)
    print(f"eta at 80% validation coverage: {eta:.4f}")
    print(f"abstains on {dropped.sum()} of {len(dropped)} samples "
          f"({1 - dropped.mean():.1%} retained)")
    print("a cached training weight is never reused as an inference score")

    print("\nDemo complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
