#!/usr/bin/env python3
"""Rock-Paper-Scissors: REINFORCE vs A2C (optionally FP-style REINFORCE).

  python scripts/run_rps.py --episodes 600
  python scripts/run_rps.py --episodes 1200 --horizon 10 --fp
Outputs go to outputs/rps/ (see README for every file).
"""
from __future__ import annotations
import argparse
from pathlib import Path

from _common import ROOT, run_reinforce_vs_a2c, save_net, summarize, policy_probs
from mg.envs import RPSGame, RPSRepeatedHistoryGame
from mg.policy_grad import train_reinforce_fictitious_play
from mg.utils import RunConfig, set_seed
from mg.viz import save_log_csv, plot_compare


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=600)
    p.add_argument("--horizon", type=int, default=1,
                   help=">1 uses repeated RPS with previous-action-pair state")
    p.add_argument("--fp", action="store_true", help="also train FP-style averaged REINFORCE")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--outdir", default=str(ROOT / "outputs" / "rps"))
    a = p.parse_args()

    env = RPSGame() if a.horizon <= 1 else RPSRepeatedHistoryGame(horizon=a.horizon)
    cfg = RunConfig(seed=a.seed, episodes=a.episodes, max_steps_per_episode=max(1, a.horizon),
                    gamma=0.95, lr=a.lr, batch_size=64, device="cpu")
    out = Path(a.outdir)
    res = run_reinforce_vs_a2c(env, cfg, out, "RPS")

    if a.fp:
        print(f"[RPS] training REINFORCE + FP averaging for {cfg.episodes} episodes ...", flush=True)
        set_seed(cfg.seed)
        (f1, f2), log_fp = train_reinforce_fictitious_play(env, cfg, out)
        save_net(f1, out, "reinforce_fp_pi1"); save_net(f2, out, "reinforce_fp_pi2")
        save_log_csv(out / "reinforce_fp_log.csv", log_fp)
        plot_compare(log_fp, res["REINFORCE"][1], "REINFORCE+FP", "REINFORCE",
                     out / "fp_vs_reinforce_return.png", title="RPS: FP-averaged vs plain REINFORCE")
        print(summarize("REINFORCE+FP", log_fp))
        res["REINFORCE+FP"] = ((f1, f2), log_fp)

    # Nash for RPS is uniform (1/3, 1/3, 1/3); show how close each learned policy is.
    print("\n[RPS] final policies at start state (Rock, Paper, Scissors); Nash = (0.333, 0.333, 0.333)")
    for algo, (nets, _log) in res.items():
        for i, pi in enumerate(nets[:2], start=1):
            pr = policy_probs(pi)
            print(f"  {algo:<13} P{i}: ({pr[0]:.3f}, {pr[1]:.3f}, {pr[2]:.3f})   "
                  f"L1 from uniform = {abs(pr - 1/3).sum():.3f}")
    print(f"\nWrote outputs to {out.resolve()}")


if __name__ == "__main__":
    main()
