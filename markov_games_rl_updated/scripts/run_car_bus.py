#!/usr/bin/env python3
"""Car-Bus 3x3 pursuit-evasion game: REINFORCE vs A2C (optionally Minimax-DQN).

  python scripts/run_car_bus.py --episodes 800
  python scripts/run_car_bus.py --episodes 800 --run_dqn
Outputs go to outputs/car_bus/ (see README for every file).
"""
from __future__ import annotations
import argparse
from pathlib import Path

from _common import ROOT, run_reinforce_vs_a2c, save_net, summarize
from mg.envs import CarBusGame
from mg.dqn import train_dqn_minimax
from mg.utils import RunConfig, set_seed
from mg.viz import save_log_csv, plot_metric_compare


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=800)
    p.add_argument("--crash_cost", type=float, default=10.0)
    p.add_argument("--run_dqn", action="store_true", help="also train Minimax-DQN (slow: one LP per sample)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--outdir", default=str(ROOT / "outputs" / "car_bus"))
    a = p.parse_args()

    env = CarBusGame(grid_size=3, crash_cost=a.crash_cost, max_steps=25)
    cfg = RunConfig(seed=a.seed, episodes=a.episodes, max_steps_per_episode=25, gamma=0.95,
                    lr=1e-3, batch_size=128, replay_size=50_000, target_update=500,
                    epsilon_decay_steps=25_000, device="cpu")
    out = Path(a.outdir)
    res = run_reinforce_vs_a2c(env, cfg, out, f"Car-Bus (crash cost {a.crash_cost:g})")

    if a.run_dqn:
        print(f"[Car-Bus] training Minimax-DQN for {cfg.episodes} episodes ...", flush=True)
        set_seed(cfg.seed)
        q, log_dqn = train_dqn_minimax(env, cfg, out)
        save_net(q, out, "dqn_qnet")
        save_log_csv(out / "dqn_log.csv", log_dqn)
        plot_metric_compare(log_dqn, [], "td_loss", "Minimax-DQN", "", out / "dqn_td_loss.png",
                            title="Car-Bus: Minimax-DQN TD loss")
        plot_metric_compare(log_dqn, res["A2C"][1], "return_p1", "Minimax-DQN", "A2C",
                            out / "dqn_vs_a2c_return.png", title="Car-Bus: Minimax-DQN vs A2C (P1 return)")
        print(summarize("Minimax-DQN", log_dqn))

    print(f"\nWrote outputs to {out.resolve()}")


if __name__ == "__main__":
    main()
