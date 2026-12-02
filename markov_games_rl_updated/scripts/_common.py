"""Shared helpers for run_rps.py and run_car_bus.py (train, save, plot, summarize)."""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from mg.policy_grad import train_reinforce, train_a2c
from mg.utils import set_seed, save_json, save_state_dict_npz
from mg.viz import save_log_csv, plot_compare, plot_metric_compare


def save_net(net, out: Path, name: str):
    torch.save(net.state_dict(), out / f"{name}.pt")
    save_state_dict_npz(out / f"{name}.npz", net.state_dict())


def summarize(name: str, log: list[dict], last: int = 100) -> str:
    r = np.array([x["return_p1"] for x in log[-last:]], dtype=float)
    return f"  {name:<14} last-{len(r)} mean return (P1) = {r.mean():+.3f}   sd = {r.std(ddof=1):.3f}"


def run_reinforce_vs_a2c(env, cfg, out: Path, title_prefix: str, ma_window: int = 50):
    """Train REINFORCE and A2C on env, write weights/logs/plots into out.

    Returns dict of {algo: (nets, log)} so callers can add extra diagnostics.
    """
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "config.json", cfg.to_dict())
    results = {}

    print(f"[{title_prefix}] training REINFORCE for {cfg.episodes} episodes ...", flush=True)
    set_seed(cfg.seed)
    (pi1, pi2), log_r = train_reinforce(env, cfg, out, baseline="none")
    save_net(pi1, out, "reinforce_pi1"); save_net(pi2, out, "reinforce_pi2")
    save_log_csv(out / "reinforce_log.csv", log_r)
    results["REINFORCE"] = ((pi1, pi2), log_r)

    print(f"[{title_prefix}] training A2C for {cfg.episodes} episodes ...", flush=True)
    set_seed(cfg.seed)
    (a1, a2, V), log_a = train_a2c(env, cfg, out)
    save_net(a1, out, "a2c_pi1"); save_net(a2, out, "a2c_pi2"); save_net(V, out, "a2c_value")
    save_log_csv(out / "a2c_log.csv", log_a)
    results["A2C"] = ((a1, a2, V), log_a)

    plot_compare(log_a, log_r, "A2C", "REINFORCE", out / "a2c_vs_reinforce_return.png",
                 ma_window=ma_window, title=f"{title_prefix}: A2C vs REINFORCE (P1 return)")
    plot_metric_compare(log_a, log_r, "policy_loss_p1", "A2C", "REINFORCE",
                        out / "a2c_vs_reinforce_policy_loss.png", ma_window=ma_window,
                        title=f"{title_prefix}: Policy loss (P1)")
    plot_metric_compare(log_a, log_r, "value_loss", "A2C", "REINFORCE",
                        out / "a2c_vs_reinforce_value_loss.png", ma_window=ma_window,
                        title=f"{title_prefix}: Critic loss (A2C only)")

    print(f"\n[{title_prefix}] results")
    print(summarize("REINFORCE", log_r))
    print(summarize("A2C", log_a))
    return results


@torch.no_grad()
def policy_probs(pi, s: int = 0) -> np.ndarray:
    return torch.softmax(pi(torch.tensor([s], dtype=torch.long)), dim=-1).cpu().numpy()[0]
