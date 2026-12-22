"""Make the result figures and the summary table from the training logs.

Reads   runs/residual_{ppo,sac,sac_nodemo}/seed*/eval.csv   (no header; columns: env_step, success_rate)
        runs/bc/bc_25.pt                         (BC baseline, evaluated here on the same 50 episodes)
        runs/residual_ppo_chunk8, runs/bc/bc_25_chunk8.pt, results/bc_chunking.csv   (action-chunking experiment)
        results/timing.csv                       (optional: fair wall-clock runs, see README)
Writes  results/success_curves.{pdf,png}   mean +- std over seeds
        results/per_seed.{pdf,png}         every seed on its own (stability)
        results/chunking.{pdf,png}         action-chunking experiment
        results/summary.md, results/summary.csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from residual_rl.bc import ChunkedBase, load_bc
from residual_rl.evaluate import success_rate

OUT = Path("results")
METHODS = {  # name -> (run folder, colour)
    "Residual PPO (on-policy)": ("runs/residual_ppo", "#2a78d6"),
    "Residual SAC (off-policy)": ("runs/residual_sac", "#eb6834"),
    "Residual SAC, no demos": ("runs/residual_sac_nodemo", "#1b8a5a"),  # ablation: empty replay buffer at start
}
CHUNK_METHOD, CHUNK_RUNS, CHUNK_COLOUR = "Residual PPO, base with 8-step chunks", "runs/residual_ppo_chunk8", "#8a4fbf"
SEEDS = [0, 1, 2, 3, 4]
TARGET = 0.80          # success level for "steps to reach"
SMOOTH = 3             # moving average over this many evals before checking TARGET
CHECK_STEPS = [100_000, 300_000, 1_000_000]


def load(run_dir):
    """Return one (steps, success) pair of arrays per seed."""
    curves = []
    for s in SEEDS:
        d = np.loadtxt(Path(run_dir) / f"seed{s}" / "eval.csv", delimiter=",", ndmin=2)
        curves.append((d[:, 0], d[:, 1]))
    return curves


def bc_success(path="runs/bc/bc_25.pt"):
    bc, K = load_bc(path)
    base = ChunkedBase(bc, K, 1)

    def act(o):
        a = base.peek(torch.tensor(o).unsqueeze(0)).squeeze(0).numpy()
        base.advance()
        return a

    act.reset = base.reset
    return success_rate(act, episodes=50, threshold=0.05)


def at_step(steps, sr, x):
    """Success at env step x (linear interpolation between evals); NaN if the run is shorter."""
    return float(np.interp(x, steps, sr)) if x <= steps[-1] else np.nan


def steps_to_target(steps, sr):
    sm = np.convolve(sr, np.ones(SMOOTH) / SMOOTH, mode="valid")  # sm[i] = mean of evals i .. i+SMOOTH-1
    hit = np.nonzero(sm >= TARGET)[0]
    return steps[hit[0] + SMOOTH - 1] if len(hit) else np.nan  # step at which the window is complete


def wall_clock(method):
    """Wall-clock seconds of the fair timing run (see README), or NaN."""
    p = OUT / "timing.csv"
    rows = dict(line.split(",") for line in p.read_text().split()[1:]) if p.exists() else {}
    return float(rows.get(method, np.nan))


def mean_std(xs, fmt="{:.0%}"):
    xs = np.array(xs, dtype=float)
    ok = xs[~np.isnan(xs)]
    if len(ok) == 0:
        return "-"
    s = fmt.format(ok.mean()) + " ± " + fmt.format(ok.std())
    return s + (f" ({len(ok)}/{len(xs)} seeds)" if len(ok) < len(xs) else "")


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e5e4e0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b"})
    data = {m: load(d) for m, (d, _) in METHODS.items()}
    bc = bc_success()
    print(f"BC success (50 eval episodes, 5 cm): {bc:.0%}")

    # ---------- figure 1: mean +- std, full range and first 300k steps ----------
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1.4, 1]})
    for ax, xmax in zip(axes, [1_000_000, 300_000]):
        for m, (_, col) in METHODS.items():
            curves = data[m]
            grid = curves[0][0]  # all seeds of one method share the same eval steps
            Y = np.stack([sr for _, sr in curves])
            mu, sd = Y.mean(0), Y.std(0)
            ax.fill_between(grid, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=col, alpha=0.18, linewidth=0)
            ax.plot(grid, mu, color=col, linewidth=1.6, label=m)
        ax.axhline(bc, color="#52514e", linestyle="--", linewidth=1.0, label="BC only (frozen base policy)")
        ax.set_xlim(0, xmax)
        ax.set_xlabel("environment steps")
        style(ax)
    axes[0].set_ylabel("success rate (5 cm)")
    axes[0].set_title("(a) whole run", loc="left", fontsize=8)
    axes[1].set_title("(b) first 300k steps", loc="left", fontsize=8)
    axes[0].legend(loc="lower right", frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"success_curves.{ext}", dpi=200)
    plt.close(fig)

    # ---------- figure 2: one panel per method, every seed as its own line ----------
    fig, axes = plt.subplots(1, len(METHODS), figsize=(3.2 * len(METHODS), 2.4), sharey=True)
    for ax, (m, (_, col)) in zip(axes, METHODS.items()):
        worst = int(np.argmin([sr[-1] for _, sr in data[m]]))  # label only the seed that ends lowest
        for s, (steps, sr) in zip(SEEDS, data[m]):
            ax.plot(steps, sr, color=col, linewidth=1.4 if s == SEEDS[worst] else 0.9,
                    alpha=1.0 if s == SEEDS[worst] else 0.4)
        steps, sr = data[m][worst]
        ax.annotate(f"seed {SEEDS[worst]}", (steps[-1], sr[-1]), xytext=(3, 0), textcoords="offset points",
                    fontsize=7, color="#52514e", va="center")
        ax.axhline(bc, color="#52514e", linestyle="--", linewidth=1.0)
        ax.set_title(f"{m}, {len(SEEDS)} seeds", loc="left", fontsize=8)
        ax.set_xlabel("environment steps")
        style(ax)
    axes[0].set_ylabel("success rate (5 cm)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"per_seed.{ext}", dpi=200)
    plt.close(fig)

    # ---------- figure 3: action chunking ----------
    data[CHUNK_METHOD] = load(CHUNK_RUNS)
    bc8 = bc_success("runs/bc/bc_25_chunk8.pt")
    print(f"BC with 8-step chunks: {bc8:.0%}")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1, 1.4]}, sharey=True)
    d = np.loadtxt(OUT / "bc_chunking.csv", delimiter=",", skiprows=1)
    Ks = np.unique(d[:, 0])
    for col, lab, c, mk in [(2, "executes whole chunk", "#0b0b0b", "o"), (3, "replans every step", "#9a988f", "s")]:
        Y = [d[d[:, 0] == k, col] for k in Ks]
        axes[0].errorbar(range(len(Ks)), [y.mean() for y in Y], [y.std() for y in Y], color=c, marker=mk,
                         markersize=4, linewidth=1.2, capsize=2, label=lab)
    axes[0].set_title("(a) BC only, 5 BC training seeds", loc="left", fontsize=8)
    axes[0].set_xlabel("chunk length (actions per plan)")
    axes[0].set_ylabel("success rate (5 cm)")
    style(axes[0])
    axes[0].set_xticks(range(len(Ks)), [f"{k:.0f}" for k in Ks])
    axes[0].legend(loc="upper right", frameon=False)
    ppo = "Residual PPO (on-policy)"
    for m, c, lab, b in [(ppo, METHODS[ppo][1], "single-step", bc), (CHUNK_METHOD, CHUNK_COLOUR, "8-step chunks", bc8)]:
        grid, Y = data[m][0][0], np.stack([sr for _, sr in data[m]])
        mu, sd = Y.mean(0), Y.std(0)
        axes[1].fill_between(grid, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=c, alpha=0.18, linewidth=0)
        axes[1].plot(grid, mu, color=c, linewidth=1.6, label=f"{lab}, BC + PPO")
        axes[1].axhline(b, color=c, linestyle="--", linewidth=1.0, label=f"{lab}, BC only")
    axes[1].set_xlim(0, 1_000_000)
    axes[1].set_title("(b) per-step residual on top, 5 RL seeds", loc="left", fontsize=8)
    axes[1].set_xlabel("environment steps")
    style(axes[1])
    axes[1].legend(loc="lower center", frameon=False, fontsize=6.5, ncol=2)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"chunking.{ext}", dpi=200)
    plt.close(fig)

    # ---------- summary table ----------
    timing = {"Residual PPO (on-policy)": wall_clock("ppo"),
              "Residual SAC (off-policy)": wall_clock("sac")}
    head = ["method"] + [f"success @ {x // 1000}k" for x in CHECK_STEPS] + \
           ["final (last 3 evals)", f"steps to {TARGET:.0%}", "total steps", "wall-clock (1 seed, 4 threads)"]
    rows = [["BC only", *[f"{bc:.0%}"] * len(CHECK_STEPS), f"{bc:.0%}", "-", "0", "-"],
            ["BC only, 8-step chunks", *[f"{bc8:.0%}"] * len(CHECK_STEPS), f"{bc8:.0%}", "-", "0", "-"]]
    for m in data:
        c = data[m]
        t = timing.get(m, np.nan)
        rows.append([m]
                    + [mean_std([at_step(st, sr, x) for st, sr in c]) for x in CHECK_STEPS]
                    + [mean_std([sr[-3:].mean() for _, sr in c]),
                       mean_std([steps_to_target(st, sr) for st, sr in c], "{:,.0f}"),
                       f"{int(c[0][0][-1]):,}",
                       "-" if np.isnan(t) else f"{t / 60:.0f} min"])
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]
    note = (f"\nMean ± std over seeds {SEEDS}. Success is measured on the same 50 fixed start states "
            f"(threshold 5 cm), so one episode = 2 percentage points. 'steps to {TARGET:.0%}': first eval where the "
            f"moving average of {SMOOTH} evals reaches {TARGET:.0%}. Values between evals are linearly interpolated.\n")
    (OUT / "summary.md").write_text("\n".join(md) + "\n" + note)
    (OUT / "summary.csv").write_text("\n".join(",".join(f'"{x}"' for x in r) for r in [head] + rows) + "\n")
    print("\n".join(md))
    print(f"wrote figures and tables to {OUT}/")


if __name__ == "__main__":
    main()
