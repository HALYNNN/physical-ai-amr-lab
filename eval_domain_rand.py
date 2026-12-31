"""Evaluate trained PPO AMR across 100 randomized conditions and plot failure heatmap.

Outputs:
  results/rl_domain_rand_100.csv
  results/rl_domain_rand_heatmap.png
"""
import csv
import io
import os
import zipfile
import numpy as np
import matplotlib.pyplot as plt
import torch as th
from stable_baselines3 import PPO

from amr_rl_env import AmrCargoEnv


def load_policy_only(zip_path: str, env):
    model = PPO("MlpPolicy", env)
    with zipfile.ZipFile(zip_path) as z:
        state = th.load(io.BytesIO(z.read("policy.pth")), map_location="cpu", weights_only=True)
        model.policy.load_state_dict(state)
    return model


def main():
    os.makedirs("results", exist_ok=True)
    # Wider range than training (stress test up to 15 deg & low cargo friction)
    rng = np.random.default_rng(42)
    env = AmrCargoEnv(goal_x=1.5, randomize=False, max_steps=250)
    model = load_policy_only("rl/ppo_amr.zip", env)

    rows = []
    counts = {"reached": 0, "cargo_dropped": 0, "timeout": 0}

    for ep in range(1, 101):
        friction = float(rng.uniform(0.2, 1.0))
        slope_deg = float(rng.uniform(0.0, 15.0))
        payload_kg = float(rng.uniform(5.0, 30.0))
        cargo_friction = float(rng.uniform(0.1, 0.8))

        env.base_params = dict(
            friction=friction,
            slope_deg=slope_deg,
            payload_kg=payload_kg,
            cargo_friction=cargo_friction,
        )
        obs, _ = env.reset(seed=ep)
        total_reward = 0.0
        steps = 0

        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            if terminated or truncated:
                reason = info["reason"]
                counts[reason] = counts.get(reason, 0) + 1
                rows.append(
                    dict(
                        episode=ep,
                        friction=round(friction, 3),
                        slope_deg=round(slope_deg, 2),
                        payload_kg=round(payload_kg, 2),
                        cargo_friction=round(cargo_friction, 3),
                        steps=steps,
                        dist_m=round(info["dist"], 3),
                        reward=round(total_reward, 2),
                        reason=reason,
                        success=1 if reason == "reached" else 0,
                    )
                )
                break

    csv_path = "results/rl_domain_rand_100.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("=== 100-Episode Domain Randomization Summary ===")
    print(f"Reached       : {counts['reached']}/100 ({counts['reached']}%)")
    print(f"Cargo Dropped : {counts['cargo_dropped']}/100")
    print(f"Timeout       : {counts['timeout']}/100")
    print(f"Saved CSV -> {csv_path}")

    # Plot scatter + binned success rate heatmap (slope vs cargo_friction)
    slopes = np.array([r["slope_deg"] for r in rows])
    cf = np.array([r["cargo_friction"] for r in rows])
    ok = np.array([r["success"] for r in rows])
    reasons = [r["reason"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    # Left: scatter of all 100 episodes
    color_map = {"reached": "#059669", "cargo_dropped": "#dc2626", "timeout": "#d97706"}
    for reason, col in color_map.items():
        mask = np.array([r == reason for r in reasons])
        if mask.any():
            axes[0].scatter(slopes[mask], cf[mask], c=col, label=f"{reason} ({mask.sum()})", alpha=0.85, s=42)
    axes[0].set_title("100 Episodes: Slope vs Cargo Friction")
    axes[0].set_xlabel("Slope (deg)")
    axes[0].set_ylabel("Cargo Friction")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    # Right: binned success-rate heatmap (5x5 grid)
    s_bins = np.linspace(0, 15, 6)
    c_bins = np.linspace(0.1, 0.8, 6)
    grid = np.full((5, 5), np.nan)
    for i in range(5):
        for j in range(5):
            m = (slopes >= s_bins[i]) & (slopes < s_bins[i + 1] + (1e-6 if i == 4 else 0)) & \
                (cf >= c_bins[j]) & (cf < c_bins[j + 1] + (1e-6 if j == 4 else 0))
            if m.any():
                grid[j, i] = ok[m].mean() * 100.0

    im = axes[1].imshow(grid, origin="lower", vmin=0, vmax=100, cmap="RdYlGn", aspect="auto",
                        extent=[0, 15, 0.1, 0.8])
    axes[1].set_title("Success Rate (%) by Slope & Cargo Friction")
    axes[1].set_xlabel("Slope (deg)")
    axes[1].set_ylabel("Cargo Friction")
    plt.colorbar(im, ax=axes[1], label="Success Rate (%)")

    for i in range(5):
        for j in range(5):
            if not np.isnan(grid[j, i]):
                cx = (s_bins[i] + s_bins[i + 1]) / 2
                cy = (c_bins[j] + c_bins[j + 1]) / 2
                axes[1].text(cx, cy, f"{grid[j, i]:.0f}%", ha="center", va="center", fontsize=8, fontweight="bold")

    fig.tight_layout()
    png_path = "results/rl_domain_rand_heatmap.png"
    fig.savefig(png_path, dpi=150)
    print(f"Saved Heatmap -> {png_path}")


if __name__ == "__main__":
    main()
