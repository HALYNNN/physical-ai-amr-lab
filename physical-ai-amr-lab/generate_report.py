import csv
from pathlib import Path
import matplotlib.pyplot as plt
from amr_model import run_drive

OUT = Path("results")
OUT.mkdir(exist_ok=True)

rows = []
for f in [1.0, 0.5, 0.2, 0.1, 0.05]:
    x, z = run_drive(friction=f)
    rows.append(("friction", f, x, z))
for p in [5.0, 10.0, 15.0, 20.0, 30.0]:
    x, z = run_drive(payload_kg=p)
    rows.append(("payload_kg", p, x, z))
for s in [0.0, 3.0, 5.0, 8.0, 10.0, 15.0]:
    x, z = run_drive(slope_deg=s)
    rows.append(("slope_deg", s, x, z))

# 1) CSV 저장
csv_path = OUT / "amr_benchmark.csv"
with csv_path.open("w", newline="", encoding="utf-8") as fp:
    writer = csv.writer(fp)
    writer.writerow(["param", "value", "distance_m", "final_z_m"])
    writer.writerows(rows)

# 2) 3단 그래프 저장
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
meta = [
    ("friction", "Friction", "Distance vs Friction"),
    ("payload_kg", "Payload (kg)", "Distance vs Payload"),
    ("slope_deg", "Slope (deg)", "Distance vs Slope"),
]
for ax, (key, xlabel, title) in zip(axes, meta):
    xs = [r[1] for r in rows if r[0] == key]
    ys = [r[2] for r in rows if r[0] == key]
    ax.plot(xs, ys, marker="o", linewidth=2, color="#2563eb")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Distance (m)")
    ax.grid(True, alpha=0.3)

fig.suptitle("MuJoCo AMR 2s Drive Benchmark (16 Conditions)", fontsize=13, fontweight="bold")
plt.tight_layout()
png_path = OUT / "amr_benchmark.png"
plt.savefig(png_path, dpi=150)
print(f"저장 완료: {csv_path}, {png_path}")