import os
import json
import numpy as np
import matplotlib.pyplot as plt
import hmqtf_product
import hmqtf_test
import hmqtf_benchmark

os.makedirs("results", exist_ok=True)

# 1. บันทึกผล Verification และ Benchmark
test_res = hmqtf_test.run_all()
bench_res = hmqtf_benchmark.run(d_list=(8, 16, 32))

summary = {
    "verification": {
        "passed": int(sum(test_res)),
        "total": len(test_res),
        "all_pass": bool(all(test_res)),
    },
    "benchmark": bench_res,
}

with open("results/hmqtf_report.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, default=str)

# 2. จำลองวิวัฒนาการควอนตัมเทียบหลายค่า gamma (Multi-Gamma Dynamics)
gammas = (0.01, 0.05, 0.15)
n_steps = 400
dt = 0.002
times = np.arange(1, n_steps + 1) * dt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

for g in gammas:
    model = hmqtf_product.HMQTF(d=8, gamma=g)
    state = model.fermison(0)
    res = model.run(state, n_steps=n_steps, dt=dt)

    # ดึงประวัติค่า purity และ entropy (รองรับทั้งแบบ array และค่าสุดท้าย)
    purity_hist = res.get("purity_history", res.get("purity"))
    entropy_hist = res.get("entropy_history", res.get("entropy"))

    if np.ndim(purity_hist) > 0:
        ax1.plot(times[: len(purity_hist)], purity_hist, label=f"gamma = {g}")
    else:
        ax1.axhline(purity_hist, linestyle="--", label=f"gamma = {g} (final)")

    if np.ndim(entropy_hist) > 0:
        ax2.plot(times[: len(entropy_hist)], entropy_hist, label=f"gamma = {g}")
    else:
        ax2.axhline(entropy_hist, linestyle="--", label=f"gamma = {g} (final)")

ax1.set_title("Quantum State Purity Evolution (d=8)")
ax1.set_xlabel("Time (t)")
ax1.set_ylabel("Purity Tr(rho^2)")
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.set_title("Von Neumann Entropy Evolution (d=8)")
ax2.set_xlabel("Time (t)")
ax2.set_ylabel("Entropy S(rho)")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("results/physics_plots.png", dpi=150)
print("Generated results/hmqtf_report.json and results/physics_plots.png")
