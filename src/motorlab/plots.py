"""Optional plotting helpers (need matplotlib)."""
from __future__ import annotations

import numpy as np


def plot_efficiency_map(m: dict, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    eff = np.array([[np.nan if x is None else x for x in row] for row in m["efficiency"]]) * 100
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=130)
    lv = [50, 60, 70, 75, 80, 85, 88, 90, 92, 94, 96, 98]
    cs = ax.contourf(m["speed_rpm"], m["torque_Nm"], eff, levels=np.linspace(40, 100, 25), cmap="viridis", extend="min")
    cl = ax.contour(m["speed_rpm"], m["torque_Nm"], eff, levels=lv, colors="k", linewidths=0.5)
    ax.clabel(cl, fmt="%g", fontsize=7)
    ax.plot(m["speed_rpm"], m["envelope_torque_Nm"], "r-", lw=1.5, label="torque limit")
    ax.set_xlabel("speed [rpm]")
    ax.set_ylabel("shaft torque [N m]")
    ax.set_title("Efficiency [%]")
    ax.legend(loc="upper right")
    fig.colorbar(cs, ax=ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
