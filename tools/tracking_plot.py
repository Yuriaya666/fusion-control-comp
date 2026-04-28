from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation, PillowWriter
from tools.hfm_plot import smooth_closed_curve

def _get_actual_series(info_history, key):
    return np.asarray([
        info["raw_observation"][key]
        for info in info_history
    ])


def _get_ref_series(info_history, key):
    return np.asarray([
        info["reference"][key][info["reference_index"]]
        for info in info_history
    ])


def plot_ip_r_z_tracking(info_history, save_dir=None, show=True):
    """
    Plot Ip/R/Z tracking curves with reference and RMSE.

    Required info structure:
        info["raw_observation"]["Ip" / "R" / "Z"]
        info["reference"]["Ip" / "R" / "Z"]
        info["reference_index"]
    """

    save_dir = Path(save_dir) if save_dir is not None else None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    plot_items = [
        {"name": "Ip", "key": "Ip", "ylabel": "Ip / A"},
        {"name": "R",  "key": "R",  "ylabel": "R / m"},
        {"name": "Z",  "key": "Z",  "ylabel": "Z / m"},
    ]

    rmse_results = {}

    for item in plot_items:
        key = item["key"]

        y = _get_actual_series(info_history, key)
        y_ref = _get_ref_series(info_history, key)

        rmse = np.sqrt(np.mean((y - y_ref) ** 2))
        rmse_results[key] = rmse

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.plot(y, label=key)
        ax.plot(y_ref, "--", label=f"{key}_ref")

        ax.set_xlabel("Step")
        ax.set_ylabel(item["ylabel"])
        ax.set_title(f"{key} Tracking")
        ax.legend()
        ax.grid(True, alpha=0.3)

        fig.text(
            0.5,
            0.01,
            f"RMSE = {rmse:.6g}",
            ha="center",
            fontsize=10,
        )

        fig.tight_layout(rect=[0, 0.04, 1, 1])

        if save_dir is not None:
            fig.savefig(save_dir / f"{key}_tracking.png", dpi=300, bbox_inches="tight")

        if show:
            plt.show()
        else:
            plt.close(fig)

    return rmse_results

def make_hfm_gif(info_history, save_path, interval=200):
    """
    基于 plot_hfm_snapshot 生成 GIF（包含磁通 + LCFS）

    info_history: 每一步的 info
    save_path: 输出 gif 路径
    """

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.2, 10))

    def build_obs(raw, rf):
        """把 raw_observation 转成 plot_hfm_snapshot 所需格式"""
        return {
            "rx": raw["rx"],
            "zx": raw["zx"],
            "Fx": raw["Fx"],
            "lcfs_points": np.stack([raw["rB"], raw["zB"]], axis=1),
            "lcfs_points_rf": rf["lcfs_points"][0], 
        }

    def update(frame):
        ax.clear()

        info = info_history[frame]
        raw = info["raw_observation"]
        rf = info["reference"]


        obs = build_obs(raw, rf)

        # ===== 下面基本复用你原函数逻辑 =====

        rx = np.asarray(obs["rx"]).reshape(-1)
        zx = np.asarray(obs["zx"]).reshape(-1)
        Fx = np.asarray(obs["Fx"]).reshape(-1)
        lcfs = np.asarray(obs["lcfs_points"])
        lcfs_rf = np.asarray(obs["lcfs_points_rf"])

        Fx2d = Fx.reshape(len(rx), len(zx)).T
        R, Z = np.meshgrid(rx, zx)

        lcfs_smooth = smooth_closed_curve(lcfs, num=400, s=1e-4)
        lcfs_smooth_rf = smooth_closed_curve(lcfs_rf, num=400, s=1e-4)

        vmin, vmax = np.min(Fx2d), np.max(Fx2d)

        if vmin < 0 < vmax:
            neg_levels = np.linspace(vmin, 0, 18, endpoint=False)
            pos_levels = np.linspace(0, vmax, 18)[1:]

            if len(neg_levels) > 0:
                ax.contour(R, Z, Fx2d, levels=neg_levels,
                           colors='k', linewidths=1.0, linestyles='--')
            if len(pos_levels) > 0:
                ax.contour(R, Z, Fx2d, levels=pos_levels,
                           colors='k', linewidths=1.0, linestyles='-')
        else:
            ax.contour(R, Z, Fx2d, levels=36, colors='k', linewidths=1.0)

        ax.plot(lcfs_smooth[:, 0], lcfs_smooth[:, 1],
                color='red', linewidth=2.5)
        
        ax.plot(lcfs_smooth_rf[:, 0], lcfs_smooth_rf[:, 1],
                color='blue', linewidth=2.5)

        ax.set_aspect('equal')
        ax.set_xlabel("R (m)")
        ax.set_ylabel("Z (m)")
        ax.set_title(f"Step {info['step']}")

        return []

    ani = FuncAnimation(
        fig,
        update,
        frames=len(info_history),
        interval=interval,
        blit=False,
    )

    fps = max(1, int(1000 / interval))
    ani.save(save_path, writer=PillowWriter(fps=fps))

    plt.close(fig)

    print(f"Saved HFM GIF to {save_path}")