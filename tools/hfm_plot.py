#用于对输出磁场进行可视化
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import splprep, splev



def smooth_closed_curve(points, num=400, s=0.0):
    """
    points: (N, 2), 未必首尾闭合
    num:    平滑后采样点数
    s:      样条平滑参数，0 表示严格过点；稍大一点会更平滑
    """
    pts = np.asarray(points, dtype=float)

    # 若首尾未闭合，手动闭合
    if not np.allclose(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[0]])

    x = pts[:, 0]
    y = pts[:, 1]

    # 周期样条
    tck, u = splprep([x, y], s=s, per=True)
    u_fine = np.linspace(0, 1, num)
    x_fine, y_fine = splev(u_fine, tck)

    return np.column_stack([x_fine, y_fine])


def plot_hfm_snapshot(obs, shot_id=None, step=None, time_ms=None,
                    contour_levels=36, lcfs_smooth_points=400, lcfs_s=1e-4):
    """
    obs: 环境返回的 observation
    contour_levels: 等高线条数
    lcfs_smooth_points: 红色边界平滑后的点数
    lcfs_s: 周期样条平滑参数
    """

    rx = np.asarray(obs["rx"]).reshape(-1)      # (66,)
    zx = np.asarray(obs["zx"]).reshape(-1)      # (65,)
    Fx = np.asarray(obs["Fx"]).reshape(-1)      # (4290,)
    lcfs = np.asarray(obs["lcfs_points"])       # (32, 2)

    # 关键：4290 = 66 * 65
    # 一般按 (len(zx), len(rx)) 重排；若画出来方向不对，可改成下面注释那种
    Fx2d = Fx.reshape(len(rx), len(zx)).T
    # 备选：
    # Fx2d = Fx.reshape(len(rx), len(zx)).T

    R, Z = np.meshgrid(rx, zx)

    # 平滑 LCFS
    lcfs_smooth = smooth_closed_curve(lcfs, num=lcfs_smooth_points, s=lcfs_s)

    fig, ax = plt.subplots(figsize=(6.2, 10))

    # 等高线：正负线型分开，更接近你发的图
    vmin, vmax = np.min(Fx2d), np.max(Fx2d)
    if vmin < 0 < vmax:
        neg_levels = np.linspace(vmin, 0, contour_levels // 2 + 1, endpoint=False)
        pos_levels = np.linspace(0, vmax, contour_levels // 2 + 1)[1:]

        if len(neg_levels) > 0:
            ax.contour(R, Z, Fx2d, levels=neg_levels, colors='k',
                    linewidths=1.1, linestyles='--')
        if len(pos_levels) > 0:
            ax.contour(R, Z, Fx2d, levels=pos_levels, colors='k',
                    linewidths=1.1, linestyles='-')
    else:
        ax.contour(R, Z, Fx2d, levels=contour_levels, colors='k', linewidths=1.1)

    # 红色 LCFS
    ax.plot(lcfs_smooth[:, 0], lcfs_smooth[:, 1], color='red', linewidth=3.2)

    ax.set_aspect('equal')
    ax.set_xlabel("R (m)", fontsize=13)
    ax.set_ylabel("Z (m)", fontsize=13)

    # 标题
    title_parts = []
    if shot_id is not None:
        title_parts.append(f"#{shot_id}")
    if time_ms is not None:
        title_parts.append(f"{time_ms}ms")
    elif step is not None:
        title_parts.append(f"Step {step}")
    if title_parts:
        ax.set_title("; ".join(title_parts), fontsize=18)

    plt.tight_layout()
    plt.show()
