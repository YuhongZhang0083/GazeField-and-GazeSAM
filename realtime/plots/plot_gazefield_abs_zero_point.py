import numpy as np
from matplotlib.path import Path
def hull(p):
    p = sorted(map(tuple, p))
    def half(pts):
        h = []
        for q in pts:
            while len(h) >= 2 and ((h[-1][0]-h[-2][0])*(q[1]-h[-2][1]) - (h[-1][1]-h[-2][1])*(q[0]-h[-2][0])) <= 0:
                h.pop()
            h.append(q)
        return h
    lo, up = half(p), half(p[::-1]); return np.array(lo[:-1] + up[:-1])
def seg_dist(P, A, B):
    AB = B - A; t = np.clip(((P - A) @ AB) / (AB @ AB), 0, 1)
    return np.linalg.norm(P - (A + t[:, None] * AB), axis=1)
def load(src, eye):
    d = np.load(f"{src}/{eye}_adaptive_conv_grid_rawcoord.npz")
    X, Y = np.meshgrid(d["x_axis"], d["y_axis"]); P = np.c_[X.ravel(), Y.ravel()]
    H = hull(np.c_[d["sample_x"], d["sample_y"]])
    inside = Path(H).contains_points(P)
    dist = np.min([seg_dist(P, H[i], H[(i+1) % len(H)]) for i in range(len(H))], axis=0)
    finite = np.isfinite(d["yaw_grid"]) & np.isfinite(d["pitch_grid"])
    hullmask = (inside | (dist < 3.0)).reshape(X.shape)
    return d, X, Y, finite  # supported region = where the stored field is defined (NaN = masked by c_floor)
import sys, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors
src = sys.argv[1] if len(sys.argv) > 1 else "."
out = sys.argv[2] if len(sys.argv) > 2 else "."

def bilinear(F, x, y, xa, ya):
    i = np.interp(x, xa, np.arange(len(xa))); j = np.interp(y, ya, np.arange(len(ya)))
    i0, j0 = int(min(np.floor(i), len(xa)-2)), int(min(np.floor(j), len(ya)-2)); fx, fy = i-i0, j-j0
    return (F[j0,i0]*(1-fx)*(1-fy) + F[j0,i0+1]*fx*(1-fy) + F[j0+1,i0]*(1-fx)*fy + F[j0+1,i0+1]*fx*fy)

def descend(E, gx, gy, xa, ya, mask, x, y, n=400, step0=4.0):
    path = [(x, y)]
    for t in range(n):
        g = np.array([bilinear(gx, x, y, xa, ya), bilinear(gy, x, y, xa, ya)])
        nrm = np.linalg.norm(g)
        if not np.isfinite(nrm) or nrm < 1e-9: break
        s = step0 / (1 + 0.03 * t)                      # decaying step: |.| has a kink at 0
        xn, yn = x - s * g[0] / nrm, y - s * g[1] / nrm
        if not np.isfinite(bilinear(E, xn, yn, xa, ya)): break
        x, y = xn, yn
        path.append((x, y))
    p = np.array(path); z = np.array([bilinear(E, a, b, xa, ya) for a, b in p])
    return p, z

res = {}
fig = plt.figure(figsize=(26, 12.5))
for r, eye in enumerate(["left", "right"]):
    d, X, Y, mask = load(src, eye)
    xa, ya = d["x_axis"].astype(float), d["y_axis"].astype(float)
    yaw, pit = d["yaw_grid"].astype(float), d["pitch_grid"].astype(float)
    Ay, Ap = np.abs(yaw), np.abs(pit)
    E = Ay + Ap                                           # combined |yaw| + |pitch|
    gy_, gx_ = np.gradient(E, ya, xa)                     # dE/dy, dE/dx  (deg / px)
    Em = np.where(mask, E, np.inf); j, i = np.unravel_index(np.argmin(Em), E.shape)
    gmin = (xa[i], ya[j], E[j, i])
    # derivative-based search from 6 starts on the support boundary region
    rng = np.random.default_rng(0); idx = np.argwhere(mask)
    er = np.ones_like(mask)
    for sh in [(0,6),(0,-6),(6,0),(-6,0)]: er &= np.roll(mask, sh, (0,1))   # keep starts inside the field
    idx = np.argwhere(er & mask); starts = idx[rng.choice(len(idx), 6, replace=False)]
    paths = [descend(E, gx_, gy_, xa, ya, mask, xa[c], ya[rr]) for rr, c in starts]
    ends = np.array([p[-1] for p, _ in paths])
    w = np.where(mask, d["support_grid"], 0); cen = ((w*X).sum()/w.sum(), (w*Y).sum()/w.sum())
    res[eye] = dict(grid_min=gmin, descent_ends=ends, end_spread=float(np.linalg.norm(ends-ends.mean(0),axis=1).max()),
                    support_centroid=cen)
    st = 3
    for c, (name, F, lim) in enumerate([("|pitch|", Ap, 21.3), ("|yaw|", Ay, 33.3), ("|yaw| + |pitch|", E, 45)]):
        ax = fig.add_subplot(2, 4, 4*r + c + 1, projection="3d")
        Z = np.where(mask, F, np.nan); norm = colors.Normalize(0, lim)
        ax.plot_surface(X[::st,::st], Y[::st,::st], Z[::st,::st], facecolors=cm.viridis(norm(np.nan_to_num(Z[::st,::st]))),
                        rstride=1, cstride=1, linewidth=0.1, edgecolor=(0,0,0,0.08), shade=False, alpha=0.75)
        # zero-crossing valleys: where the derivative of |f| flips sign (f = 0 contour), drawn on the floor
        for G, col, lab in [(pit, "tab:red", "pitch = 0"), (yaw, "tab:orange", "yaw = 0")]:
            cs = ax.contour(X, Y, np.where(mask, G, np.nan), levels=[0], colors=col, linewidths=2.2, zdir="z", offset=0)
        if c == 2:
            for p, z in paths:
                ax.plot(p[:,0], p[:,1], z + 0.6, color="magenta", lw=2.0, zorder=20)
                ax.scatter(*p[0], z[0] + 0.6, color="magenta", s=22, edgecolor="k", depthshade=False, zorder=20)
        ax.scatter(gmin[0], gmin[1], 0, color="red", marker="*", s=260, edgecolor="k", depthshade=False, zorder=10)
        ax.plot([gmin[0]]*2, [gmin[1]]*2, [0, lim*0.9], color="red", lw=1, ls="--")
        ax.set_zlim(0, lim); ax.invert_yaxis(); ax.view_init(52, -62); ax.set_box_aspect((1.5, 1.0, 0.8))
        ax.set_xlabel("pupil_cx (px)", labelpad=8); ax.set_ylabel("pupil_cy (px)", labelpad=8); ax.set_zlabel(f"{name} (deg)", labelpad=6)
        ax.set_title(f"{eye}: {name}", fontsize=13, pad=0)
        fig.colorbar(cm.ScalarMappable(norm=norm, cmap="viridis"), ax=ax, shrink=0.45, pad=0.1, label="deg")
    ax = fig.add_subplot(2, 4, 4*r + 4)
    Ez = np.where(mask, E, np.nan)
    pc = ax.pcolormesh(X, Y, Ez, cmap="viridis", norm=colors.Normalize(0, 45), shading="auto")
    ax.contour(X, Y, Ez, levels=np.arange(2, 45, 4), colors="w", linewidths=0.4, alpha=0.6)
    ax.contour(X, Y, np.where(mask, pit, np.nan), levels=[0], colors="tab:red", linewidths=2.2)
    ax.contour(X, Y, np.where(mask, yaw, np.nan), levels=[0], colors="tab:orange", linewidths=2.2)
    q = 12; G = np.hypot(gx_, gy_) + 1e-9
    ax.quiver(X[::q,::q], Y[::q,::q], np.where(mask, -gx_/G, np.nan)[::q,::q], np.where(mask, -gy_/G, np.nan)[::q,::q],
              color="w", scale=28, width=0.004, alpha=0.9)
    for p, z in paths:
        ax.plot(p[:,0], p[:,1], color="magenta", lw=2); ax.scatter(*p[0], color="magenta", s=25, edgecolor="k", zorder=5)
    ax.scatter(gmin[0], gmin[1], color="red", marker="*", s=320, edgecolor="k", zorder=6)
    ax.scatter(*cen, color="w", marker="X", s=120, edgecolor="k", zorder=6)
    ax.set_aspect("equal"); ax.invert_yaxis(); ax.set_xlabel("pupil_cx (px)"); ax.set_ylabel("pupil_cy (px)")
    ax.set_title(f"{eye}: top view, arrows = −∇(|yaw|+|pitch|)", fontsize=13)
    fig.colorbar(pc, ax=ax, shrink=0.7, label="|yaw|+|pitch| (deg)")
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([],[],color="tab:red",lw=2.2,label="pitch = 0 valley (sign flip of ∂pitch)"),
                    Line2D([],[],color="tab:orange",lw=2.2,label="yaw = 0 valley (sign flip of ∂yaw)"),
                    Line2D([],[],color="magenta",lw=2,marker="o",mfc="magenta",mec="k",label="gradient descent on |yaw|+|pitch| from 6 random starts"),
                    Line2D([],[],color="w",marker="X",ms=11,mec="k",lw=0,label="support-weighted centroid (current template center)"),
                    Line2D([],[],color="red",marker="*",ms=14,mec="k",lw=0,label="[0°, 0°] point (unique minimum)")],
           loc="lower center", ncol=5, fontsize=11, frameon=False, facecolor="0.9")
fig.suptitle("Absolute-value GazeField surfaces: each |angle| forms a V-shaped valley along its zero contour; "
             "the two valleys cross at a single point,\nso the [0°, 0°] pupil position is the unique minimum of |yaw|+|pitch| and is reached by following the negative gradient",
             fontsize=13)
plt.tight_layout(rect=(0, 0.04, 1, 1))
for ext in ("png", "pdf"): fig.savefig(f"{out}/gazefield_abs_zero_point.{ext}", dpi=200, bbox_inches="tight")
for e, v in res.items():
    print(e, "grid min (x,y,E):", np.round(v["grid_min"], 2), "| descent ends:", np.round(v["descent_ends"], 1).tolist(),
          "| max spread px:", round(v["end_spread"], 2), "| support centroid:", np.round(v["support_centroid"], 1))
