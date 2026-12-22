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
VIEW = {"pitch": (28, -60), "yaw": (28, -20)}
fig = plt.figure(figsize=(15, 12))
cache = {}
for k, (eye, comp) in enumerate([("left","pitch"),("left","yaw"),("right","pitch"),("right","yaw")], 1):
    if eye not in cache: cache[eye] = load(src, eye)
    d, X, Y, mask = cache[eye]
    Z = np.where(mask, d[f"{comp}_grid"], np.nan)
    lim = float(np.abs(d[f"sample_{comp}"]).max()); norm = colors.Normalize(-lim, lim)
    ax = fig.add_subplot(2, 2, k, projection="3d"); st = 3
    ax.plot_surface(X[::st,::st], Y[::st,::st], Z[::st,::st],
                    facecolors=cm.RdBu_r(norm(np.nan_to_num(Z[::st,::st]))),
                    rstride=1, cstride=1, linewidth=0.15, edgecolor=(0,0,0,0.12), shade=False)
    sx, sy, sz = d["sample_x"], d["sample_y"], d[f"sample_{comp}"]
    ax.scatter(sx[::3], sy[::3], sz[::3], s=1.0, c="k", alpha=0.25, depthshade=False)
    ax.set_xlabel("pupil_cx (px)", labelpad=8); ax.set_ylabel("pupil_cy (px)", labelpad=8)
    ax.set_zlabel(f"{comp} (deg)", labelpad=6); ax.set_zlim(-lim, lim)
    ax.set_title(f"{eye} {comp}", fontsize=13, pad=0)
    ax.invert_yaxis(); ax.view_init(*VIEW[comp]); ax.set_box_aspect((1.5, 1.0, 0.8))
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap="RdBu_r"), ax=ax, shrink=0.5, pad=0.12, label="deg")
fig.suptitle("Personalized GazeField surfaces (adaptive convolution + smoothing, raw eye coords)\n"
             "surface = field over supported region; black dots = acquisition samples at their label value", fontsize=12)
plt.tight_layout()
for ext in ("png", "pdf"): fig.savefig(f"{out}/gazefield_surface_3d.{ext}", dpi=220, bbox_inches="tight")
