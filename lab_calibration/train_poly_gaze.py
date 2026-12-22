import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def standardize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std == 0] = 1.0
    return (x - mean) / std, mean, std


def kmeans_1d(x: np.ndarray, k: int, max_iter: int = 100) -> tuple[np.ndarray, np.ndarray]:
    if k <= 0:
        raise ValueError("k must be positive")
    if x.ndim != 1:
        raise ValueError("x must be 1D")
    if len(x) < k:
        raise ValueError("not enough samples for k clusters")

    centroids = np.quantile(x, np.linspace(0.0, 1.0, k))
    for _ in range(max_iter):
        distances = np.abs(x[:, None] - centroids[None, :])
        labels = distances.argmin(axis=1)
        new_centroids = centroids.copy()
        for i in range(k):
            mask = labels == i
            if np.any(mask):
                new_centroids[i] = x[mask].mean()
        if np.allclose(new_centroids, centroids):
            break
        centroids = new_centroids

    order = np.argsort(centroids)
    centroids = centroids[order]
    remap = np.empty_like(order)
    remap[order] = np.arange(k)
    labels = remap[labels]
    return labels, centroids


def uniform_split_by_line(
    df: pd.DataFrame,
    line_col: str,
    sort_col: str,
    test_ratio: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0.0 < test_ratio < 1.0:
        raise ValueError("test_ratio must be between 0 and 1")
    step = max(1, int(round(1.0 / test_ratio)))

    train_idx = []
    test_idx = []
    for _, group in df.groupby(line_col):
        group = group.sort_values(sort_col)
        idx = group.index.to_numpy()
        test_mask = np.zeros(len(idx), dtype=bool)
        test_mask[::step] = True
        test_idx.extend(idx[test_mask].tolist())
        train_idx.extend(idx[~test_mask].tolist())

    train_df = df.loc[train_idx].sort_values("frame_index").reset_index(drop=True)
    test_df = df.loc[test_idx].sort_values("frame_index").reset_index(drop=True)
    return train_df, test_df


def poly_features(x: np.ndarray, degree: int) -> np.ndarray:
    if degree < 1:
        raise ValueError("degree must be >= 1")
    feats = [x]
    if degree >= 2:
        feats.append(x**2)
        # pairwise interactions
        n = x.shape[1]
        interactions = []
        for i in range(n):
            for j in range(i + 1, n):
                interactions.append((x[:, i] * x[:, j])[:, None])
        if interactions:
            feats.append(np.hstack(interactions))
    if degree >= 3:
        feats.append(x**3)
    return np.hstack(feats)


def add_bias(x: np.ndarray) -> np.ndarray:
    return np.hstack([x, np.ones((x.shape[0], 1), dtype=x.dtype)])


def fit_ridge(x: np.ndarray, y: np.ndarray, reg: float) -> np.ndarray:
    xtx = x.T @ x
    reg_mat = np.eye(xtx.shape[0], dtype=xtx.dtype) * reg
    reg_mat[-1, -1] = 0.0
    return np.linalg.solve(xtx + reg_mat, x.T @ y)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    mae = np.mean(np.abs(err), axis=0)
    rmse = np.sqrt(np.mean(err**2, axis=0))
    return {
        "mae_yaw": float(mae[0]),
        "mae_pitch": float(mae[1]),
        "rmse_yaw": float(rmse[0]),
        "rmse_pitch": float(rmse[1]),
    }


def load_xy(path: str, feature_cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    cols = feature_cols + ["yaw_deg", "pitch_deg"]
    df = df.dropna(subset=cols)
    x = df[feature_cols].to_numpy(dtype=np.float64)
    y = df[["yaw_deg", "pitch_deg"]].to_numpy(dtype=np.float64)
    return x, y


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train polynomial ridge gaze model."
    )
    parser.add_argument(
        "--pupil",
        default=None,
        help="Pupil CSV with frame_index and pupil coords.",
    )
    parser.add_argument(
        "--yawpitch",
        default=None,
        help="Yaw/pitch CSV with frame_index and yaw_deg/pitch_deg.",
    )
    parser.add_argument(
        "--train",
        default="data/P01_16lines/train_test_coordinates/train_split.csv",
    )
    parser.add_argument(
        "--test",
        default="data/P01_16lines/train_test_coordinates/test_split.csv",
    )
    parser.add_argument("--degree", type=int, default=2)
    parser.add_argument("--reg", type=float, default=1e-4)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument(
        "--uniform-split",
        action="store_true",
        help="Use uniform split per yaw line (k-means on yaw).",
    )
    parser.add_argument("--k-lines", type=int, default=16)
    parser.add_argument("--sort-col", type=str, default="pitch_deg")
    parser.add_argument(
        "--train-out",
        default=None,
        help="Optional path to save generated train split.",
    )
    parser.add_argument(
        "--test-out",
        default=None,
        help="Optional path to save generated test split.",
    )
    parser.add_argument(
        "--weights-out",
        default="poly_gaze_weights.npz",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    feature_cols = [
        "left_pupil_cx",
        "left_pupil_cy",
        "right_pupil_cx",
        "right_pupil_cy",
    ]
    if args.pupil and args.yawpitch:
        pupil_df = pd.read_csv(args.pupil)
        yaw_df = pd.read_csv(args.yawpitch)
        pupil_df = pupil_df.dropna(subset=feature_cols + ["frame_index"])
        yaw_df = yaw_df.dropna(subset=["frame_index", "yaw_deg", "pitch_deg"])
        pupil_df["frame_index"] = pupil_df["frame_index"].astype(int)
        yaw_df["frame_index"] = yaw_df["frame_index"].astype(int)
        merged = pupil_df.merge(yaw_df, on="frame_index", how="inner")
        merged = merged.dropna(subset=feature_cols + ["yaw_deg", "pitch_deg"])
        if args.uniform_split:
            labels, _ = kmeans_1d(merged["yaw_deg"].to_numpy(), args.k_lines)
            merged = merged.copy()
            merged["line_id"] = labels
            train_df, test_df = uniform_split_by_line(
                merged, "line_id", args.sort_col, args.test_ratio
            )
        else:
            merged = merged.sample(frac=1.0, random_state=args.split_seed).reset_index(drop=True)
            test_size = int(round(len(merged) * args.test_ratio))
            test_df = merged.iloc[:test_size].reset_index(drop=True)
            train_df = merged.iloc[test_size:].reset_index(drop=True)
        if args.train_out:
            Path(args.train_out).parent.mkdir(parents=True, exist_ok=True)
            train_df.to_csv(args.train_out, index=False)
        if args.test_out:
            Path(args.test_out).parent.mkdir(parents=True, exist_ok=True)
            test_df.to_csv(args.test_out, index=False)
        x_train = train_df[feature_cols].to_numpy(dtype=np.float64)
        y_train = train_df[["yaw_deg", "pitch_deg"]].to_numpy(dtype=np.float64)
        x_test = test_df[feature_cols].to_numpy(dtype=np.float64)
        y_test = test_df[["yaw_deg", "pitch_deg"]].to_numpy(dtype=np.float64)
    else:
        x_train, y_train = load_xy(args.train, feature_cols)
        x_test, y_test = load_xy(args.test, feature_cols)

    x_train_std, mean, std = standardize(x_train)
    x_test_std = (x_test - mean) / std

    x_train_poly = poly_features(x_train_std, args.degree)
    x_test_poly = poly_features(x_test_std, args.degree)

    w = fit_ridge(add_bias(x_train_poly), y_train, reg=args.reg)
    y_pred = add_bias(x_test_poly) @ w

    m = metrics(y_test, y_pred)
    print("Train samples:", x_train.shape[0], "Test samples:", x_test.shape[0])
    print(
        "MAE yaw/pitch (deg):",
        f"{m['mae_yaw']:.4f}",
        f"{m['mae_pitch']:.4f}",
    )
    print(
        "RMSE yaw/pitch (deg):",
        f"{m['rmse_yaw']:.4f}",
        f"{m['rmse_pitch']:.4f}",
    )

    out_path = Path(args.weights_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        weights=w,
        feature_cols=np.array(feature_cols),
        scaler_mean=mean,
        scaler_std=std,
        degree=np.array([args.degree], dtype=np.int64),
        model_type=np.array(["poly"], dtype=object),
        reg=np.array([args.reg], dtype=np.float64),
    )
    print("Saved weights to:", out_path)


if __name__ == "__main__":
    main()
