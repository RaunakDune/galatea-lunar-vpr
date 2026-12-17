"""Runnable reference for soft voting across nearby reference views. NumPy only.
The caller controls which gallery is available. Heading angles are degrees.
Defaults describe the exploratory v2 NetVLAD image-only multiscale setting.
"""

import numpy as np


def wrap(delta):
    return (delta + 180.0) % 360.0 - 180.0


def map_vote(
    similarity,
    map_xy_yaw,
    *,
    measured_heading=None,
    temperature=0.1,
    neighbor_weight=0.25,
    heading_weight=0.0,
    radius=10.0,
    yaw_window=60.0,
):
    """Return indices of selected map images. No query positions are consumed.

    similarity has shape (queries,references), map_xy_yaw is (references,3).
    Defaults are for small maps. For large maps cache a sparse adjacency matrix.
    """
    S = np.asarray(similarity, dtype=float)
    db = np.asarray(map_xy_yaw, dtype=float)
    if S.ndim != 2 or db.shape != (S.shape[1], 3) or not len(db):
        raise ValueError("Check the similarity and pose shapes")
    if not np.isfinite(S).all() or not np.isfinite(db).all():
        raise ValueError("Map and scores must be finite")
    if not (
        temperature > 0
        and radius > 0
        and yaw_window > 0
        and heading_weight >= 0
        and 0 <= neighbor_weight <= 1
    ):
        raise ValueError("Invalid scale or weight")
    if heading_weight:
        q = np.asarray(measured_heading, dtype=float)
        if q.shape != (len(S),) or not np.isfinite(q).all():
            raise ValueError("Supply one finite heading measurement per query")
        S = S - heading_weight * (wrap(q[:, None] - db[:, 2]) / 20.0) ** 2
    near = np.linalg.norm(db[:, None, :2] - db[None, :, :2], axis=-1) < radius
    near &= np.abs(wrap(db[:, None, 2] - db[:, 2])) < yaw_window
    L = np.exp((S - S.max(1, keepdims=True)) / temperature)
    score = L + neighbor_weight * (L @ near.astype(float) - L)
    if neighbor_weight == 1:
        score += 1e-12 * L
    return np.argmax(score, axis=1)


if __name__ == "__main__":
    from study_paths import RESULTS

    out = []
    for scene in (1001, 1002, 1003):
        a = np.load(RESULTS / f"v2_t{scene}.npz")
        S = a["v2nv"]
        n = S.shape[1]
        db = a["poses"][:n]
        q = a["poses"][n:]
        yaw = q[:, 2] + np.tile(np.random.default_rng(scene).normal(0, 10, n), 7)
        runs = []
        for g, b in [(0, 0), (0.25, 0), (0, 0.003), (0.5, 0.003), (1, 0.003)]:
            ids = map_vote(
                S, db, measured_heading=yaw, heading_weight=b, neighbor_weight=g
            )
            err = np.linalg.norm(q[:, :2] - db[ids, :2], axis=1)
            ok = np.abs(wrap(q[:, 2] - db[ids, 2])) < 60
            runs.append([100 * np.mean((err < r) & ok) for r in (3, 5, 10, 20)])
        out.append(runs)
    T = np.mean(out, 0)
    print("Global, map, heading, multiscale with heading, full vote with heading")
    print("Columns: 3, 5, 10, 20 metres")
    print(T.round(2))
    np.testing.assert_allclose(
        T,
        [
            [58.16, 66.89, 78.16, 83.49],
            [58.35, 67.33, 79.30, 84.73],
            [59.81, 68.63, 80.25, 86.00],
            [59.11, 68.57, 82.29, 87.33],
            [40.44, 54.41, 82.95, 87.21],
        ],
        atol=0.005,
        rtol=0,
    )
