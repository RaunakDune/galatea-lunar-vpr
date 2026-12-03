"""Local scorers shared by rerank.py (paper experiments) and robust_rerank.py (robustness tests)."""
import numpy as np, torch, cv2


def topk_idx(sp, k):
    """Indices of the keypoints that topk_kp keeps (all of them, in stored order, if there are <= k)."""
    sc = sp['sc'].float()
    return torch.argsort(sc, descending=True)[:k] if len(sc) > k else torch.arange(len(sc))


def topk_kp(sp, k):
    kp, sc, de = sp['kp'].float(), sp['sc'].float(), sp['desc'].float()
    if len(sc) > k:
        idx = torch.argsort(sc, descending=True)[:k]
        kp, sc, de = kp[idx], sc[idx], de[idx]
    return kp, sc, torch.nn.functional.normalize(de, dim=1)


# Fixed scales of the metric 3-D modes: medians over the validation images of the per-image mean of
# min(d, 200 m) and of log(1 + d) (geom3d.py points, top-384 keypoints).
S3D_CLIP, S3D_LOG = 133.0, 5.96


def structure(x, mode='2d'):
    """Intra-image structure matrix of the FGW term.
    2d: image-plane distances between keypoints x [n, 2] (pixels), normalised to mean 1.
    3d: Euclidean distances between the keypoints' 3-D points x [n, 3] (metres), normalised to mean 1.
    3dlog: log(1 + d) of the 3-D distances, normalised to mean 1.
    3dclip, 3dlogfix: metric variants with one fixed scale for all images (3-D distances have a known
    scale, which per-image normalisation discards): min(d, 200 m) / S3D_CLIP and log(1 + d) / S3D_LOG."""
    C = torch.cdist(x, x)
    if mode == '3dclip':
        return C.clamp(max=200.0) / S3D_CLIP
    if mode == '3dlogfix':
        return torch.log1p(C) / S3D_LOG
    if mode == '3dlog':
        C = torch.log1p(C)
    return C / (C.mean() + 1e-9)


def ransac_inliers(p1, p2):
    if len(p1) < 8:
        return 0
    try:
        F, mask = cv2.findFundamentalMat(p1.astype(np.float64), p2.astype(np.float64), cv2.USAC_MAGSAC, 1.5, 0.999, 2000)
    except cv2.error:
        return 0
    return 0 if mask is None else int(mask.sum())


def log_sinkhorn_dustbin(S, z, iters=50):
    """S: [p,q] similarity/eps; z: dust-bin score. Marginals: rows 1 (+ q for bin), cols 1 (+ p for bin)."""
    p_, q_ = S.shape
    Sa = torch.full((p_ + 1, q_ + 1), float(z))
    Sa[:p_, :q_] = S
    log_a = torch.zeros(p_ + 1); log_a[-1] = np.log(q_)
    log_b = torch.zeros(q_ + 1); log_b[-1] = np.log(p_)
    norm = -np.log(p_ + q_)
    log_a = log_a + norm; log_b = log_b + norm
    u = torch.zeros(p_ + 1); v = torch.zeros(q_ + 1)
    for _ in range(iters):
        u = log_a - torch.logsumexp(Sa + v[None], 1)
        v = log_b - torch.logsumexp(Sa + u[:, None], 0)
    return (Sa + u[:, None] + v[None] - norm).exp()          # rows of real points sum to 1


def mutual_matches(T, thr=0.2):
    Tc = T[:-1, :-1]
    if Tc.numel() == 0:
        return np.zeros((0, 2), int)
    m0 = Tc.argmax(1); m1 = Tc.argmax(0)
    i = torch.arange(Tc.shape[0])
    ok = (m1[m0] == i) & (Tc[i, m0] > thr)
    return torch.stack([i[ok], m0[ok]], 1).numpy()


def uot_match(d1, d2, eps=0.05, z=None):
    sim = d1 @ d2.T
    z = (0.75 / eps) if z is None else z        # a pair is preferred to the bin if cos > ~0.75
    return log_sinkhorn_dustbin(sim / eps, z)


def fgw_match(k1, d1, k2, d2, alpha=0.3, eps=0.05, outer=5, cbin=0.25, C1=None, C2=None):
    """Partial fused Gromov-Wasserstein (square loss) with dust-bins, fixed-budget entropic heuristic
    (with unit-mass rescaling at each outer iteration).
    C1, C2: optional structure matrices (see structure()); default: image-plane distances of k1, k2."""
    M = 1 - d1 @ d2.T                                        # appearance cost in [0,2]
    C1 = structure(k1) if C1 is None else C1
    C2 = structure(k2) if C2 is None else C2
    z = -cbin / eps                                          # a pair beats the bin if fused cost < cbin
    T = log_sinkhorn_dustbin(-M / eps, z)
    for _ in range(outer):
        P = T[:-1, :-1]
        P = P / (P.sum() + 1e-9)                             # transported part, normalised
        pm, qm = P.sum(1), P.sum(0)
        G = (C1 ** 2 @ pm)[:, None] + (C2 ** 2 @ qm)[None, :] - 2 * C1 @ P @ C2.T
        Cf = (1 - alpha) * M + alpha * G
        T = log_sinkhorn_dustbin(-Cf / eps, z)
    return T


def mnn_matches(dq, dc, thr=0.7):
    s = dq @ dc.T
    a, b = s.argmax(1), s.argmax(0)
    i = torch.arange(len(a)); ok = (b[a] == i) & (s[i, a] > thr)
    return torch.stack([i[ok], a[ok]], 1).numpy()


_CLIPPER = None


def _clipper_lib():
    """ctypes handle to clipper_c (scripts/clipper_c.cpp, a C wrapper around mit-acl/clipper)."""
    global _CLIPPER
    if _CLIPPER is None:
        import ctypes, os
        lib = ctypes.CDLL(os.environ.get('CLIPPER_C', os.path.expanduser('~/clipper_c/libclipper_c.so')))
        dp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
        lib.clipper_select.argtypes = [dp, ctypes.c_int, dp, ctypes.c_int, ctypes.c_int, ip, ctypes.c_int,
                                       ctypes.c_double, ctypes.c_double, ip]
        lib.clipper_select.restype = ctypes.c_int
        _CLIPPER = (lib, dp, ip)
    return _CLIPPER


def clipper_matches(k1, d1, k2, d2, P1=None, P2=None, eps=8.0, sigma=None, topk=3, simthr=0.3):
    """CLIPPER (Lusk et al., ICRA 2021; the matcher of LunarLoc): putative associations are the topk
    descriptor neighbours of every keypoint of image 1 (cosine > simthr); CLIPPER keeps the densest set
    that is consistent in pairwise Euclidean distance (|d1 - d2| < eps, weight exp(-(d1 - d2)^2 / 2 sigma^2),
    sigma = eps / 2), with its default DSD_HEU rounding.
    Distances are image-plane (pixels) by default, or between the 3-D points P1, P2 (metres) when given.
    Returns the selected associations [m, 2] (indices into image 1 and image 2)."""
    s = d1 @ d2.T
    if s.numel() == 0:
        return np.zeros((0, 2), int)
    v, j = s.topk(min(topk, s.shape[1]), dim=1)
    i = torch.arange(s.shape[0])[:, None].expand_as(j)
    keep = (v > simthr).flatten()
    A = np.ascontiguousarray(torch.stack([i.flatten(), j.flatten()], 1)[keep].numpy().astype(np.int32))
    if len(A) < 3:
        return np.zeros((0, 2), int)
    X1 = np.ascontiguousarray((k1 if P1 is None else P1).double().numpy())
    X2 = np.ascontiguousarray((k2 if P2 is None else P2).double().numpy())
    lib, dp, ip = _clipper_lib()
    out = np.zeros((len(A), 2), np.int32)
    n = lib.clipper_select(X1.ctypes.data_as(dp), len(X1), X2.ctypes.data_as(dp), len(X2), X1.shape[1],
                           A.ctypes.data_as(ip), len(A), float(eps), float(eps / 2 if sigma is None else sigma),
                           out.ctypes.data_as(ip))
    return out[:n].astype(int)
