"""Hand-designed invariant feature vector from 21 MediaPipe landmarks (x,y,z).

Invariance argument (also in the report):
 * Translation: only differences of points are used (distances, angles).
 * Scale: every distance is divided by the palm length s = |p9 - p0| (wrist -> middle-finger MCP).
 * Rotation: Euclidean distances and angles between difference vectors are invariant under any rotation
   R (|Ra-Rb| = |a-b|, <Ra,Rb> = <a,b>), hence in particular under in-plane rotation of the camera.
Features (D = 39):
   10 tip-tip distances, 5 tip-wrist distances, 5 tip-to-own-MCP distances (finger curl),
   15 joint angles (3 per finger), 4 abduction angles between adjacent finger axes (MCP->tip).
"""
import numpy as np
from itertools import combinations

WRIST = 0
TIPS = [4, 8, 12, 16, 20]
MCP = [2, 5, 9, 13, 17]                      # thumb uses MCP=2
CHAINS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]

def _angle(a, b, c):
    """angle at b between a-b and c-b, radians."""
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / np.maximum(np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1e-12)
    return np.arccos(np.clip(cos, -1, 1))

def invariant_features(L):
    """L: (N,21,3) or (21,3) -> (N,39)."""
    L = np.asarray(L, float)
    if L.ndim == 2: L = L[None]
    s = np.maximum(np.linalg.norm(L[:, 9] - L[:, 0], axis=-1), 1e-9)[:, None]
    f = []
    for i, j in combinations(range(5), 2):
        f.append(np.linalg.norm(L[:, TIPS[i]] - L[:, TIPS[j]], axis=-1)[:, None] / s)
    for t in TIPS: f.append(np.linalg.norm(L[:, t] - L[:, WRIST], axis=-1)[:, None] / s)
    for t, m in zip(TIPS, MCP): f.append(np.linalg.norm(L[:, t] - L[:, m], axis=-1)[:, None] / s)
    for ch in CHAINS:
        w = [WRIST] + ch
        for a, b, c in zip(w[0:3], w[1:4], w[2:5]):
            f.append(_angle(L[:, a], L[:, b], L[:, c])[:, None])
    axes = [L[:, t] - L[:, m] for t, m in zip(TIPS, MCP)]
    for a, b in zip(axes[:-1], axes[1:]):
        cos = (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12)
        f.append(np.arccos(np.clip(cos, -1, 1))[:, None])
    return np.hstack(f)

def raw_features(L):
    """Baseline for the ablation: raw (x,y) landmark coordinates, NOT invariant. (N,42)."""
    L = np.asarray(L, float)
    if L.ndim == 2: L = L[None]
    return L[:, :, :2].reshape(len(L), -1)

def centered_scaled_features(L):
    """Intermediate ablation: wrist-centred + palm-scaled coordinates (translation+scale invariant only). (N,63)."""
    L = np.asarray(L, float)
    if L.ndim == 2: L = L[None]
    s = np.maximum(np.linalg.norm(L[:, 9] - L[:, 0], axis=-1), 1e-9)[:, None, None]
    return ((L - L[:, :1]) / s).reshape(len(L), -1)

def rotate_inplane(L, theta):
    """Rotate landmarks about the z-axis by theta (rad), for the rotation-robustness test."""
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return np.asarray(L) @ R.T
