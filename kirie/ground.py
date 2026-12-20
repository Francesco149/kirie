"""The backdrop of a picture, read in one place: master, sheets, steps and gates must all mean the same colour."""
import numpy as np


def ground(a):
    """the colour of the backdrop: the one that rules the rim. (Not the top edge alone: a sheet of legs begins with the hips)"""
    h = a.shape[0] * 9 // 10; r = np.concatenate([a[:4].reshape(-1, 3), a[:h, :4].reshape(-1, 3), a[:h, -4:].reshape(-1, 3)]).astype(np.float32); q = (r // 16).astype(int) @ [1024, 32, 1]; v, n = np.unique(q, return_counts=True); m = np.median(r[q == v[n.argmax()]], 0); return np.median(r[np.abs(r - m).max(-1) < 14], 0)
