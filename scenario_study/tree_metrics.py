"""Score every assigned edge against the physical adjacency at each sample."""
import numpy as np


def tree_intact(tree, adjacency):
    """Return a (batch, steps) mask. The initial spanning tree never changes."""
    tree = np.asarray(tree)
    adjacency = np.asarray(adjacency)
    if (adjacency.ndim != 4 or adjacency.shape[2] != adjacency.shape[3]
            or not adjacency.shape[1] or tree.shape != adjacency.shape[:1] + adjacency.shape[2:]
            or tree.dtype != bool or adjacency.dtype != bool):
        raise ValueError("Expected boolean tree (B,N,N) and physical adjacency (B,K,N,N)")
    n = tree.shape[-1]
    if (n < 2 or not np.array_equal(tree, tree.swapaxes(-2, -1))
            or np.diagonal(tree, axis1=1, axis2=2).any()
            or (tree.sum((1, 2)) != 2 * (n - 1)).any()
            or not np.linalg.matrix_power(tree | np.eye(n, dtype=bool), n - 1).all()):
        raise ValueError("Every episode must have a valid undirected initial spanning tree")
    return (~tree[:, None] | adjacency).all(axis=(2, 3))
