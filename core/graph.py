"""Disease-interaction graph: node order, edges and adjacency builders.

The graph encodes clinical prior knowledge, NOT causality.
Convention: A[j, k] = 1 means a message flows from node j to node k.
"""
import numpy as np

NODES = ["CVD", "DM", "CKD"]  # fixed order used everywhere
IDX = {n: i for i, n in enumerate(NODES)}

# Directed pathway edges (source, target)
PATHWAY_EDGES = [
    ("DM", "CKD"),   # diabetic nephropathy
    ("DM", "CVD"),   # diabetic vascular risk
    ("CKD", "CVD"),  # cardiorenal
    ("CVD", "CKD"),  # cardiorenal
]


def edge_name(src: str, dst: str) -> str:
    return f"{src}->{dst}"


def adjacency_from_edges(edges) -> np.ndarray:
    """Build a 3x3 float adjacency from a list of (src, dst) names."""
    A = np.zeros((3, 3), dtype=np.float32)
    for s, d in edges:
        A[IDX[s], IDX[d]] = 1.0
    return A


def pathway_adjacency() -> np.ndarray:
    return adjacency_from_edges(PATHWAY_EDGES)


def self_only_adjacency() -> np.ndarray:
    """No messages between diseases (only the self term acts in the GNN)."""
    return np.zeros((3, 3), dtype=np.float32)


def full_adjacency() -> np.ndarray:
    """Fully connected, undirected (every pair in both directions, no self-loops)."""
    return (np.ones((3, 3)) - np.eye(3)).astype(np.float32)


def random_adjacency(seed: int, n_edges: int = len(PATHWAY_EDGES)) -> np.ndarray:
    """Random directed graph with the same number of edges, no self-loops."""
    rng = np.random.default_rng(seed)
    candidates = [(j, k) for j in range(3) for k in range(3) if j != k]  # 6 possible
    chosen = rng.choice(len(candidates), size=n_edges, replace=False)
    A = np.zeros((3, 3), dtype=np.float32)
    for c in chosen:
        j, k = candidates[c]
        A[j, k] = 1.0
    return A


def get_adjacency(variant: str, seed: int = 0) -> np.ndarray:
    """variant in {'pathway','self','random','full'}."""
    if variant == "pathway":
        return pathway_adjacency()
    if variant == "self":
        return self_only_adjacency()
    if variant == "random":
        return random_adjacency(seed)
    if variant == "full":
        return full_adjacency()
    raise ValueError(f"Unknown graph variant: {variant}")


def mean_aggregation_weights(A: np.ndarray) -> np.ndarray:
    """alpha[j, k] = A[j, k] / |N(k)| (in-degree normalised). Nodes with no neighbours get 0."""
    in_deg = A.sum(axis=0, keepdims=True)  # |N(k)| per target column
    return np.divide(A, in_deg, out=np.zeros_like(A), where=in_deg > 0)


def edges_of(A: np.ndarray):
    """List the (src, dst) names of non-zero entries."""
    return [(NODES[j], NODES[k]) for j in range(3) for k in range(3) if A[j, k] > 0]
