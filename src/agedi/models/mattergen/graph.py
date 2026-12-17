"""MatterGen's neighbour graph.

Ported from MatterGen and fairchem, see LICENSE in this directory.  The published
weights were trained on this graph, so it is rebuilt here instead of using the
neighbour list of :class:`~agedi.data.AtomsGraph`.
"""

from typing import Tuple

import torch


def _max_images(cell: torch.Tensor, cutoff: float, limit: int) -> Tuple[int, int, int]:
    """Number of periodic images needed along each lattice vector, at most *limit*."""
    a, b, c = cell.unbind(1)
    volume = (a * torch.linalg.cross(b, c)).sum(-1, keepdim=True)
    images = []
    for u, v in ((b, c), (c, a), (a, b)):
        inverse_height = torch.linalg.vector_norm(
            torch.linalg.cross(u, v) / volume, dim=-1
        )
        # A flat cell has infinite images; the limit applies.
        needed = torch.nan_to_num(cutoff * inverse_height, nan=limit, posinf=limit)
        images.append(min(int(torch.ceil(needed).max()), limit))
    return tuple(images)


def capped_edges(
    pos: torch.Tensor,
    cell: torch.Tensor,
    n_atoms: torch.Tensor,
    cutoff: float,
    max_neighbors: int,
    max_images: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Find the nearest periodic neighbours of every atom.

    Parameters
    ----------
    pos : torch.Tensor
        Cartesian positions, shape ``(n_nodes, 3)``.
    cell : torch.Tensor
        Cells with the lattice vectors as rows, shape ``(n_graphs, 3, 3)``.
    n_atoms : torch.Tensor
        Number of atoms per graph.
    cutoff : float
        Cutoff radius in Å.
    max_neighbors : int
        Number of neighbours to keep per atom, the nearest first.
    max_images : int
        Largest number of cell images searched in each direction.

    Returns
    -------
    source, target : torch.Tensor
        Atoms of every edge, shape ``(n_edges,)``.
    shifts : torch.Tensor
        Integer lattice translation of the source atom, shape ``(n_edges, 3)``.
    """
    device = pos.device
    # All ordered pairs of atoms within each graph, sorted by the target atom.
    first = torch.cumsum(n_atoms, 0) - n_atoms
    graph = torch.repeat_interleave(torch.arange(len(n_atoms), device=device), n_atoms)
    degree = n_atoms[graph]
    target = torch.repeat_interleave(torch.arange(len(pos), device=device), degree)
    start = torch.cumsum(degree, 0) - degree
    source = torch.arange(len(target), device=device) - start[target]
    source = source + first[graph[target]]

    ranges = [
        torch.arange(-n, n + 1, device=device)
        for n in _max_images(cell, cutoff, max_images)
    ]
    images = torch.cartesian_prod(*ranges)
    translations = torch.einsum("si,gij->gsj", images.to(cell.dtype), cell)
    vectors = (pos[source] - pos[target]).unsqueeze(1) + translations[graph[target]]
    squared = vectors.square().sum(-1)

    # Nearly coinciding atoms are no neighbours, as in MatterGen.
    pair, image = torch.nonzero(
        (squared <= cutoff**2) & (squared > 1e-4), as_tuple=True
    )
    source, target, shifts = source[pair], target[pair], images[image]
    squared = squared[pair, image]

    count = torch.bincount(target, minlength=len(pos))
    if len(target) and int(count.max()) > max_neighbors:
        # Rank the edges of every atom by length: sort by length, then by atom.
        order = torch.argsort(squared, stable=True)
        order = order[torch.argsort(target[order], stable=True)]
        begin = torch.cumsum(count, 0) - count
        rank = torch.arange(len(order), device=device) - begin[target[order]]
        keep = torch.zeros_like(target, dtype=torch.bool)
        keep[order[rank < max_neighbors]] = True
        source, target, shifts = source[keep], target[keep], shifts[keep]
    return source, target, shifts


def symmetric_edges(
    source: torch.Tensor, target: torch.Tensor, shifts: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep one direction of every edge and add its opposite.

    With a limited number of neighbours some edges exist in one direction only.
    MatterGen keeps those with ``source < target``, or for an atom and its own image
    those with a lexicographically negative shift, and mirrors them.

    Returns
    -------
    source, target, shifts : torch.Tensor
        The edges; the opposite of edge ``e`` is ``e + n_edges / 2``, modulo
        ``n_edges``.
    """
    x, y, z = shifts.unbind(1)
    negative = (x < 0) | ((x == 0) & ((y < 0) | ((y == 0) & (z < 0))))
    keep = (source < target) | ((source == target) & negative)
    source, target, shifts = source[keep], target[keep], shifts[keep]
    return (
        torch.cat([source, target]),
        torch.cat([target, source]),
        torch.cat([shifts, -shifts]),
    )
