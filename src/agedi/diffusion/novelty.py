"""Feature-space novelty guidance for diffusion sampling.

Where :mod:`agedi.diffusion.guidance` pulls samples *towards* low-energy
geometries, this module pushes them *away* from structures that have already
been seen.  It is intended for global-optimisation loops, where the score model
is repeatedly retrained on what has been found so far and therefore tends to
re-propose the same minima.

Each structure is summarised by a feature vector — the pooled scalar
representation of the score model's backbone — and a repulsive potential is
applied in that feature space during the reverse trajectory:

.. math::

    \\Phi_g = \\sum_{j} \\exp\\left(
        -\\frac{\\lVert \\hat f_g - \\hat f_j \\rVert^2}{2\\sigma^2}\\right),
    \\qquad
    \\Delta x = -\\eta\\, w(t)\\, \\mathrm{d}t\\,
        \\nabla_x \\sum_g \\frac{\\Phi_g}{\\max(1, \\Phi_g)}

where :math:`j` runs over a persistent *archive* of already-found structures
and over the other members of the current batch, and :math:`w(t)` is a bell
window over diffusion time.

Three details of that expression are deliberate.  The :math:`\\mathrm{d}t`
makes the accumulated bias a property of the trajectory rather than of how
finely it is discretised.  The :math:`\\max(1, \\Phi_g)` denominator — detached,
so it rescales the potential rather than reshaping it — stops the repulsion
from growing with the density of the archive, which would otherwise make a
fixed :math:`\\eta` steadily more aggressive as a global-optimisation campaign
fills the archive up; below one effective neighbour it does nothing, so a
structure far from everything is still left alone.  And :math:`w(t)` is a bell
rather than the front-loaded :math:`t^\\zeta`, because the guidance is only
meaningful in a window: at :math:`t \\to 1` the samples are a noise gas whose
features sit far from every archive entry, so the kernel is dead and the
in-batch term merely amplifies noise, while at :math:`t \\to 0` the basin is
already committed and repulsion only distorts a finished geometry.

The potential is a plain sum of Gaussians — the bias metadynamics deposits —
and *not* its logarithm.  This matters: for a single reference,
:math:`\\log` of a Gaussian is an inverted parabola whose gradient grows
without bound with distance, so a structure that is already far from
everything known would be pushed hardest.  The un-logged sum has the opposite
and correct behaviour, its gradient decaying with the Gaussian tail, so
repulsion is felt only near already-visited structures and distant references
drop out of the sum automatically.

This is the `Particle Guidance <https://arxiv.org/abs/2310.13102>`_ framework
of Corso et al. (ICLR 2024) extended with a fixed archive term — equivalently,
a metadynamics history bias applied in feature space during denoising.

This module provides:

- :class:`NoveltyGuidanceConfig` – configuration dataclass.
- :func:`structure_features` – pooled backbone features for a batch.
- :class:`FeatureArchive` – reference features of already-found structures.
- :func:`resolve_novelty_config` – calibrate ``sigma`` against the archive.
- :func:`novelty_guidance_step` – one guidance step (module-level).
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, List, Optional, Sequence

import torch

from agedi.data import MASK_MODALITIES, AtomsGraph

from .guidance import call_with_elements

if TYPE_CHECKING:
    from ase import Atoms

    from agedi.diffusion.noisers import Noiser
    from agedi.models.score import ScoreModel


@dataclasses.dataclass
class NoveltyGuidanceConfig:
    """Configuration for feature-space novelty guidance.

    Parameters
    ----------
    guidance : float or None
        Scale of the repulsion, expressed **per unit diffusion time**: the step
        applied at each reverse step is multiplied by ``dt``, so the total
        accumulated bias is independent of how many ``steps`` the trajectory
        uses.  ``0.0`` (the default) disables novelty guidance entirely.

        ``None`` calibrates it automatically against ``target_displacement``
        — see :class:`NoveltyCalibrator`.  This is usually what you want,
        because the raw gradient magnitude is set by the backbone's
        activations and therefore changes with every retraining, so a
        hand-tuned number does not survive a global-optimisation campaign.
    target_displacement : float
        How far, in Ångström, novelty guidance should move a structure at
        *typical* repulsion over the whole trajectory.  Only used when
        ``guidance`` is ``None``.  Think of it as the budget the repulsion is
        allowed to spend on nudging a sample out of a basin: a few tenths of an
        Ångström changes which minimum it falls into, an Ångström or more
        rewrites the geometry.  Structures repelled harder than typical move
        further (up to ``max_step_size`` per step) and ones that are already
        novel move less — the calibration fixes the scale, it does not flatten
        the spread.
    sigma : float or None
        Bandwidth of the Gaussian kernel in unit-normalised feature space,
        where distances lie in ``[0, 2]``.

        The repulsive force on a structure at feature distance ``d`` from a
        reference goes as ``d * exp(-d**2 / (2 * sigma**2))``: it is **zero at
        ``d = 0``**, peaks at ``d = sigma``, and decays beyond.  So ``sigma``
        sets the radius of "too similar" — it should sit near the feature
        distance that separates structures you consider duplicates, and
        anything more than a few ``sigma`` away is left alone.

        ``None`` (the default) calibrates it automatically from the archive's
        own pairwise-distance distribution, at the ``sigma_quantile``
        quantile — see :func:`resolve_novelty_config`.  A fixed value in a feature
        space that is rebuilt on every retraining is a guess; the quantile is
        not.
    sigma_quantile : float
        Quantile of the archive's pairwise feature-distance distribution used
        as ``sigma`` when the latter is ``None``.  The default ``0.05`` reads
        as "the closest 5% of archive pairs are what I mean by duplicates".
        Ignored when ``sigma`` is set explicitly.
    schedule : str
        Shape of the time-dependent weight:

        ``"gaussian"`` (default)
            ``exp(-(t - t_center)**2 / (2 * t_width**2))`` — a bell centred at
            ``t_center``.  This is the right shape because the guidance is only
            *meaningful* in a window: at ``t -> 1`` the samples are a noise gas
            whose features sit far from every archive entry, so the kernel is
            dead and the in-batch term merely amplifies noise, while at
            ``t -> 0`` the basin is already committed and repulsion only
            distorts a finished geometry.
        ``"power"``
            ``t**zeta`` — the original front-loaded schedule, kept for
            reproducing earlier runs.
    t_center : float
        Centre of the Gaussian time window.  Ignored unless
        ``schedule="gaussian"``.
    t_width : float
        Standard deviation of the Gaussian time window.  Ignored unless
        ``schedule="gaussian"``.
    zeta : float
        Exponent of the ``t**zeta`` weight.  Ignored unless
        ``schedule="power"``.
    max_step_size : float
        Cap on the per-atom displacement magnitude (Å).  Applied as a *single*
        rescaling per structure — the largest per-atom displacement in a
        structure is brought down to this value and every atom of that
        structure is scaled by the same factor — so the applied step stays
        parallel to the gradient instead of being sheared by per-atom clipping.
    include_batch : bool
        Whether to also repel the members of the current batch from each other.
        Costs nothing extra — the features are already computed — and prevents
        a whole batch from collapsing into the same new basin.
    batch_weight : float
        Relative weight of the in-batch repulsion against the archive term.
        In-batch pairs are counted once, like archive pairs, so ``1.0`` (the
        default) means an in-batch neighbour repels exactly as hard as an
        archive entry at the same feature distance.
    normalize_density : bool
        Divide each structure's repulsion by its own kernel sum — the
        "effective number of references within ``sigma``" — clamped below at
        ``1.0``.  Without this, the gradient magnitude grows with the local
        density of the archive, so the same ``guidance`` becomes steadily more
        aggressive as a global-optimisation campaign fills the archive up.  The
        denominator is detached, and the clamp means a sample far from
        everything is unaffected: the force still decays to zero with the
        Gaussian tail.  Set to ``False`` for the plain sum-of-Gaussians bias.
    pool : str
        How to pool per-atom features into a structure feature: ``"mean"``
        (default, size-invariant) or ``"sum"``.
    """

    guidance: Optional[float] = 0.0
    target_displacement: float = 0.2
    sigma: Optional[float] = None
    sigma_quantile: float = 0.05
    schedule: str = "gaussian"
    t_center: float = 0.5
    t_width: float = 0.2
    zeta: float = 1.0
    max_step_size: float = 0.1
    include_batch: bool = True
    batch_weight: float = 1.0
    normalize_density: bool = True
    pool: str = "mean"

    def __post_init__(self) -> None:
        """Validate the schedule name and the bandwidth parameters."""
        if self.schedule not in ("gaussian", "power"):
            raise ValueError(
                f"schedule must be 'gaussian' or 'power', got {self.schedule!r}"
            )
        if self.schedule == "gaussian" and self.t_width <= 0.0:
            raise ValueError(f"t_width must be positive, got {self.t_width}")
        if self.sigma is not None and self.sigma <= 0.0:
            raise ValueError(f"sigma must be positive, got {self.sigma}")
        if not 0.0 < self.sigma_quantile < 1.0:
            raise ValueError(
                f"sigma_quantile must lie in (0, 1), got {self.sigma_quantile}"
            )
        if self.guidance is None and self.target_displacement <= 0.0:
            raise ValueError(
                "target_displacement must be positive when guidance is None, "
                f"got {self.target_displacement}"
            )


def _mobile_node_weights(batch: AtomsGraph) -> Optional[torch.Tensor]:
    """Return per-node weights that exclude fixed (template) atoms.

    Atoms that are still generated in at least one modality count as mobile.

    Parameters
    ----------
    batch : AtomsGraph
        The batch to inspect.

    Returns
    -------
    torch.Tensor or None
        A ``(n_nodes,)`` float tensor that is ``0.0`` for fixed atoms and
        ``1.0`` for mobile ones, or ``None`` when the batch carries no mask
        (in which case every atom is mobile).
    """
    if not any(batch.has_mask(key) for key in MASK_MODALITIES):
        return None
    return (~batch.mask).to(batch.pos.dtype)


def structure_features(
    batch: AtomsGraph,
    score_model: "ScoreModel",
    positions: Optional[torch.Tensor] = None,
    pool: str = "mean",
    normalize: bool = True,
) -> torch.Tensor:
    """Compute one feature vector per structure in *batch*.

    Runs the score model's backbone and pools the resulting per-atom scalar
    representation over the mobile atoms of each graph.  Fixed template atoms
    are excluded from the pooling: they are identical across every sample and
    would only dilute the signal.

    This deliberately re-runs the backbone rather than reading
    ``batch.representation``, because
    :meth:`~agedi.models.score.ScoreModel.forward_sample` mutates that
    representation in place by concatenating conditioning columns onto it.

    Parameters
    ----------
    batch : AtomsGraph
        A batch of structures.  Its neighbour list is used as-is.
    score_model : ScoreModel
        The score model whose translator and backbone define the feature.
    positions : torch.Tensor, optional
        Positions to substitute for ``batch.pos``.  Pass a tensor with
        ``requires_grad=True`` to obtain features that are differentiable with
        respect to the atomic positions.  When ``None``, ``batch.pos`` is used.
    pool : str, optional
        ``"mean"`` (default) or ``"sum"``.
    normalize : bool, optional
        Whether to scale each feature vector to unit length.  Defaults to
        ``True``, which makes the kernel bandwidth independent of the overall
        magnitude of the backbone activations.

    Returns
    -------
    torch.Tensor
        Feature tensor of shape ``(n_graphs, n_features)``.

    Raises
    ------
    ValueError
        If *pool* is not ``"mean"`` or ``"sum"``.
    """
    if pool not in ("mean", "sum"):
        raise ValueError(f"pool must be 'mean' or 'sum', got {pool!r}")

    translated = score_model.translator.translate_input(batch, positions=positions)
    out = score_model.representation(translated)
    rep = score_model.translator.extract_representation(batch, out)

    # (n_nodes, n_features, 1) -> (n_nodes, n_features)
    scalar = rep.scalar.squeeze(-1)

    idx = batch.batch
    n_graphs = int(batch.batch_size)

    weights = _mobile_node_weights(batch)
    if weights is not None:
        scalar = scalar * weights.unsqueeze(-1)

    features = torch.zeros(
        n_graphs, scalar.shape[1], dtype=scalar.dtype, device=scalar.device
    ).index_add_(0, idx, scalar)

    if pool == "mean":
        ones = (
            weights if weights is not None else torch.ones_like(idx, dtype=scalar.dtype)
        )
        counts = torch.zeros(
            n_graphs, dtype=scalar.dtype, device=scalar.device
        ).index_add_(0, idx, ones)
        features = features / counts.clamp(min=1.0).unsqueeze(-1)

    if normalize:
        features = features / (features.norm(dim=-1, keepdim=True) + 1e-12)

    return features


def atom_features(
    batch: AtomsGraph,
    score_model: "ScoreModel",
    positions: Optional[torch.Tensor] = None,
    normalize: bool = True,
) -> torch.Tensor:
    """Compute one feature vector per **atom** in *batch* -- no pooling.

    Same backbone forward pass as :func:`structure_features`, stopping
    before the per-structure pooling step, for callers that need each
    atom's own local-environment feature rather than one summary vector
    per structure -- e.g. measuring how *internally* similar a structure's
    atoms are to each other (a proxy for local symmetry/order), which a
    pooled feature cannot distinguish from a structure whose atoms are all
    different but happen to average out to the same point.

    Unlike :func:`structure_features`, this does **not** exclude fixed
    (template) atoms -- there is no pooling here for them to dilute, so
    every atom in *batch* gets a feature. A caller that needs to exclude
    them can do so with ``batch.mask`` on the returned tensor, using
    ``batch.batch`` to know which atom belongs to which structure.

    Parameters
    ----------
    batch : AtomsGraph
        A batch of structures.  Its neighbour list is used as-is.
    score_model : ScoreModel
        The score model whose translator and backbone define the feature.
    positions : torch.Tensor, optional
        Positions to substitute for ``batch.pos``.  Pass a tensor with
        ``requires_grad=True`` to obtain features that are differentiable
        with respect to the atomic positions.  When ``None``, ``batch.pos``
        is used.
    normalize : bool, optional
        Whether to scale each atom's feature vector to unit length.
        Defaults to ``True``, for the same reason as
        :func:`structure_features`: makes any downstream kernel bandwidth
        independent of the backbone activations' overall magnitude.

    Returns
    -------
    torch.Tensor
        Feature tensor of shape ``(n_nodes, n_features)``, one row per atom
        across the whole batch, in ``batch``'s own node order. Group by
        structure via ``batch.batch``.
    """
    translated = score_model.translator.translate_input(batch, positions=positions)
    out = score_model.representation(translated)
    rep = score_model.translator.extract_representation(batch, out)

    # (n_nodes, n_features, 1) -> (n_nodes, n_features)
    scalar = rep.scalar.squeeze(-1)

    if normalize:
        scalar = scalar / (scalar.norm(dim=-1, keepdim=True) + 1e-12)

    return scalar


def atom_features_from_structures(
    score_model: "ScoreModel",
    structures: Sequence["Atoms"],
    cutoff: float = 6.0,
    batch_size: int = 64,
    device: Optional[torch.device] = None,
    fully_connected: bool = False,
    normalize: bool = True,
    noisers: Sequence["Noiser"] = (),
) -> List[torch.Tensor]:
    """Per-atom backbone features for a set of ASE structures, grouped by
    structure.

    Mirrors :meth:`FeatureArchive.from_structures`'s graph construction
    (same *cutoff*/*fully_connected*/*batch_size* handling, so features sit
    in the same space as :func:`structure_features` would use for the same
    structures) but stops before pooling, via :func:`atom_features`.

    Does not support ``n_template`` masking (unlike
    :meth:`FeatureArchive.from_structures`) -- there is no pooling step
    here for a template to need excluding from; callers with a template
    should filter the returned per-structure tensors using each
    structure's own ``FixAtoms`` indices instead.

    Parameters
    ----------
    score_model : ScoreModel
        The score model defining the feature space.
    structures : Sequence[Atoms]
        Structures to featurise.
    cutoff : float, optional
        Neighbour-list cutoff used when converting to graphs.  Should match
        the cutoff the score model was trained with.
    batch_size : int, optional
        Number of structures featurised per forward pass.
    device : torch.device, optional
        Device to run on.  Defaults to the score model's device.
    fully_connected : bool, optional
        Build each graph with the fully-connected backbone topology
        instead of a *cutoff*-based neighbour list.  Must match how the
        structures being compared against were built.  Defaults to
        ``False``.
    normalize : bool, optional
        Forwarded to :func:`atom_features`.  Defaults to ``True``.
    noisers : sequence of Noiser, optional
        The noisers of the diffusion model.  Required for a model with a
        ``type_map``, whose score network takes indices instead of atomic numbers.

    Returns
    -------
    list of torch.Tensor
        One tensor per input structure, in the same order, each of shape
        ``(n_atoms_i, n_features)``.  Empty list for empty *structures*.
    """
    from torch_geometric.data import Batch

    if len(structures) == 0:
        return []

    if device is None:
        device = next(score_model.parameters()).device

    results: List[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(structures), batch_size):
            chunk = structures[start : start + batch_size]
            graphs = [
                AtomsGraph.from_atoms(
                    atoms, cutoff=cutoff, fully_connected=fully_connected
                )
                for atoms in chunk
            ]
            for graph in graphs:
                graph.update_graph()
            batch = Batch.from_data_list(graphs).to(device)
            per_atom = call_with_elements(
                lambda b: atom_features(b, score_model, normalize=normalize),
                batch, noisers, to="indices",
            )
            idx = batch.batch
            for i in range(len(chunk)):
                results.append(per_atom[idx == i])

    return results


def _squared_distances(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise squared Euclidean distances between two sets of vectors.

    Computed in expanded form rather than via :func:`torch.cdist` so that the
    gradient stays finite when two vectors coincide — which happens routinely
    here, since duplicate structures are exactly what the repulsion is meant to
    separate.  ``cdist`` differentiates the square root and produces NaN at
    zero distance.

    Parameters
    ----------
    a : torch.Tensor
        Tensor of shape ``(n, d)``.
    b : torch.Tensor
        Tensor of shape ``(m, d)``.

    Returns
    -------
    torch.Tensor
        Squared distances of shape ``(n, m)``, clamped to be non-negative.
    """
    a2 = (a * a).sum(dim=-1, keepdim=True)  # (n, 1)
    b2 = (b * b).sum(dim=-1).unsqueeze(0)  # (1, m)
    return (a2 + b2 - 2.0 * a @ b.transpose(0, 1)).clamp(min=0.0)


class FeatureArchive:
    """Reference features of structures that have already been found.

    .. warning::

       Features are produced by the score model's backbone and are therefore
       only comparable *within one model generation*.  Whenever the score model
       is retrained — every iteration of a global-optimisation loop — the
       archive must be rebuilt with :meth:`from_structures`.  Reusing features
       computed by a previous model silently compares vectors from two
       different spaces.

    .. warning::

       Features are also only comparable when pooled over the *same* set of
       atoms.  Sampled structures built on a template carry a mask that excludes
       the template atoms from the pooling, so reference structures must be
       featurised with the matching ``n_template`` — see
       :meth:`from_structures`.

    Parameters
    ----------
    features : torch.Tensor, optional
        Pre-computed feature tensor of shape ``(n_references, n_features)``.
        When ``None``, the archive is empty.
    """

    def __init__(self, features: Optional[torch.Tensor] = None) -> None:
        """Initialise the archive from an optional feature tensor."""
        self.features = features

    def __len__(self) -> int:
        """Return the number of reference structures in the archive."""
        return 0 if self.features is None else int(self.features.shape[0])

    @classmethod
    def from_structures(
        cls,
        score_model: "ScoreModel",
        structures: Sequence["Atoms"],
        cutoff: float = 6.0,
        batch_size: int = 64,
        pool: str = "mean",
        n_template: int = 0,
        device: Optional[torch.device] = None,
        fully_connected: bool = False,
        template_mask: Optional[torch.Tensor] = None,
        noisers: Sequence["Noiser"] = (),
    ) -> "FeatureArchive":
        """Build an archive by featurising a set of ASE structures.

        Parameters
        ----------
        score_model : ScoreModel
            The score model defining the feature space.
        structures : Sequence[Atoms]
            The already-found structures to repel from.
        cutoff : float, optional
            Neighbour-list cutoff used when converting to graphs.  Should match
            the cutoff the score model was trained with.
        batch_size : int, optional
            Number of structures featurised per forward pass.
        pool : str, optional
            Pooling mode, forwarded to :func:`structure_features`.
        n_template : int, optional
            Number of leading atoms that are template atoms and must be excluded
            from the pooling, matching how sampled structures are built (the
            template comes first, and its atoms are masked).  **Getting this
            wrong silently breaks the archive**: pooling over the template as
            well averages in atoms that are identical across every structure,
            which both offsets the reference features away from the sampled
            ones and collapses the references towards each other.  ``0`` (the
            default) is correct only for template-free sampling.
        device : torch.device, optional
            Device to run on.  Defaults to the score model's device.
        fully_connected : bool, optional
            Build each reference graph with the fully-connected backbone
            topology instead of a *cutoff*-based neighbour list.  Must match
            how the sampled structures being compared against were built
            (:func:`agedi.sample` sets this from ``diffusion.fully_connected``
            automatically).  Getting it wrong is silent: both sides still
            produce a feature vector, they are just off the manifold the
            backbone was trained on.  Defaults to ``False``.
        template_mask : torch.Tensor, optional
            Boolean tensor of length *n_template*, ``True`` for the template
            atoms to exclude.  Needed when the positions or elements of some
            template atoms are generated, since those count as mobile when
            the samples are pooled.  Defaults to excluding the whole template.
        noisers : sequence of Noiser, optional
            The noisers of the diffusion model.  Required for a model with a
            ``type_map``, whose score network takes indices instead of atomic numbers.

        Returns
        -------
        FeatureArchive
            An archive holding one feature vector per input structure.

        Raises
        ------
        ValueError
            If *n_template* is negative, or if some structure has no atoms left
            once the leading *n_template* are excluded.
        """
        from torch_geometric.data import Batch

        if n_template < 0:
            raise ValueError(f"n_template must be non-negative, got {n_template}")

        if len(structures) == 0:
            return cls(None)

        if template_mask is None:
            template_mask = torch.ones(n_template, dtype=torch.bool)
        elif template_mask.shape != (n_template,):
            raise ValueError(
                f"template_mask must have shape ({n_template},), "
                f"got {tuple(template_mask.shape)}."
            )

        if template_mask.any():
            n_min = n_template + int(template_mask.all())
            too_small = [len(a) for a in structures if len(a) < n_min]
            if too_small:
                raise ValueError(
                    f"n_template={n_template} leaves no mobile atoms for "
                    f"{len(too_small)} reference structure(s) with "
                    f"{sorted(set(too_small))} atoms. Reference structures must "
                    "contain the template followed by at least one mobile atom."
                )

        if device is None:
            device = next(score_model.parameters()).device

        chunks = []
        with torch.no_grad():
            for start in range(0, len(structures), batch_size):
                graphs = [
                    AtomsGraph.from_atoms(
                        atoms, cutoff=cutoff, fully_connected=fully_connected
                    )
                    for atoms in structures[start : start + batch_size]
                ]
                for graph in graphs:
                    if n_template > 0:
                        # Build the mask outright rather than mutating whatever
                        # from_atoms happened to initialise, so the exclusion
                        # holds regardless of how the graph was constructed.
                        mask = torch.zeros(graph.x.shape[0], dtype=torch.bool)
                        mask[:n_template] = template_mask.to(mask.device)
                        graph.mask = mask
                    graph.update_graph()
                batch = Batch.from_data_list(graphs).to(device)
                chunks.append(
                    call_with_elements(
                        lambda b: structure_features(b, score_model, pool=pool),
                        batch, noisers, to="indices",
                    )
                )

        return cls(torch.cat(chunks, dim=0))

    def to(self, device: torch.device) -> "FeatureArchive":
        """Move the stored features to *device*, in place.

        Parameters
        ----------
        device : torch.device
            Target device.

        Returns
        -------
        FeatureArchive
            This archive, for chaining.
        """
        if self.features is not None:
            self.features = self.features.to(device)
        return self

    def distance_quantiles(
        self,
        quantiles: Sequence[float] = (0.01, 0.05, 0.5),
        max_references: int = 512,
        generator: Optional[torch.Generator] = None,
    ) -> Optional[torch.Tensor]:
        """Quantiles of the pairwise feature distances within the archive.

        This is the distribution ``sigma`` has to be calibrated against: it is
        the only thing that says what "too similar" means in a feature space
        that is rebuilt from scratch on every retraining.

        The archive is subsampled to *max_references* entries before the
        ``O(n**2)`` distance matrix is formed, so this stays cheap for the
        large archives a global-optimisation campaign accumulates.

        Parameters
        ----------
        quantiles : Sequence[float], optional
            Quantiles to evaluate, each in ``[0, 1]``.
        max_references : int, optional
            Cap on the number of archive entries used.  When the archive is
            larger, a random subset of this size is drawn.
        generator : torch.Generator, optional
            Generator for the subsampling, for reproducibility.

        Returns
        -------
        torch.Tensor or None
            One distance per requested quantile, or ``None`` when the archive
            holds fewer than two structures (no pair to measure).
        """
        if self.features is None or self.features.shape[0] < 2:
            return None

        features = self.features
        if features.shape[0] > max_references:
            idx = torch.randperm(
                features.shape[0], generator=generator, device=features.device
            )[:max_references]
            features = features[idx]

        n = features.shape[0]
        d2 = _squared_distances(features, features)
        # Off-diagonal entries only: the self-distances are structurally zero
        # and would swamp the low quantiles.
        off_diagonal = ~torch.eye(n, dtype=torch.bool, device=d2.device)
        distances = d2[off_diagonal].sqrt()

        q = torch.tensor(
            list(quantiles), dtype=distances.dtype, device=distances.device
        )
        return torch.quantile(distances, q)


def resolve_novelty_config(
    config: NoveltyGuidanceConfig,
    archive: Optional[FeatureArchive],
) -> NoveltyGuidanceConfig:
    """Fill in the parameters that have to be read off the archive.

    Currently that is only ``sigma``: when it is ``None`` it is set to the
    ``config.sigma_quantile`` quantile of the archive's pairwise feature
    distances, so the "too similar" radius tracks whatever feature space the
    current model generation happens to define.  A config whose ``sigma`` is
    already set is returned unchanged.

    Parameters
    ----------
    config : NoveltyGuidanceConfig
        The configuration to resolve.
    archive : FeatureArchive or None
        The archive to calibrate against.

    Returns
    -------
    NoveltyGuidanceConfig
        A copy with ``sigma`` set to a concrete value.

    Raises
    ------
    ValueError
        If ``sigma`` is ``None`` and the archive holds fewer than two
        structures, so there is no distance distribution to calibrate against.
    """
    if config.sigma is not None:
        return config

    quantile = None
    if archive is not None:
        quantile = archive.distance_quantiles((config.sigma_quantile,))

    if quantile is None:
        raise ValueError(
            "sigma=None calibrates the kernel bandwidth from the archive's "
            "pairwise feature distances, but the archive holds fewer than two "
            "structures. Pass an explicit sigma, or supply at least two "
            "reference structures."
        )

    return dataclasses.replace(config, sigma=float(quantile[0]))


def _time_factor(
    config: NoveltyGuidanceConfig, time: torch.Tensor
) -> torch.Tensor:
    """Weight of the guidance at diffusion time *time*.

    Parameters
    ----------
    config : NoveltyGuidanceConfig
        Guidance configuration; ``schedule`` selects the shape.
    time : torch.Tensor
        Diffusion time, ``1`` at the noisy end and ``~0`` at the clean end.

    Returns
    -------
    torch.Tensor
        Weight with the same shape as *time*, in ``[0, 1]``.
    """
    if config.schedule == "power":
        return time**config.zeta
    return torch.exp(
        -((time - config.t_center) ** 2) / (2.0 * config.t_width**2)
    )


def _gradient_scale(
    grad: torch.Tensor, batch: AtomsGraph, n_graphs: int
) -> torch.Tensor:
    """A robust magnitude for a batch of per-atom feature gradients.

    Per structure, the largest per-atom gradient norm — the atom that sets the
    step, since the cap is applied per structure — and then the median across
    structures, so a single near-duplicate pinned against a reference cannot
    drag the scale for the whole batch.

    Fixed template atoms are excluded: their displacement is discarded, so a
    large gradient there says nothing about how far the structure will move.

    Parameters
    ----------
    grad : torch.Tensor
        Per-atom gradient of the potential, shape ``(n_nodes, 3)``.
    batch : AtomsGraph
        The batch the gradient belongs to.
    n_graphs : int
        Number of structures in the batch.

    Returns
    -------
    torch.Tensor
        Scalar tensor: the median per-structure maximum gradient norm.
    """
    mobile = _mobile_node_weights(batch)
    if mobile is not None:
        grad = grad * mobile.unsqueeze(-1)

    magnitude = grad.norm(dim=1)
    largest = torch.zeros(
        n_graphs, dtype=magnitude.dtype, device=magnitude.device
    ).index_reduce_(0, batch.batch, magnitude, "amax", include_self=False)
    return largest.median()


class NoveltyCalibrator:
    """Chooses ``guidance`` from a target displacement, once per run.

    ``guidance`` multiplies a raw backbone gradient, so its useful magnitude is
    a property of the model's activations rather than of the problem — and it
    changes every time the score model is retrained, which in a global
    optimisation loop is every iteration.  Hand-tuning it is therefore a task
    that never stays done.  This calibrator replaces the number with a
    question that *does* transfer: how far should novelty guidance move a
    structure, in Ångström, over the whole trajectory?

    The scale is measured once, at the peak of the time window, and then held
    fixed for the rest of the run:

    .. math::

        \\eta = \\frac{\\Delta_\\mathrm{target}}
                    {\\lVert \\nabla\\Phi \\rVert_\\mathrm{typ}
                     \\; \\sum_{i \\ge i_\\mathrm{peak}} w(t_i)\\,\\mathrm{d}t}

    Measuring at the peak rather than at the first step is deliberate: at
    :math:`t \\to 1` the samples are a noise gas sitting far from every
    reference, so the gradient there is both tiny and uninformative, and
    dividing by it would produce an enormous ``guidance`` that saturates
    ``max_step_size`` for the rest of the trajectory.  Guidance is therefore
    zero on the rising edge of the window — which costs little, since that is
    exactly the region where the kernel is dead.

    Holding the scale fixed afterwards is what preserves the point of the
    un-normalised gradient: structures repelled harder than typical still move
    further, and ones that are already novel still barely move.  Only the
    overall scale is pinned, never the per-structure spread.

    One calibrator should be shared across every batch of a sampling run, so
    that all samples are driven at the same strength.

    Parameters
    ----------
    target_displacement : float
        Total displacement budget in Ångström, for a structure at typical
        repulsion.
    step_weights : torch.Tensor
        The schedule actually being run: ``dt * w(t_i)`` for every reverse
        step, in trajectory order.  Supplied by the sampling loop, so that the
        budget is spread over the discretisation in use rather than an
        idealised one.

    Attributes
    ----------
    guidance : float or None
        The calibrated value, or ``None`` until calibration happens.
    gradient_scale : float or None
        The gradient magnitude it was measured against.
    calibrated_at : int or None
        Index of the reverse step calibration happened on.
    """

    def __init__(
        self, target_displacement: float, step_weights: torch.Tensor
    ) -> None:
        """Initialise an uncalibrated calibrator for a given schedule."""
        if target_displacement <= 0.0:
            raise ValueError(
                f"target_displacement must be positive, got {target_displacement}"
            )

        weights = step_weights.detach().flatten().to(torch.float64)
        # Remaining schedule weight from each step to the end of the
        # trajectory, so the budget can be spread over whatever is left when
        # calibration actually fires.
        self._remaining = weights.flip(0).cumsum(0).flip(0)
        self._weights = weights
        self._peak = int(torch.argmax(weights).item())

        self.target_displacement = float(target_displacement)
        self.guidance: Optional[float] = None
        self.gradient_scale: Optional[float] = None
        self.calibrated_at: Optional[int] = None
        self._index = 0

    def begin_step(self, index: int) -> None:
        """Tell the calibrator which reverse step is about to run.

        Called by the sampling loop before each guidance step, so that the
        calibrator knows where it sits in the schedule without having to
        assume it is consulted exactly once per step.

        Parameters
        ----------
        index : int
            Zero-based index of the reverse-diffusion step.
        """
        self._index = index

    def guidance_for(
        self, grad: torch.Tensor, batch: AtomsGraph, n_graphs: int
    ) -> float:
        """Return the guidance scale to use for the current step.

        Returns ``0.0`` before the peak of the time window, calibrates on the
        first step at or after it, and returns the stored value from then on.

        Parameters
        ----------
        grad : torch.Tensor
            Per-atom gradient of the novelty potential for this step.
        batch : AtomsGraph
            The batch the gradient belongs to.
        n_graphs : int
            Number of structures in the batch.

        Returns
        -------
        float
            The guidance scale, ``0.0`` meaning "do not step yet".
        """
        if self.guidance is not None:
            return self.guidance

        if self._index < self._peak:
            return 0.0

        scale = float(_gradient_scale(grad, batch, n_graphs))
        remaining = float(
            self._remaining[min(self._index, self._remaining.shape[0] - 1)]
        )
        if not (scale > 0.0 and remaining > 0.0):
            # Nothing to measure yet — every sample is still far from every
            # reference.  Try again on the next step.
            return 0.0

        self.guidance = self.target_displacement / (scale * remaining)
        self.gradient_scale = scale
        self.calibrated_at = self._index
        return self.guidance


def novelty_guidance_step(
    batch: AtomsGraph,
    score_model: "ScoreModel",
    archive: Optional[FeatureArchive],
    config: NoveltyGuidanceConfig,
    dt: float = 1.0,
    calibrator: Optional[NoveltyCalibrator] = None,
    noisers: Sequence["Noiser"] = (),
    last: bool = False,
) -> AtomsGraph:
    """Apply one feature-space repulsion step.

    The gradient is scaled by ``config.guidance``, by the time-window weight
    (:func:`_time_factor`) and by *dt*, then capped at ``config.max_step_size``.
    Scaling by *dt* is what makes ``guidance`` a property of the trajectory
    rather than of its discretisation: without it the accumulated bias grows
    linearly with the number of reverse steps, and a value tuned at 200 steps
    is 2.5x too strong at 500.

    Within a structure the raw gradient is used unnormalised — the magnitude of
    :math:`\\nabla\\Phi` decays with the Gaussian tail as a structure moves away
    from the reference set, which is exactly the desired behaviour: a sample
    that is already novel should be left alone.  The cap is applied as one
    rescaling per structure, so it bounds the step without rotating it; per-atom
    clipping would shear the structure, since the pooled-feature gradient is
    typically concentrated on a handful of atoms.

    With ``config.normalize_density`` the per-structure repulsion is divided by
    its own kernel sum, clamped below at ``1.0``.  This keeps the force from
    growing with the density of the archive — otherwise the same ``guidance``
    silently gets more aggressive every iteration of a global-optimisation
    campaign — while leaving structures far from everything untouched, since
    their kernel sum is far below the clamp.

    One consequence worth knowing: for two *exactly* identical structures the
    gradient is exactly zero — coincident features sit at an unstable
    equilibrium of the potential.  This is harmless in practice because the
    stochastic reverse trajectory never produces exact duplicates, but it does
    mean the repulsion cannot separate a perfectly degenerate pair on its own.

    Fixed template atoms need no special handling: assigning to ``batch.pos``
    re-imposes the position mask, so masked atoms cannot move.

    Parameters
    ----------
    batch : AtomsGraph
        A batch of structures at the current time step.
    score_model : ScoreModel
        The score model whose backbone defines the feature space.
    archive : FeatureArchive or None
        Features of already-found structures to repel from.  May be ``None``
        or empty, in which case only the in-batch term contributes.
    config : NoveltyGuidanceConfig
        Guidance configuration.  ``config.sigma`` must be resolved to a
        concrete value first — see :func:`resolve_novelty_config`.
    dt : float, optional
        Length of the current reverse-diffusion step in diffusion time.
        Defaults to ``1.0``, which reproduces the unscaled behaviour for
        callers driving the step by hand.
    calibrator : NoveltyCalibrator, optional
        Required when ``config.guidance`` is ``None``: supplies the scale,
        measuring it once at the peak of the time window.  Ignored when
        ``config.guidance`` is a number.
    noisers : sequence of Noiser, optional
        The noisers of the diffusion model, needed if *last* is set.
    last : bool, optional
        Whether the last reverse step was taken, after which *batch* has atomic numbers
        instead of the indices of the ``type_map``.

    Returns
    -------
    AtomsGraph
        The batch with updated positions.  The caller is responsible for
        wrapping positions and rebuilding the neighbour list.

    Raises
    ------
    ValueError
        If ``config.sigma`` is still ``None``, or if ``config.guidance`` is
        ``None`` and no *calibrator* was given.
    RuntimeError
        If the feature gradient is non-finite — which means the backbone has
        already diverged, and stepping on it would only hide where.
    """
    if config.guidance is not None and config.guidance == 0.0:
        return batch

    if config.guidance is None and calibrator is None:
        raise ValueError(
            "config.guidance is None, which asks for automatic calibration, "
            "but no NoveltyCalibrator was given. Pass one, or set an explicit "
            "guidance scale."
        )

    n_graphs = int(batch.batch_size)
    reference = archive.features if archive is not None else None
    has_archive = reference is not None and reference.shape[0] > 0
    has_batch_term = config.include_batch and n_graphs > 1

    # With a single structure and no archive there is nothing to repel from.
    if not has_archive and not has_batch_term:
        return batch

    if config.sigma is None:
        raise ValueError(
            "config.sigma is None. Call "
            "agedi.diffusion.novelty.resolve_novelty_config(config, archive) to "
            "calibrate it against the archive before stepping."
        )

    with torch.enable_grad():
        pos = batch.pos.detach().clone().requires_grad_(True)
        features = call_with_elements(
            lambda b: structure_features(b, score_model, positions=pos, pool=config.pool),
            batch, noisers if last else (), to="indices",
        )

        inv = -1.0 / (2.0 * config.sigma**2)
        kernels = []

        if has_batch_term:
            d2 = _squared_distances(features, features)
            # Drop the self-pair.  Its gradient is identically zero, but
            # leaving it in would add a constant 1.0 per structure for no
            # reason.
            self_pairs = torch.eye(n_graphs, dtype=torch.bool, device=d2.device)
            in_batch = (d2 * inv).exp().masked_fill(self_pairs, 0.0)
            # Halve it: the double sum over the batch visits every pair twice,
            # once from each end, whereas an archive pair is counted once.
            # Without this an in-batch neighbour repels twice as hard as an
            # archive entry at the same distance, and the two terms cannot be
            # balanced against each other.
            kernels.append(in_batch * (0.5 * config.batch_weight))

        if has_archive:
            reference = reference.to(features.device)
            kernels.append((_squared_distances(features, reference) * inv).exp())

        per_structure = torch.cat(kernels, dim=1).sum(dim=1)  # (n_graphs,)

        if config.normalize_density:
            # Detached: this rescales each structure's contribution, it must
            # not change the shape of the potential being differentiated.
            per_structure = per_structure / per_structure.detach().clamp(min=1.0)

        potential = per_structure.sum()
        (grad,) = torch.autograd.grad(potential, pos)

    with torch.no_grad():
        if not grad.isfinite().all():
            raise RuntimeError(
                "Non-finite gradient from the novelty guidance potential. "
                "This means the score model backbone produced NaN or Inf for "
                "the current positions — commonly because two atoms have been "
                "driven onto each other, making the interatomic unit vectors "
                "0/0.\n"
                "Common causes:\n"
                "  • novelty guidance / max_step_size is too large, and the\n"
                "    repulsion collapsed a structure faster than the score\n"
                "    model could heal it.\n"
                "  • The trajectory had already diverged before this step\n"
                "    (check corrector_step_size and ff_guidance)."
            )

        guidance = config.guidance
        if guidance is None:
            guidance = calibrator.guidance_for(grad, batch, n_graphs)
            if guidance == 0.0:
                # Still on the rising edge of the window, or nothing near
                # enough to measure a scale against.
                return batch

        # Descend the potential: away from the nearest reference structure.
        time_factor = _time_factor(config, batch.time)
        step = -guidance * dt * time_factor * grad

        # Zero the step on fixed atoms before capping.  Assigning to batch.pos
        # would discard it anyway, but a fixed atom still carries a gradient —
        # it shapes its mobile neighbours' representations through message
        # passing — and leaving it in would inflate the per-structure maximum
        # and shrink the step of the atoms that actually move.
        if batch.has_mask("pos"):
            mobile = (~batch.get_mask("pos")).to(step.dtype)
            step = step * mobile.unsqueeze(-1)

        # Cap the step with one factor per structure, so the direction of the
        # displacement field is preserved and only its magnitude is bounded.
        idx = batch.batch
        step_magnitude = step.norm(dim=1)
        largest = torch.zeros(
            n_graphs, dtype=step_magnitude.dtype, device=step_magnitude.device
        ).index_reduce_(0, idx, step_magnitude, "amax", include_self=False)
        scaling_factor = (
            config.max_step_size / largest.clamp(min=1e-12)
        ).clamp(max=1.0)
        step = step * scaling_factor[idx].unsqueeze(-1)

        new_pos = batch.pos + step

        if getattr(batch, "confinement", None) is not None:
            z_min = batch.confinement[:, 0].unsqueeze(1)  # [B, 1]
            z_max = batch.confinement[:, 1].unsqueeze(1)  # [B, 1]

            batch_indices = batch.batch

            z_min_per_atom = z_min[batch_indices].squeeze()  # [N]
            z_max_per_atom = z_max[batch_indices].squeeze()  # [N]

            new_pos[:, 2] = torch.clamp(
                new_pos[:, 2], min=z_min_per_atom, max=z_max_per_atom
            )

        batch.pos = new_pos

    return batch
