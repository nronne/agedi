"""Abstract base class for reverse-diffusion samplers."""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Callable, ClassVar, Dict, Iterable, List

import torch

from agedi.diffusion.guidance import call_with_elements

if TYPE_CHECKING:
    from agedi.data import AtomsGraph
    from agedi.diffusion.noisers import Noiser


def decode_frame(frame: List["AtomsGraph"], noisers: Iterable["Noiser"]) -> None:
    """Convert the structures of an unfinished frame to output form, in place."""
    for noiser in noisers:
        for graph in frame:
            noiser.decode_frame(graph)


class Sampler(abc.ABC):
    """Abstract base class for reverse-diffusion samplers.

    A sampler encapsulates one complete reverse-diffusion outer step, from
    time ``t`` to ``t - dt``.  It may call the score model (and optionally
    the force-field model) any number of times within that outer step —
    enabling predictor-corrector schemes, second-order methods, and
    deterministic ODE integration.

    The outer loop in :meth:`~agedi.diffusion.Diffusion._sample_batch` sets
    ``batch.time`` before each call to :meth:`step` and handles trajectory
    saving, force-field guidance, and post-diffusion relaxation.  The sampler
    is responsible only for the diffusion update itself.

    Parameters
    ----------
    score_fn : callable
        A function ``score_fn(batch) -> batch`` that runs the score model and
        stores per-key scores in ``batch.{key}_score``.
    noisers : list of Noiser
        The noisers attached to the diffusion model, in forward order.  The
        sampler iterates them in reverse when denoising.

    Registry
    --------
    Use :meth:`register` to make a sampler accessible by string name so that
    it can be selected via ``Diffusion.sample(sampler="name")``.

    Built-in aliases (populated in ``samplers/__init__.py``):

    * ``"em"``       — :class:`~agedi.diffusion.samplers.EulerMaruyamaSampler`
    * ``"ancestral"`` — :class:`~agedi.diffusion.samplers.AncestralSampler`
    * ``"pc"``       — :class:`~agedi.diffusion.samplers.PredictorCorrectorSampler`
    * ``"heun"``     — :class:`~agedi.diffusion.samplers.HeunSampler`
    * ``"ddim"``     — :class:`~agedi.diffusion.samplers.ProbabilityFlowODESampler`
    * ``"heun_ode"`` — :class:`~agedi.diffusion.samplers.HeunODESampler`
    * ``"ffpc"``     — :class:`~agedi.diffusion.samplers.ForcefieldCorrectorSampler`
    """

    _registry: ClassVar[Dict[str, Callable[..., "Sampler"]]] = {}

    #: Set to ``True`` in subclasses that call a force-field model internally
    #: (e.g. :class:`~agedi.diffusion.samplers.ForcefieldCorrectorSampler`).
    #: ``_sample_batch`` uses this flag to initialise the L-BFGS step sizer.
    uses_force_field: ClassVar[bool] = False

    def __init__(
        self,
        score_fn: Callable[["AtomsGraph"], "AtomsGraph"],
        noisers: List["Noiser"],
    ) -> None:
        self.score_fn = score_fn
        self.noisers = noisers
        #: Set by ``_sample_batch`` from ``sample(save_corrector_frames=...)``.
        #: When ``True``, samplers with sub-steps capture each intermediate
        #: state via :meth:`_capture_frame`.
        self.save_corrector_frames = False
        #: Intermediate frames produced during the most recent :meth:`step`,
        #: consumed by ``_sample_batch`` to extend the saved trajectory.
        self._pending_frames: List = []
        #: Whether the last entry of :attr:`_pending_frames` is the state that
        #: :meth:`step` returned.  ``_sample_batch`` uses this to decide whether
        #: the final structure still needs appending after the loop ends.
        self._pending_includes_final: bool = False

    def _corrector_score(
        self, batch: "AtomsGraph", last: bool
    ) -> "tuple[AtomsGraph, List[Noiser]]":
        """Evaluate the score for a corrector that runs after the predictor.

        The last predictor step settles the elements and converts them to atomic
        numbers.  The score model expects the indices of the ``type_map``, so it gets
        those for the duration of the call, and the elements are not corrected any more.

        Returns the batch and the noisers to correct, in reverse order.
        """
        noisers = self.noisers[::-1]
        if not last:
            return self.score_fn(batch), noisers
        batch = call_with_elements(self.score_fn, batch, noisers, to="indices")
        return batch, [n for n in noisers if not hasattr(n, "encode_types")]

    def _reset_pending(self) -> None:
        """Clear frame-capture state.  Call at the top of every :meth:`step`."""
        self._pending_frames.clear()
        self._pending_includes_final = False

    def _capture_frame(self, batch: "AtomsGraph", last: bool = False) -> None:
        """Record an intermediate sub-step state when capture is enabled.

        Frames are only recorded when :attr:`save_corrector_frames` is
        ``True``; capture multiplies trajectory length by the number of
        sub-steps per outer step.

        Callers must not capture the state that :meth:`step` returns — the
        outer loop already records it at the start of the next iteration, so
        capturing it here would duplicate a frame per step.

        *last* must be ``True`` if the noisers have already performed their
        final denoising step, which leaves the batch in its output form.
        Earlier states are converted with
        :meth:`~agedi.diffusion.noisers.Noiser.decode_frame`.
        """
        if self.save_corrector_frames:
            frame = batch.to_data_list()
            if not last:
                decode_frame(frame, self.noisers)
            self._pending_frames.append(frame)

    @classmethod
    def register(cls, name: str, factory: Callable[..., "Sampler"]) -> None:
        """Register a sampler factory under a string alias.

        The factory is called with ``score_fn`` and ``noisers`` as keyword
        arguments and may accept additional sampler-specific keyword arguments
        (e.g. ``corrector_steps``).

        Parameters
        ----------
        name : str
            Alias used to look up this sampler, e.g. ``"heun"``.
        factory : callable
            ``factory(score_fn, noisers, **kwargs) -> Sampler``.

        Examples
        --------
        Register a custom sampler so it can be selected by name::

            from agedi.diffusion.samplers import Sampler

            class MySampler(Sampler):
                ...

            Sampler.register("my_sampler",
                lambda score_fn, noisers, **kw: MySampler(score_fn, noisers))
        """
        cls._registry[name] = factory

    @staticmethod
    def _check_finite(batch: "AtomsGraph", stage: str) -> None:
        """Raise ``RuntimeError`` if any atom positions are non-finite.

        Call this immediately before every ``batch.update_graph()`` call.
        The neighbour-list C/CUDA kernel does not validate its inputs; passing
        NaN or infinite positions crashes the process with no Python traceback.

        Parameters
        ----------
        batch : AtomsGraph
            Batch whose ``pos`` tensor will be inspected.
        stage : str
            Short description of where the check is called, included in the
            error message to help locate the divergence.
        """
        if not batch.pos.isfinite().all():
            raise RuntimeError(
                f"Non-finite atom positions detected after {stage}. "
                "Aborting before the neighbour-list kernel crashes silently.\n"
                "Common causes:\n"
                "  • corrector_step_size is too large — stability requires\n"
                "    corrector_step_size < 2·var(t) at every step; var(t) → 0\n"
                "    at the end of the trajectory, so the threshold is very small.\n"
                "    Try the default 1e-3 or smaller.\n"
                "  • The score model returned NaN (check model weights / inputs).\n"
                "  • corrector_scale for the force-field corrector is too large."
            )

    @abc.abstractmethod
    def step(
        self,
        batch: "AtomsGraph",
        dt: torch.Tensor,
        last: bool,
    ) -> "AtomsGraph":
        """Perform one complete reverse-diffusion step from ``t`` to ``t - dt``.

        ``batch.time`` is set to the current time ``t`` by ``_sample_batch``
        before this method is called.  The implementation must return a batch
        with a valid neighbour list — i.e. it must call
        ``batch.wrap_positions()`` and ``batch.update_graph()`` (or equivalent)
        before returning.

        Parameters
        ----------
        batch : AtomsGraph
            Current state of the batch.  ``batch.time`` is the current time.
        dt : torch.Tensor
            Positive step size: ``dt = t_i - t_{i+1}``.
        last : bool
            Whether this is the final reverse-diffusion step.  When ``True``,
            stochastic samplers suppress the noise term so the final sample is
            deterministic (matches the convention in the underlying noisers).

        Returns
        -------
        AtomsGraph
            Updated batch with a valid neighbour list.
        """
