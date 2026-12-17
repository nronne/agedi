References and citation
=======================

Primary publications
--------------------

1. N. Rønne, A. Aspuru-Guzik, and B. Hammer,
   *Accelerated atomistic diffusion model for realistic catalytic surface structure generation*,
   **Physical Review B** **110**, 235427 (2024).
   DOI: https://doi.org/10.1103/PhysRevB.110.235427

2. AGeDi preprint:
   https://arxiv.org/abs/2507.18314

How this documentation maps to the papers
------------------------------------------

- Surface-template workflows and confinement usage correspond to the PRB methodology.
- The implementation details in this repository provide the software realization of
  the diffusion framework described in the paper and the AGeDi preprint.

Methods and models from other work
----------------------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - In AGeDi
     - Original work
   * - Generation of the cell, ancestral sampler with Langevin corrector, MatterGen weights
     - Zeni et al., *Nature* 2025, https://arxiv.org/abs/2312.03687
   * - GemNet backbone
     - Gasteiger et al., NeurIPS 2021, https://arxiv.org/abs/2106.08903
   * - CSPNet backbone
     - Jiao et al., NeurIPS 2023, https://arxiv.org/abs/2309.04475
   * - MACE backbone
     - Batatia et al., NeurIPS 2022, https://arxiv.org/abs/2206.07697
   * - UMA backbone
     - Wood et al., 2025, https://arxiv.org/abs/2506.23971
   * - Novelty guidance
     - Corso et al., ICLR 2024, https://arxiv.org/abs/2310.13102
   * - Resampling in inpainting
     - Lugmayr et al., 2022, https://arxiv.org/abs/2201.09865

Suggested citation
------------------

If you use AGeDi in academic work, cite both the PRB paper and the AGeDi preprint, and the
original work behind the backbone, weights or method you use.  The licence of the UMA
weights requires an acknowledgement of their use.
