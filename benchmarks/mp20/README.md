# MP-20 benchmark

Validates the implementation of joint diffusion over cell, positions and
elements. It is a check against MatterGen and DiffCSP, not a performance claim.

**Status: not run yet.** It needs a GPU. No results should be quoted until
`results/` holds the output of a full run.

## Run

```bash
uv run --no-project --with pymatgen --with ase python prepare.py train.csv \
    --out data/train.extxyz
agedi train train.yaml
python generate.py logs/... --out results/seed0 --seed 0
```

`train.csv` is the `mp_20` training split of CDVAE (Xie et al., 2022), the split
used by DiffCSP and MatterGen: https://github.com/txie-93/cdvae/tree/main/data/mp_20

Only the official training split is used. AGeDi takes its own validation part
from it at random; the official validation and test splits stay untouched.

`generate.py` writes 10,000 CIF files in five subsets, so that every metric can
be reported with its spread, and `run.json` with the seed, wall-clock time, peak
memory and number of failed structures.

## Evaluate

[LeMat-GenBench](https://github.com/LeMaterial/lemat-genbench), in its own
environment, once per subset:

```bash
uv run scripts/run_benchmarks.py --cifs results/seed0/subset_0 \
    --config comprehensive_multi_mlip_hull --name agedi_mp20_0
```

Checked 2026-12-16: the project is maintained (latest commit 2026-11-20,
`2a708c8a`). Two things to know before using it:

- Stability and distribution metrics use the UMA model, which requires a
  Hugging Face login and an approved access request.
- Its README says that published stability, S.U.N. and M.S.U.N. numbers are
  being recomputed after a fix. Re-evaluate the MatterGen and DiffCSP samples
  with the same commit instead of quoting the leaderboard.

Report validity, M.S.U.N., distribution metrics and efficiency as mean and
standard deviation over the subsets. Do not lead with match rate: it measures
structure prediction, not generation.
