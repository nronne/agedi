import pytest
import torch
from ase.build import bulk, fcc111
from torch_geometric.data import Batch

from agedi.api._registry import _build_score_components
from agedi.data import AtomsGraph
from agedi.models import ScoreModel
from agedi.models.conditionings import TimeConditioning
from agedi.models.cspnet.cspnet import all_pairs

NAME = "CSPNet"


def make_model(name, n_rbf=8):
    torch.manual_seed(0)
    conditioning = TimeConditioning()
    translator, representation, heads = _build_score_components(
        name, 5.0, ("CellPositions", "Types"), 16, 2, 16 + conditioning.output_dim, n_rbf
    )
    model = ScoreModel(translator, representation, [conditioning], heads).double()
    # The types head starts at zero, which would make its tests vacuous.
    torch.nn.init.normal_(model.heads[1].net.weight)
    return model


def structures():
    slab = fcc111("Au", (2, 2, 2), vacuum=5)
    slab.set_pbc(True)
    slab.numbers[:3] = 29
    crystal = bulk("Cu", "fcc", a=3.6, cubic=True)
    # One atom per cell: its neighbours are all images of itself.
    single = bulk("Al", "bcc", a=3.6)
    for seed, atoms in enumerate((slab, crystal, single)):
        atoms.rattle(0.1, seed=seed)
    return [slab, crystal, single]


def run(model, atoms_list, time=0.3):
    graphs = [AtomsGraph.from_atoms(a, 5.0, torch.double) for a in atoms_list]
    batch = Batch.from_data_list(graphs)
    batch.time = torch.full((batch.num_nodes, 1), time, dtype=torch.double)
    out = model(batch)
    return out.pos_score.detach(), out.x_score.detach()


def rotation():
    q, r = torch.linalg.qr(torch.randn(3, 3, dtype=torch.double))
    q = q * torch.sign(torch.diagonal(r))
    return q if torch.det(q) > 0 else -q


@pytest.fixture
def model():
    return make_model(NAME)


def test_rotating_atoms_and_cell_rotates_the_score(model):
    q = rotation()
    rotated = structures()
    for a in rotated:
        a.set_cell(a.cell.array @ q.numpy(), scale_atoms=True)

    pos, x = run(model, structures())
    pos_rotated, x_rotated = run(model, rotated)
    assert pos.abs().max() > 1e-3
    torch.testing.assert_close(pos_rotated, pos @ q, atol=1e-8, rtol=1e-6)
    torch.testing.assert_close(x_rotated, x, atol=1e-8, rtol=1e-6)


def test_score_is_invariant_to_translation_and_wrapping(model):
    moved = structures()
    for a in moved:
        a.positions += [0.7, -1.3, 2.1]
        a.positions[0] += a.cell.array[0] - 2 * a.cell.array[1]

    for expected, actual in zip(run(model, structures()), run(model, moved)):
        torch.testing.assert_close(actual, expected, atol=1e-8, rtol=1e-6)


def test_score_follows_atom_permutation(model):
    slab = structures()[0]
    order = torch.randperm(len(slab))
    for expected, actual in zip(run(model, [slab]), run(model, [slab[order.numpy()]])):
        torch.testing.assert_close(actual, expected[order], atol=1e-8, rtol=1e-6)


def test_structures_in_a_batch_are_independent(model):
    together = run(model, structures())
    slab, *others = structures()
    alone = run(model, [slab]), run(model, others)
    for i in range(2):
        torch.testing.assert_close(
            together[i], torch.cat([s[i] for s in alone]), atol=1e-8, rtol=1e-6
        )


def test_score_depends_on_time(model):
    early, late = run(model, structures(), 0.1), run(model, structures(), 0.9)
    assert not torch.allclose(early[0], late[0])


def test_every_parameter_is_trained(model):
    batch = Batch.from_data_list(
        [AtomsGraph.from_atoms(a, 5.0, torch.double) for a in structures()]
    )
    batch.time = torch.full((batch.num_nodes, 1), 0.3, dtype=torch.double)
    out = model(batch)
    (out.pos_score.square().sum() + out.x_score.square().sum()).backward()
    unused = [n for n, p in model.named_parameters() if p.grad is None or not p.grad.any()]
    assert unused == []


def test_model_is_rebuilt_from_hparams(model):
    from hydra.utils import instantiate

    rebuilt = instantiate(model.get_hparams(), _convert_="all").double()
    rebuilt.load_state_dict(model.state_dict())
    for expected, actual in zip(run(model, structures()), run(rebuilt, structures())):
        torch.testing.assert_close(actual, expected)


def test_backbone_is_differentiable_in_positions(model):
    batch = Batch.from_data_list(
        [AtomsGraph.from_atoms(a, 5.0, torch.double) for a in structures()[:2]]
    )
    pos = batch.pos.clone().requires_grad_()
    out = model.representation(model.translator.translate_input(batch, positions=pos))
    (grad,) = torch.autograd.grad(out["scalar_representation"].square().sum(), pos)
    assert grad.isfinite().all() and grad.abs().max() > 0


def test_positions_score_is_linear_in_the_lattice_vectors(model):
    batch = Batch.from_data_list([AtomsGraph.from_atoms(structures()[0], 5.0, torch.double)])
    batch.time = torch.full((batch.num_nodes, 1), 0.3, dtype=torch.double)
    score = model(batch).pos_score

    weight = model.heads[0].net.weight
    fractional = batch.representation.scalar.squeeze(2) @ weight.T
    cell = batch.cell.reshape(3, 3)
    expected = fractional @ cell / torch.linalg.det(cell).abs() ** (1 / 3)
    torch.testing.assert_close(score, expected)


def test_unknown_head_is_rejected():
    with pytest.raises(ValueError, match="no score head"):
        _build_score_components(NAME, 5.0, ("nope",), 16, 1, 18, 8)


def test_all_pairs_match_brute_force():
    i, j = all_pairs(torch.tensor([2, 1, 3]))
    expected = [(a, b) for g in ([0, 1], [2], [3, 4, 5]) for a in g for b in g]
    assert list(zip(i.tolist(), j.tolist())) == expected


def test_missing_cell_is_rejected(model):
    from ase.build import molecule

    with pytest.raises(ValueError, match="non-zero volume"):
        run(model, [molecule("H2O")])


def test_force_head_is_rejected():
    from agedi.api import create_diffusion

    with pytest.raises(ValueError, match="conservative_forces"):
        create_diffusion(model="CSPNet", force_field=True, device="cpu")
