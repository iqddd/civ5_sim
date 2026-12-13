import torch

from civ5rl.core.model import Policy
from civ5rl.core.variants import PolicyVariant
from civ5rl.engine.analysis import clash_preference as learner
from civ5rl.protocols.comparison import clash_preference as protocol


def test_preference_gradient_uses_the_magnitude_and_winning_order():
    d = torch.tensor([-0.5, -0.5, -0.5, -0.5])
    corrected = d.clone().requires_grad_()
    targets = torch.tensor([1.0, 0.25, -1.0, 0.0])
    learner.loss(d, corrected, targets).sum().backward()
    strong, weak, opposite, tie = corrected.grad
    assert strong < weak < 0 < opposite
    torch.testing.assert_close(strong, 4 * weak)
    torch.testing.assert_close(tie, torch.tensor(0.0))


def test_initial_ties_and_fit_resume_preserve_choices(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    model = Policy(PolicyVariant.CURRENT_VISIBILITY).eval()
    head = learner.PreferenceHead(model).eval()
    rows = []
    for action_count in (5, 2, 4):
        views = torch.randn((2, action_count, 128))
        features = learner.make_features(head, tuple(views), (0, 1), 0.0, "cpu")
        outcomes = [["D", "L", "D", "W"], ["W", "W", "D", "D"]]
        rows.append(dict(features=features, target=protocol.target(outcomes), outcomes=outcomes))
    copies = dict.fromkeys(protocol.COPIES, head)
    epoch_zero = dict.fromkeys(protocol.COPIES, 0)
    assert learner.scores(copies, epoch_zero, rows, "cpu") == dict.fromkeys(protocol.COPIES, [0.0] * len(rows))
    complete = tmp_path / "complete"
    resume = tmp_path / "resume"
    expected = learner.fit(complete, model, rows, rows, "fixture", "cpu", epochs=(0, 1, 2))
    learner.fit(resume, model, rows, rows, "fixture", "cpu", epochs=(0, 1))
    actual = learner.fit(resume, model, rows, rows, "fixture", "cpu", epochs=(0, 1, 2))
    assert actual["epochs"] == expected["epochs"]
    for got, want in zip(actual["history"], expected["history"], strict=True):
        assert got["validation"] == want["validation"]
    weights = [torch.load(learner.epoch_path(path, 2), weights_only=True) for path in (complete, resume)]
    for arm in protocol.COPIES:
        for key in weights[0][arm]:
            assert torch.equal(weights[0][arm][key], weights[1][arm][key])


def test_battles_without_a_fork_stay_in_the_world_denominator():
    rows = []
    sizes = 32
    for i in range(2 * sizes):
        arm_choices = dict.fromkeys(protocol.ARMS, 0)
        original = dict.fromkeys(protocol.ARMS, "D")
        evaluation = None
        if i == 0:
            arm_choices["carry"] = 1
            original["carry"] = "W"
            evaluation = {arm: ["W" if rank else "D"] * 8 for arm, rank in arm_choices.items()}
        rows.append(dict(case_hash=str(i), world=i // sizes, placement=protocol.PLACEMENTS[i % 2],
                         choices=arm_choices, original=original, evaluation=evaluation))
    summary = protocol.summarize(rows, [0, 1])["all"]
    effects = summary["estimates"]
    assert len(effects["eval"]) == 10
    assert summary["without_site"] == 63
    assert effects["eval"]["carry-r50"]["delta_pp"] == [100 / 64, -100 / 64, 0]
    assert effects["eval"]["carry-r50"]["transitions"][1] == [8, 0, 0]
    assert effects["original"]["carry-r50"]["transitions"][1] == [1, 63, 0]
    assert effects["conditional"]["carry-r50"]["delta_pp"] == [100, -100, 0]


def test_select_damage_stream_cannot_reuse_label_or_original_rolls():
    streams = protocol.seeds("battle", 42, original_seed=200, boundary_rng=700)
    values = [value for phase in streams.values() for value in phase]
    assert len(values) == len(set(values)) == sum(protocol.PHASE_REPEATS.values())
    assert {0, 200, 700}.isdisjoint(values)
    assert protocol.search_rank([["W", "L"], ["W", "D"]]) == 0
    assert protocol.search_rank([["D", "L"], ["W", "D"]]) == 1
