import numpy as np

from civ5rl.engine.analysis.scouting_value import fit_readers, log_probabilities
from civ5rl.protocols.analysis.scouting_value import ContactClock, branch_summary, folds, replay_summary


def test_last_contact_survives_skipped_and_empty_half_turns():
    clock = ContactClock()
    assert clock.own_frame(None, (0, 0), free=False) is None
    assert clock.own_frame((2, 0), (0, 0), free=True) is None
    for i in range(1, 4):
        clock.opponent_command(False)
        clock.opponent_command(True)
        assert clock.own_frame(None, (0, 0), free=i == 3) == ((0, 3) if i == 3 else None)
    clock.own_frame((-2, 0), (0, 0), free=True)
    clock.opponent_command(True)
    assert clock.own_frame(None, (0, 0), free=True) == (3, 1)


def test_replay_ce_uses_paired_equal_battle_weights_and_benefit_sign():
    def row(age, a, b):
        probs = [[a, *([((1 - a) / 5)] * 5)], [b, *([((1 - b) / 5)] * 5)]]
        return dict(age=age, sector=0, log_probabilities=np.log(probs).tolist())

    forward = dict(world=1, positions=[row(3, 0.2, 0.6)] * 10)
    reverse = dict(world=2, positions=[row(2, 0.8, 0.4)])
    result = replay_summary([forward, reverse, dict(world=3, positions=[])])
    assert np.isclose(result["all"]["delta"]["ce_nats"], (np.log(3) + np.log(0.5)) / 2)
    assert np.isclose(result["3–4"]["delta"]["ce_nats"], np.log(3))
    assert result["5+"]["status"] == "empty"


def test_same_first_order_in_both_histories_has_zero_memory_contrast():
    plan = dict(actor_index=1, predicted_flanks=[0, 0], seed_list=[1])
    branches = [dict(flank=f, seed=1, order=i, outcome="W" if i == 0 else "L")
                for f in (0, 1) for i in (0, 1)]
    result = branch_summary([plan], [dict(branches=branches)])["contrasts"]
    assert result["observed_history_minus_random_history"]["delta_pp"] == 0
    assert result["read_minus_free"]["delta_pp"] == 100
    assert result["read_minus_free"]["gains"] == 2


def test_linear_reader_can_use_history_when_current_frame_is_constant():
    worlds = range(16)
    games = []
    for world in worlds:
        x = np.zeros((2, 512), dtype=np.float32)
        x[:, 256] = [-1, 1]
        games.append((dict(world=world, positions=[dict(sector=0), dict(sector=1)]), x))
    model, score = fit_readers(games, folds(worlds))
    assert set(score) == {"frame", "history"}
    x = games[0][1]
    without = log_probabilities(model["frame"], x, False)
    with_history = log_probabilities(model["history"], x, True)
    assert with_history.argmax(axis=1).tolist() == [0, 1]
    assert np.all(with_history[(0, 1), (0, 1)] > without[(0, 1), (0, 1)])
