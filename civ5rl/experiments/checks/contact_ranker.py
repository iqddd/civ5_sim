"""Small checks for contact eligibility, masking, and the learned comparison."""

import json
from types import SimpleNamespace

import numpy as np
import torch

from civ5rl.core.schema import TILE, TILE_DIM
from civ5rl.engine.comparison.contact_ranker import ContactRanker, candidates, choose_slot
from civ5rl.engine.comparison.contact_ranker_inference import RankerEvaluationExecutor
from civ5rl.experiments.comparison.contact.ranker_fit import dataset, subset
from civ5rl.experiments.comparison.contact.ranker_worker import evaluate_match
from civ5rl.protocols.comparison.contact_ranker import compare, contact_kind


def check(out, parent, runtime):
    obs = SimpleNamespace(cells=np.zeros((1, TILE_DIM)), sources=[0, 0])
    assert contact_kind(obs) is None
    obs.cells[:, TILE["enemy_type"]] = 1
    assert contact_kind(obs) == "visible"
    obs.cells[:, TILE["enemy_type"]] = 0
    obs.cells[:, TILE["contact_count"]] = 1
    assert contact_kind(obs) == "remembered"
    obs.sources.pop()
    assert contact_kind(obs) is None
    for count in (2, 3, 4):
        legal = torch.ones(1, count, dtype=torch.bool)
        zeros = torch.zeros(1, count, dtype=torch.long)
        ranks, inputs = candidates(
            dict(action_mask=legal, sources=zeros, targets=zeros),
            torch.zeros_like(zeros, dtype=torch.float32),
            torch.zeros(1, count, 128),
        )
        assert ranks[0, :count].tolist() == list(range(count))
        assert inputs["candidate_mask"][0].tolist() == ([True] * count + [False] * (4 - count))
    confidence = torch.tensor([[[0.4, 0.3, 0.3], [0.5, 0.1, 0.4], [0.5, 0.3, 0.2], [1.0, 0.0, 0.0]]])
    assert choose_slot(confidence, torch.tensor([[1, 1, 1, 0]], dtype=torch.bool), 0.05).item() == 2

    records, batch, _ = dataset(out, "training")
    batch = subset(batch, torch.tensor([0], device="cuda"), True)
    head = ContactRanker(True).cuda()
    head.unit_attention.enable_compact_geometry(True)
    keys = batch["unit_indices"][0].tolist()
    target = next(i for i in range(int(batch["cell_mask"].sum())) if i not in keys)
    batch["targets"][0, 0] = target
    seen = []
    hook = head.unit_attention.register_forward_pre_hook(lambda _, args: seen.append(args[-1].detach()))
    logits = head(batch)
    hook.remove()
    assert seen[0][0, -1].item() == target
    assert torch.equal(logits, torch.zeros_like(logits))
    assert choose_slot(logits.softmax(-1), batch["candidate_mask"], 0.0).item() == 0
    assert torch.count_nonzero(head.attention.out_proj.weight)
    assert torch.count_nonzero(head.target.weight)
    optimizer = torch.optim.SGD(head.parameters(), lr=1e-3)
    (-logits.log_softmax(-1)[0, 0, 0]).backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    (-head(batch).log_softmax(-1)[0, 0, 2]).backward()
    assert torch.count_nonzero(head.attention.q_proj.weight.grad)
    assert torch.count_nonzero(head.target.weight.grad)

    worlds = np.array([[0.8, 0.6, 0.1, 0.1, 0.1], [0.8, 0.1, 0.7, 0.1, 0.1]])
    result = compare(worlds, bootstrap=True)
    assert np.allclose(result["ci95"], [0.1, 0.4])
    assert json.loads(json.dumps(result))["passed"] is True

    tasks = [
        ({**records[i]["case"], "case_id": i, "opponent": opponent}, str(parent))
        for i, opponent in enumerate(("cp", "cpv2"))
    ]
    with RankerEvaluationExecutor(parent, runtime) as executor:
        baseline = {r["case_id"]: r for r in executor.run(evaluate_match, tasks)}
    for spatial in (False, True):
        fresh = ContactRanker(spatial).cuda().eval()
        if spatial:
            fresh.unit_attention.enable_compact_geometry(True)
        with RankerEvaluationExecutor(parent, runtime, head=fresh) as executor:
            for row in executor.run(evaluate_match, tasks):
                assert row["replacements"] == 0
                assert row["command_hash"] == baseline[row["case_id"]]["command_hash"]
