"""Validation-selected frozen-feature regressors for replicated M6 outcomes."""

from copy import deepcopy

import numpy as np
import torch

from civ5rl.core.model import Policy
from civ5rl.engine.runtime.transactions import atomic_torch_save
from civ5rl.engine.analysis.critic import CriticHead, critic_adam
from civ5rl.protocols.comparison.position_value import estimates, moments
from civ5rl.provenance.common import atomic_output, file_sha256, read_json, write_json


def arrays(rows):
    return np.stack([r["x"] for r in rows]).astype(np.float64), np.stack([r["y"] for r in rows])


def score(y, pred):
    b, _, _, p = estimates(moments(y, [pred]).sum(axis=0))
    return float(p[0]) if b > 0 else None


class Ridge:
    def __init__(self, x, y):
        self.center = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.mask = self.scale > 0
        z = self.transform(x)
        u, self.s, self.vt = np.linalg.svd(z, full_matrices=False)
        self.intercept = y.mean(axis=0)
        self.targets = u.T @ (y - self.intercept)

    def transform(self, x):
        mask = self.mask
        return (x[:, mask] - self.center[mask]) / self.scale[mask]

    def weights(self, lam):
        if lam is None:
            return np.zeros((self.s.size, self.targets.shape[1])), 0.0
        denom = self.s**2 + lam
        return self.s[:, None] / denom[:, None] * self.targets, float(np.sum(self.s**2 / denom))

    def select(self, val, y, indices):
        projected = self.transform(val) @ self.vt.T
        curve = []

        def trial(lam):
            w, df = self.weights(lam)
            pred = projected @ w[:, indices] + self.intercept[indices]
            mse = float(((pred - y.mean(axis=1, keepdims=True)) ** 2).mean())
            curve.append(dict(lam=lam, df=df, mse=mse, P=score(y, pred)))

        def best():
            return min(curve, key=lambda e: (e["mse"], -float("inf") if e["lam"] is None else -e["lam"]))

        grid = 10.0 ** np.arange(-2, 5.01, 0.5)
        for lam in [*grid, None]:
            trial(lam)
        chosen = best()["lam"]
        if chosen in (grid[0], grid[-1]):
            extension = np.arange(-4, -2, 0.5) if chosen == grid[0] else np.arange(5.5, 7.01, 0.5)
            for lam in 10.0**extension:
                trial(lam)
        chosen = best()
        w, _ = self.weights(chosen["lam"])
        return self.vt.T @ w[:, indices], dict(winner=chosen, curve=curve)


def head_from_parent(cfg, device):
    saved = torch.load(cfg["parent"], map_location="cpu", weights_only=False)
    parent = Policy(saved["variant"])
    parent.load_state_dict(saved["model"])
    return CriticHead(parent, "R1").to(device), saved["optimizer"]


def fit(cfg, train, validation, out, device):
    x, y = arrays(train)
    val, vy = arrays([r for r in validation if r["stage"] in ("D1", "D2")])
    rng = np.random.default_rng(cfg["seed"])
    columns = np.stack([rng.permutation(row) for row in y])
    ridge = Ridge(x, np.column_stack((y.mean(axis=1), columns)))
    params = dict(center=ridge.center, scale=ridge.scale, mask=ridge.mask, intercept=ridge.intercept)
    curves = {}
    for name, indices in (("M", slice(0, 1)), ("S", slice(1, None))):
        params[name], curves[name] = ridge.select(val, vy, indices)
    with atomic_output(out / "ridge.npz") as tmp, tmp.open("wb") as stream:
        np.savez(stream, **params)
    head, adam_state = head_from_parent(cfg, device)
    x = torch.from_numpy(x).to(device, torch.float32)
    target = torch.tensor(y.mean(axis=1), device=device, dtype=torch.float32)
    v = torch.from_numpy(val).to(device, torch.float32)
    original = deepcopy(head.state_dict())
    rcurve = []
    best = None
    for scale in (1, 5):
        head.load_state_dict(original)
        adam = critic_adam(head, adam_state, scale)
        for step in range(501):
            if step % 10 == 0:
                with torch.no_grad():
                    pred = head(v).cpu().numpy()
                mse = float(((pred - vy.mean(axis=1)) ** 2).mean())
                rcurve.append(dict(scale=scale, step=step, mse=mse, P=score(vy, pred)))
                if best is None or mse < best["mse"]:
                    best = rcurve[-1]
                    atomic_torch_save(head.state_dict(), out / "r1.pt")
            if step < 500:
                adam.zero_grad(set_to_none=True)
                loss = 0.5 * (head(x) - target).square().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 0.5)
                adam.step()
    selected = dict(
        ridge=curves,
        R1=dict(winner=best, curve=rcurve),
        weights={name: file_sha256(out / name) for name in ("ridge.npz", "r1.pt")},
        plan_sha256=file_sha256(out / "plan.json"),
    )
    write_json(out / "selected.json", selected)


def predict(cfg, rows, out, device):
    selected = read_json(out / "selected.json")
    if selected["plan_sha256"] != file_sha256(out / "plan.json") or any(
        file_sha256(out / name) != checksum for name, checksum in selected["weights"].items()
    ):
        raise ValueError("Frozen plan or validation-selected weights changed")
    x, _ = arrays(rows)
    with np.load(out / "ridge.npz") as model:
        mask = model["mask"]
        z = (x[:, mask] - model["center"][mask]) / model["scale"][mask]
        m = z @ model["M"] + model["intercept"][:1]
        s = z @ model["S"] + model["intercept"][1:]
    head, _ = head_from_parent(cfg, device)
    head.load_state_dict(torch.load(out / "r1.pt", map_location=device, weights_only=True))
    with torch.no_grad():
        r1 = head(torch.from_numpy(x).to(device, torch.float32)).cpu().numpy()
    return {"M6": np.array([r["m6"] for r in rows]), "M": m, "S": s, "R1": r1}
