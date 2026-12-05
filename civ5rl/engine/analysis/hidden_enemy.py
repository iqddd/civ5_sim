"""FP64 linear softmax probes with train-only scaling and an unpenalized sector prior."""

from time import perf_counter

import numpy as np
import torch


class SectorProbe:
    def __init__(self, x, counts):
        x = torch.as_tensor(x, dtype=torch.float64)
        self.shared = x.ndim == 2
        # A separate sector intercept absorbs each sector's feature mean.
        self.mean = x.mean(0)
        std = x.std(0, unbiased=False)
        self.scale = torch.where(std > 0, std.reciprocal(), 0)
        self.x = self.transform(x)
        self.y = torch.tensor(counts, dtype=torch.float64)
        self.y /= self.y.sum(1, keepdim=True)
        self.prior = self.y.mean(0)
        if self.prior.min() <= 0:
            raise ValueError("A sector has no training mass; the unpenalized intercept has no finite optimum")
        self.base = torch.zeros(18, self.x.shape[-1], dtype=torch.float64)
        self.base[:, -1] = self.prior.log() - self.prior.log().mean()

    def transform(self, x):
        x = (torch.as_tensor(x, dtype=torch.float64) - self.mean) * self.scale
        x = x[None] if self.shared else x.transpose(0, 1)
        return torch.cat((x, torch.ones_like(x[..., :1])), -1).contiguous()

    def logits(self, x, w):
        if self.shared:
            return x[0] @ w.T
        return torch.bmm(x, w.unsqueeze(2)).squeeze(2).T

    def project(self, v):
        if self.shared:
            return v - v.mean(0)
        v[:, -1] -= v[:, -1].mean()
        return v

    def objective(self, w, lam):
        logits = self.logits(self.x, w)
        lp = logits.log_softmax(1)
        p = lp.exp()
        residual = p - self.y
        if self.shared:
            grad = residual.T @ self.x[0]
        else:
            grad = torch.bmm(residual.T[:, None], self.x).squeeze(1)
        grad[:, :-1] += lam * w[:, :-1]
        loss = -(self.y * lp).sum() + (0.5 * lam) * w[:, :-1].square().sum()
        return loss.item(), self.project(grad), p

    def preconditioner(self, p, lam):
        # Softmax curvature is block diagonal minus one rank-one term per training
        # position. Woodbury avoids factoring a 4626 x 4626 GRU-parameter matrix.
        prob = p.T.unsqueeze(2)
        weighted = prob.sqrt() * self.x
        gram = weighted.transpose(1, 2) @ weighted
        gram.diagonal(dim1=1, dim2=2)[:, :-1] += lam
        # Pin the arbitrary intercept shift while solving; project back to sum(b)=0.
        gram[-1, -1, -1] += 1
        inv = torch.cholesky_inverse(torch.linalg.cholesky(gram))
        u = prob * self.x
        n = len(p)
        q = (u @ inv).transpose(0, 1).reshape(n, -1)
        schur = torch.eye(n, dtype=p.dtype) - q @ u.transpose(0, 1).reshape(n, -1).T
        chol = torch.linalg.cholesky((schur + schur.T) * 0.5)
        return inv, q, chol

    def solve(self, lam, initial, tol, deadline):
        w = initial.clone()
        start = perf_counter()
        loss, grad, p = self.objective(w, lam)
        memory = []
        for iteration in range(5000):
            norm = grad.norm().item()
            if norm <= tol:
                return w, dict(iterations=iteration, gradient_norm=norm, seconds=perf_counter() - start)
            if perf_counter() >= deadline:
                raise TimeoutError("Local diagnostic compute budget exhausted during L-BFGS")
            if iteration % 20 == 0:
                inv, q, chol = self.preconditioner(p, lam)
                memory.clear()
            v = grad.clone()
            alphas = []
            for s, y, rho in reversed(memory):
                a = rho * torch.sum(s * v)
                alphas.append(a)
                v -= a * y
            correction = torch.cholesky_solve((q @ v.reshape(-1, 1)), chol)
            v = self.project((inv @ v.unsqueeze(2)).squeeze(2) + (q.T @ correction).reshape_as(v))
            for (s, y, rho), a in zip(memory, reversed(alphas), strict=True):
                v += s * (a - rho * torch.sum(y * v))
            direction = self.project(-v)
            slope = (direction * grad).sum().item()
            if not slope < 0:
                raise ArithmeticError("Non-descent L-BFGS direction")
            step = 1.0
            for _ in range(60):
                trial = self.project(w + step * direction)
                val, newgrad, probs = self.objective(trial, lam)
                # Roundoff in a sum of hundreds of cross-entropies dominates the last
                # decreases. In that regime require a reduction of the gradient residual.
                if (
                    val <= loss + 1e-4 * step * slope
                    or val <= loss + 8 * np.spacing(loss)
                    and newgrad.norm().item() < norm
                ):
                    break
                step *= 0.5
            else:
                raise ArithmeticError("L-BFGS line search failed")
            s, y = trial - w, newgrad - grad
            curvature = (s * y).sum().item()
            if curvature > 0:
                memory.append((s, y, 1 / curvature))
                if len(memory) > 12:
                    memory.pop(0)
            w, loss, grad, p = trial, val, newgrad, probs
        raise ArithmeticError(f"L-BFGS did not converge at lambda={lam}, residual {norm}")


def binary_fit(x, y, sizes, lam, deadline):
    """Descriptive cell probe with equal weight per position and a free intercept."""
    weight = torch.tensor(np.repeat(1 / sizes, sizes), dtype=torch.float64)
    x = torch.as_tensor(x, dtype=torch.float64)
    y = torch.as_tensor(y, dtype=torch.float64)
    mean = (weight @ x) / weight.sum()
    dev = x - mean
    std = ((weight @ dev.square()) / weight.sum()).sqrt()
    scale = torch.where(std > 0, std.reciprocal(), 0)
    x = torch.cat((dev * scale, torch.ones_like(x[:, :1])), 1)
    w = torch.zeros(x.shape[1], dtype=x.dtype)
    w[-1] = torch.logit(weight @ y / weight.sum())

    def evaluate(v):
        z = x @ v
        return (weight @ (torch.nn.functional.softplus(z) - y * z) + lam * 0.5 * v[:-1].square().sum()).item()

    for _ in range(80):
        if perf_counter() >= deadline:
            raise TimeoutError("Local diagnostic compute budget exhausted during cell fit")
        p = torch.sigmoid(x @ w)
        g = x.T @ (weight * (p - y))
        g[:-1] += lam * w[:-1]
        if g.norm().item() <= 1e-9:
            return dict(mean=mean.numpy(), scale=scale.numpy(), weight=w.numpy())
        h = x.T @ ((weight * p * (1 - p))[:, None] * x)
        h.diagonal()[:-1] += lam
        direction = torch.linalg.solve(h, g)
        old = evaluate(w)
        step = 1.0
        while step > 1e-12 and evaluate(w - step * direction) > old + 8 * np.spacing(old):
            step *= 0.5
        w -= step * direction
    raise ArithmeticError("Cell logistic regression failed to converge")
