"""Bayesian optimisation loop (EI, KG, TS, Random, EICF), ported from the pre-refactor optimization.run_one_trial.

The random-number usage is kept identical to the old loop, so on the same problem it proposes the same points
(tests/test_bo.py checks this against tests/golden/bo_fake.npz). What changed: the loop is independent of the
physics (it calls ``evaluate(x) -> (image, info)``), parameters are named, and everything is checkpointed with
the information needed to resume and to analyse runs.
"""
from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from botorch.acquisition import LogExpectedImprovement, qKnowledgeGradient
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.acquisition.objective import GenericMCObjective
from botorch.fit import fit_gpytorch_mll
from botorch.models.gp_regression import SingleTaskGP
from botorch.models.transforms import Standardize
from botorch.models.transforms.input import Normalize
from botorch.optim import optimize_acqf
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.sampling import draw_sobol_samples
from gpytorch.mlls import ExactMarginalLogLikelihood

from bott.loss import LossFunction
from bott.reduction import ReductionFunction
from bott.ts_acqf import ThompsonSampling

log = logging.getLogger(__name__)


def solve_eps_delta(pixel, patch, eps_base=10.0, eps_c=1.0):
    """pixel = eps * patch + delta with |log_base eps| <= eps_c and minimal |delta| (old optimization.solve)."""
    lo, hi = eps_base ** (-eps_c), eps_base ** eps_c
    eps = torch.where(patch != 0, torch.clamp(pixel / torch.where(patch != 0, patch, torch.ones_like(patch)), lo, hi),
                      torch.ones_like(pixel))
    return eps, pixel - patch * eps


class Objective:
    """pixel SSE against the target, plus the tile ("patch") outputs used by EICF."""

    def __init__(self, target, reduction, loss, tile_scale="auto", dtype=torch.float64, device="cpu"):
        self.dtype, self.device = dtype, device
        self.target = torch.as_tensor(np.asarray(target), dtype=dtype, device=device)
        rp = {"reduction_type": reduction["type"], "reduction_kwargs": {k: v for k, v in reduction.items() if k != "type"}}
        self.reduce = ReductionFunction(rp)
        self.loss = LossFunction({"loss_type": loss["type"], "dp_pow": loss.get("dp_pow", 1)})
        n = self.reduce(self.target).shape[-1]
        if tile_scale == "auto":
            rp2 = {"reduction_type": rp["reduction_type"], "reduction_kwargs": dict(rp["reduction_kwargs"], reduce=False)}
            tiles = ReductionFunction(rp2)(self.target)
            sizes = [t.shape[-1] * t.shape[-2] for t in tiles] if isinstance(tiles, list) else \
                    [int(m.count_nonzero()) for m in tiles.reshape(-1, *tiles.shape[-2:]) != 0]
            scale = torch.sqrt(torch.tensor(sizes, dtype=dtype))
        else:
            scale = torch.as_tensor(np.broadcast_to(np.asarray(tile_scale, float), (n,)).copy(), dtype=dtype)
        self.tile_scale = scale.to(device)
        self.tiles_true = self.reduce(self.target) * self.tile_scale

    def pixel_loss(self, images):
        return self.loss(y_simu=images, y_true=self.target, reduce=False).unsqueeze(-1)

    def tiles(self, images):
        return self.reduce(images) * self.tile_scale

    def tile_loss(self, tiles):
        return self.loss(y_simu=tiles, y_true=self.tiles_true, reduce=False).unsqueeze(-1)

    def eicf_mc_objective(self, eps_base, eps_c):
        lo, hi = eps_base ** (-eps_c), eps_base ** eps_c
        tt = self.tiles_true
        return GenericMCObjective(lambda Y, X=None: -1 * (self.loss(Y[..., :-2], tt, reduce=True) *
                                                          torch.clamp(Y[..., -2], lo, hi) + Y[..., -1]))


@dataclass
class BOResult:
    names: list
    bounds: list
    X: torch.Tensor
    pixel_loss: torch.Tensor
    y_value: torch.Tensor | None
    infos: list
    runtimes: dict = field(default_factory=lambda: {"sim": [], "gp": [], "acqf": []})
    acqf_vals: list = field(default_factory=list)

    def best(self):
        i = int(torch.argmin(self.pixel_loss.squeeze(-1)))
        return {**dict(zip(self.names, self.X[i].tolist())), **self.infos[i], "pixel_loss": float(self.pixel_loss[i]),
                "index": i}


def _new_sample(model, algo, bounds, best_val, objective, dim, dtype, device):
    if algo == "EI":
        acqf = LogExpectedImprovement(model=model, best_f=best_val)
        return optimize_acqf(acqf, bounds=bounds, q=1, num_restarts=20, raw_samples=100)
    if algo == "KG":
        acqf = qKnowledgeGradient(model, num_fantasies=16)
        return optimize_acqf(acqf, bounds=bounds, q=1, num_restarts=20, raw_samples=100)
    if algo == "EICF":
        sampler = SobolQMCNormalSampler(torch.Size([objective["mc_samples"]])).to(dtype=dtype, device=device)
        acqf = qLogExpectedImprovement(model=model, best_f=best_val, objective=objective["mc"], sampler=sampler)
        return optimize_acqf(acqf, bounds=bounds, q=1, num_restarts=50, raw_samples=100)
    if algo == "TS":
        return optimize_acqf(ThompsonSampling(model=model), bounds=bounds, q=1, num_restarts=20, raw_samples=100,
                             options={"batch_limit": 1})
    if algo == "Random":
        return (torch.rand([1, dim]) * (bounds[1] - bounds[0]) + bounds[0]).to(dtype=dtype, device=device), None
    raise ValueError(f"unknown algo {algo!r}")


def run_bo(evaluate, names, bounds, objective: Objective, algo="EICF", trial=0, n_init=7, max_iter=50,
           eicf=None, fixed_noise=1e-6, manual_init=(), checkpoint=None, dtype=torch.float64, device="cpu",
           extra_meta=None):
    """Minimise the pixel loss over ``bounds`` (list of (lo, hi)). ``evaluate(x: list[float]) -> (image, info)``."""
    eicf = {"eps_base": 10.0, "eps_c": 1.5, "mc_samples": 512, **(eicf or {})}
    dev = torch.device(device)
    B = torch.tensor(bounds, dtype=dtype).T.to(dev)             # (2, d)
    dim = len(names)
    t_start = time.perf_counter()
    ck = Path(checkpoint) if checkpoint else None
    if ck is not None and ck.exists():
        r = torch.load(ck, weights_only=False)
        res = r["result"]
        torch.set_rng_state(r["rng"]["torch"]); np.random.set_state(r["rng"]["numpy"]); random.setstate(r["rng"]["random"])
        log.info(f"resuming {ck} at {res.X.shape[0]} evaluations")
    else:
        torch.manual_seed(trial); np.random.seed(trial); random.seed(trial)
        X = draw_sobol_samples(bounds=B, n=n_init, q=1, seed=trial).squeeze(-2).to(dtype=dtype)
        if len(manual_init):
            X = torch.cat([torch.tensor(manual_init, dtype=dtype, device=dev).reshape(-1, dim), X], 0)
        imgs, infos, ts = [], [], []
        for k, x in enumerate(X.tolist()):
            t0 = time.perf_counter(); img, info = evaluate(x); ts.append(time.perf_counter() - t0)
            imgs.append(img); infos.append(info)
            log.info(f"[{algo} trial {trial}] initial {k + 1}/{X.shape[0]}: x={np.round(x, 3).tolist()} "
                     f"sim {ts[-1]:.1f}s")
        images = torch.tensor(np.stack(imgs), dtype=dtype, device=dev)
        pl = objective.pixel_loss(images)
        yv = None
        if algo == "EICF":
            yt = objective.tiles(images)
            eps, delta = solve_eps_delta(pl, objective.tile_loss(yt), eicf["eps_base"], eicf["eps_c"])
            yv = torch.cat([yt, eps, delta], -1)
        res = BOResult(list(names), [list(b) for b in bounds], X, pl, yv, infos)
        res.runtimes["sim"] = ts
    mc = {"mc": objective.eicf_mc_objective(eicf["eps_base"], eicf["eps_c"]), "mc_samples": eicf["mc_samples"]}
    while res.X.shape[0] < max_iter:
        train_Y = res.y_value if algo == "EICF" else -res.pixel_loss
        t0 = time.perf_counter()
        model = SingleTaskGP(train_X=res.X, train_Y=train_Y, train_Yvar=torch.ones_like(train_Y) * fixed_noise,
                             outcome_transform=Standardize(m=train_Y.shape[-1]), input_transform=Normalize(d=dim)).to(dev)
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        t1 = time.perf_counter()
        new_x, aval = _new_sample(model, algo, B, (-res.pixel_loss).max(), mc, dim, dtype, dev)
        t2 = time.perf_counter()
        img, info = evaluate(new_x[0].tolist())
        t3 = time.perf_counter()
        image = torch.tensor(np.asarray(img), dtype=dtype, device=dev).unsqueeze(0)
        pl = objective.pixel_loss(image)
        res.X = torch.cat([res.X, new_x], 0)
        res.pixel_loss = torch.cat([res.pixel_loss, pl], 0)
        res.infos.append(info)
        if algo == "EICF":
            yt = objective.tiles(image)
            eps, delta = solve_eps_delta(pl, objective.tile_loss(yt), eicf["eps_base"], eicf["eps_c"])
            res.y_value = torch.cat([res.y_value, torch.cat([yt, eps, delta], -1)], 0)
        res.runtimes["gp"].append(t1 - t0); res.runtimes["acqf"].append(t2 - t1); res.runtimes["sim"].append(t3 - t2)
        res.acqf_vals.append(None if aval is None else float(aval))
        b = res.best()
        log.info(f"[{algo} trial {trial}] eval {res.X.shape[0]}/{max_iter}: x={np.round(new_x[0].tolist(), 3).tolist()} "
                 f"loss={float(pl):.5g} | best {b['pixel_loss']:.5g} at "
                 f"{ {k: round(v, 3) for k, v in b.items() if k in names} } | gp {t1-t0:.1f}s acqf {t2-t1:.1f}s sim {t3-t2:.1f}s")
        if ck is not None:
            _save(ck, res, extra_meta, algo, trial, time.perf_counter() - t_start)
    if ck is not None:
        _save(ck, res, extra_meta, algo, trial, time.perf_counter() - t_start)
    return res


def _save(path, res, meta, algo, trial, wall):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"result": res, "algo": algo, "trial": trial, "wall_s": wall, "meta": meta or {},
                "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "random": random.getstate()}}, tmp)
    tmp.replace(path)
