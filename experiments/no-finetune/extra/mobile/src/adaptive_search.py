"""MobileNetV2 rank selection with per-layer retention and a validation loss budget."""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import isotonic_regression

from network import B, C, K, N, data, locked, loss, mac, model, names, total, unit
from search import cfg, options


WIDTH = np.minimum(K, N)
INDEX = np.arange(len(names))
MIN_RANK_FRACTION = 0.20
LAYER_RISK_LIMIT = 0.20
MAX_DROP_PP = 5.0
MAX_CE_INCREASE = 0.35
ORIGINAL = (0,) * len(names)


class Scorer:
    """Evaluate SVD reconstructions without exporting a new model per candidate."""

    def __init__(self, images, labels, device):
        self.net = model().to(device)
        self.weights = [self.net.get_submodule(n).weight for n in names]
        self.initial = [w.detach().clone() for w in self.weights]
        self.factors = {}
        self.current = ORIGINAL
        self.x = torch.from_numpy(np.array(images)).to(device)
        self.y = torch.tensor(labels, dtype=torch.long)
        self.scores = {}

    @torch.no_grad()
    def __call__(self, ranks):
        key = tuple(ranks)
        if key in self.scores:
            return self.scores[key]
        for i, (prev, rank) in enumerate(zip(self.current, key)):
            if rank == prev:
                continue
            w = self.weights[i]
            if not rank:
                w.copy_(self.initial[i])
                continue
            if i not in self.factors:
                with np.load(C / (names[i] + ".npz")) as f:
                    self.factors[i] = tuple(torch.from_numpy(f[k]).to(w.device)
                                            for k in ("u", "s", "v"))
            u, s, v = self.factors[i]
            w.copy_(((u[:, :rank] * s[:rank]) @ v[:rank]).reshape_as(w))
        self.current = key
        z = torch.cat([self.net(b) for b in self.x.split(32)]).cpu()
        if not torch.isfinite(z).all():
            raise ValueError("Non-finite logits")
        result = float(torch.nn.functional.cross_entropy(z, self.y)), int((z.argmax(1) == self.y).sum())
        self.scores[key] = result
        return result


def calibrate(images, labels, device):
    scorer = Scorer(images, labels, device)
    base, _ = scorer(ORIGINAL)
    local = np.zeros((len(names), max(WIDTH) + 1))
    fractions = (.10, .20, .25, .30, .35, .40, .45, .50, .55, .60, .70, .80, .90)
    for i in np.flatnonzero(~locked):
        width = int(WIDTH[i])
        ranks = sorted({1, *(max(1, round(width * p)) for p in fractions)} - {width})
        deltas = []
        plan = list(ORIGINAL)
        for rank in ranks:
            plan[i] = rank
            deltas.append(scorer(plan)[0] - base)
        fit = isotonic_regression(deltas + [0.], increasing=False).x
        t = np.arange(1, width + 1)
        local[i, t] = (np.interp(t, ranks + [width], np.maximum(fit, 0))
                       + .08 * loss[i][t] ** 2 + .025 * (1 - t / width) ** 2)
    return local


def ticks(k, eta):
    return 8 + 12 * ((k + eta - 1) // eta)


def gains(ranks, eta):
    r = np.asarray(ranks)

    def reduction(cost):
        base = cost(K) * N
        revised = np.where(r, cost(K) * r + cost(r) * N, base)
        return 100 * (1 - (B * revised).sum() / (B * base).sum())

    return reduction(lambda k: ticks(k, eta)), reduction(lambda k: 7 * ((k + eta - 1) // eta))

def layer_options(eta, local):
    layers = []
    for i in np.flatnonzero(~locked):
        r = options(i, eta)
        base = N[i] * ticks(K[i], eta)
        cost = r * ticks(K[i], eta) + N[i] * ticks(r, eta)
        valid = (r >= max(2, MIN_RANK_FRACTION * WIDTH[i])) & (cost < base)
        if not valid.any():
            continue
        r = np.r_[0, r[valid]]
        flop = np.where(r, (mac[i] - unit[i] * r) / total, 0.)
        kernel = np.r_[0., (base - cost[valid]) * B[i] / np.sum(B * N * ticks(K, eta))]
        tiles = (K + eta - 1) // eta
        saved = tiles[i] * (N[i] - r) - N[i] * ((r + eta - 1) // eta)
        vector = np.where(r, saved * B[i] / np.sum(B * N * tiles), 0.)
        layers.append((i, r, flop, kernel, vector, local[i, r]))
    return layers


def draw(layers, rng, batch, fixed):
    """Solve a batch of perturbed Lagrangians, varying the instruction weights."""
    weights = np.exp(rng.normal(0, rng.uniform(.1, .86, (batch, 1)), (batch, len(layers))))
    weights[0] = 1.
    mode = rng.uniform(0, 1, (batch, 1))
    mode[0] = .5
    mix = rng.uniform(.05, .6, (batch, 1))
    mix[0] = .25
    choices = []
    for j, (i, r, flop, kernel, vector, risk) in enumerate(layers):
        gain = (1 - mode) * kernel + mode * vector
        if fixed:
            gain = (1 - mix) * flop + mix * gain
        else:
            valid = risk <= LAYER_RISK_LIMIT
            r, risk, gain = r[valid], risk[valid], gain[:, valid]
        penalty = weights[:, j, None] * (risk + 1e-5 * (r > 0))
        choices.append((i, r, flop if fixed else risk, gain, penalty))

    if fixed:
        target = np.full(batch, cfg["min_mac_saving"])
    else:
        target = rng.uniform(.06, .75, batch)
        target[0] = .32
    low = np.zeros(batch)
    high = np.full(batch, 1e5 if fixed else 1e4)
    plans = np.zeros((batch, len(names)), dtype=int)
    for step in range(29):
        lam = high if step == 28 else (low + high) * .5
        used = np.zeros(batch)
        for i, r, amount, gain, penalty in choices:
            score = lam[:, None] * gain - penalty if fixed else gain - lam[:, None] * penalty
            best = score.argmax(axis=1)
            used += amount[best]
            if step == 28:
                plans[:, i] = r[best]
        raise_price = used < target if fixed else used > target
        low = np.where(raise_price, lam, low)
        high = np.where(raise_price, high, lam)
    return plans


def refine_fixed(plan, layers, local):
    excess = np.where(plan, mac - unit * plan, 0).sum() / total - cfg["min_mac_saving"]
    if excess < -1e-10:
        return None
    for _ in range(12):
        if excess < .0005:
            break
        best, change = 0., None
        for i, ranks, *_ in layers:
            if not plan[i]:
                continue
            z = ranks[(ranks > plan[i]) | (ranks == 0)]
            spent = np.where(z, unit[i] * (z - plan[i]), mac[i] - unit[i] * plan[i]) / total
            valid = (spent <= excess + 1e-12) & (spent > 1e-12)
            if not valid.any():
                continue
            z, spent = z[valid], spent[valid]
            rate = (local[i, plan[i]] - local[i, z] + 1e-5) / spent
            j = rate.argmax()
            if rate[j] > best:
                best, change = rate[j], (i, z[j], spent[j])
        if change is None:
            break
        i, plan_rank, spent = change
        plan[i] = plan_rank
        excess -= spent
    return tuple(plan) if excess <= .005 + 1e-10 else None


def rank_pools(eta, local):
    # The fixed-budget and risk-limited pools share a reproducible proposal stream.
    rng = np.random.default_rng(34000 + eta)
    layers = layer_options(eta, local)
    limit = cfg["VALOR"]["trials"]
    fixed, adaptive = {}, {}
    if not layers:
        return [], []
    for _ in range(5):
        for r in draw(layers, rng, 512, fixed=True):
            candidate = refine_fixed(r, layers, local)
            if candidate is not None:
                fixed[candidate] = None
            if len(fixed) >= limit:
                break
        if len(fixed) >= limit:
            break
    for _ in range(3):
        for r in draw(layers, rng, 256, fixed=False):
            if r.any() and local[INDEX, r].sum() <= .750001:
                adaptive[tuple(r)] = None
            if len(adaptive) >= limit:
                break
        if len(adaptive) >= limit:
            break
    return list(fixed), list(adaptive)


def risk_scores(plans, local, coupling):
    contributions = local[INDEX, np.asarray(plans)]
    return contributions.sum(1) + np.einsum("bi,ij,bj->b", contributions, coupling, contributions)


def shortlist(pool, eta, local, coupling):
    if not pool:
        return []
    risk = risk_scores(pool, local, coupling)
    savings = [sum(gains(r, eta)) for r in pool]
    choices = []
    for limit in (.12, .36, .82):
        eligible = np.flatnonzero(risk <= limit)
        index = max(eligible, key=savings.__getitem__) if len(eligible) else risk.argmin()
        if pool[index] not in choices:
            choices.append(pool[index])
    return choices


def select(eta, local, coupling, score):
    _, pool = rank_pools(eta, local)
    candidates = shortlist(pool, eta, local, coupling)
    baseline_ce, correct = score(ORIGINAL)

    def accepted(r):
        ce, hits = score(r)
        drop_pp = 100 * (correct - hits) / cfg["select"]
        return drop_pp <= MAX_DROP_PP and ce <= baseline_ce + MAX_CE_INCREASE

    def restore_priority(r, alt):
        risks = risk_scores([r, alt], local, coupling)
        k, v = gains(r, eta)
        new_k, new_v = gains(alt, eta)
        return (risks[0] - risks[1]) / max(1e-8, k - new_k + v - new_v)

    passing = [r for r in candidates if accepted(r)]
    if not passing and candidates:
        current = min(candidates, key=lambda r: (score(r)[0], -score(r)[1]))
        while any(current):
            restored = (current[:i] + (0,) + current[i + 1:] for i in np.flatnonzero(current))
            current = max(restored, key=lambda alt: restore_priority(current, alt))
            if accepted(current):
                passing.append(current)
                break
    return max(passing + [ORIGINAL], key=lambda r: (sum(gains(r, eta)), -score(r)[0]))


def main():
    torch.set_num_threads(3)
    x, y = data()
    start, count = cfg["cal"], cfg["select"]
    if start < 64 or count <= 0 or min(len(x), len(y)) < start + count:
        raise ValueError("Invalid calibration or selection split")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    local = calibrate(x[:64], y[:64], device)
    scorer = Scorer(x[start:start + count], y[start:start + count], "cpu")
    with np.load("results/fisher.npz") as f:
        coupling = np.triu(f["coupling"], 1)
    for eta in cfg["eta"]:
        ranks = select(eta, local, coupling, scorer)
        path = Path("results") / f"VALOR-adaptive-{eta}.ranks.json"
        path.write_text(json.dumps(dict(zip(names, map(int, ranks))), indent=1))


if __name__ == "__main__":
    main()
