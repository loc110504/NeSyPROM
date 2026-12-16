"""Joint latent-severity model J: LLM reads as auxiliary indicators of θ.

One graded response model over θ ~ N(0, 1), fitted by marginal MAP EM on the
same grid and priors as :mod:`nesyprom.fusion.grm`, with three kinds of indicators:

* the gold items y_i (a GRM item each);
* read indicators: the LLM read r of one criterion in one read *channel*
  (``evidence_draft``, ``transcript_draft``, ...), a GRM item of its own
  (``share="criterion"``: one per channel and criterion; ``"stratum"``: one per
  channel and evidence stratum, shared across criteria);
* absence indicators: a binary indicator per channel and criterion, 1 when the
  channel produced no read (ABSENT / OUT_OF_WINDOW), P(absent | θ) =
  σ(c + d θ); the slope is signed, so its prior is N(0, 1) instead of the
  log-normal prior on a GRM discrimination. With ``absence_source="stage"``
  the flags come from one evidence stage (``JointParticipant.absent``) instead,
  one indicator per criterion shared by all channels, so a channel that reads
  every item (a transcript or holistic read) still sees which items the
  evidence stage found nothing for.

Reads depend on θ directly, not only through their own gold item (the
conditional-independence assumption of :mod:`nesyprom.fusion.model` is dropped).
At prediction time θ comes from the reads and absence pattern alone; the gold
items follow from their GRM. Item estimate = posterior median, total
distribution = mixture over θ of the convolved item predictives, total
estimate = its median, screen = P(total ≥ cutoff) ≥ 0.5 (fixed, never tuned).
An item is ``estimated`` when no channel read it.

Artifact schema ``amber_joint/v1`` (:meth:`JointModel.to_dict`)::

    {"schema": "amber_joint/v1",
     "config": {"share", "absence", "constrain", "cutoff", "n_grid", "lo", "hi",
                "absence_source"},     # "read" when missing (older artifacts)
     "channels": [channel names, sorted],
     "grm": {"n_grid", "lo", "hi", "items": [{"a", "b": [b1, b2, b3]}]},
     "reads": {"<channel>|<criterion index>" or "<channel>|<stratum>":
               {"a", "b": [b1, b2, b3]}},
     "absences": {"<channel>|<criterion index>" ("*|<index>" for the stage source):
                  {"intercept", "slope"}},
     "fit": {"iterations", "converged"}}      # optional on load
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Literal

from nesyprom.fusion.grm import GRM, GRMItem, _b, _maximise, _sigmoid, _start, fit_grm
from nesyprom.fusion.model import ABSENT, LEVELS, Fused, _summarise
from nesyprom.stats import _solve

__all__ = [
    "AbsenceItem",
    "ChannelRead",
    "JointConfig",
    "JointModel",
    "JointParticipant",
    "absence_key",
    "fit_joint",
    "read_key",
]

SCHEMA = "amber_joint/v1"
Share = Literal["criterion", "stratum"]
AbsenceSource = Literal["read", "stage"]
STAGE = "*"  # channel slot of the absence indicators that come from one evidence stage
_C_SD = 2.0  # absence intercept prior N(0, 2²), like the GRM thresholds
_D_SD = 1.0  # absence slope prior N(0, 1²)


@dataclass(frozen=True)
class ChannelRead:
    """One criterion as one read channel saw it: the LLM level (None: the channel
    produced no read), its evidence stratum and, optionally, the levels the
    evidence is compatible with."""

    read: int | None
    stratum: str = ABSENT
    compatible: tuple[int, ...] | None = None


@dataclass(frozen=True)
class JointParticipant:
    """``channels[name][i]`` is the read of criterion i in channel ``name``."""

    participant: str
    channels: Mapping[str, Sequence[ChannelRead]]
    gold: tuple[int | None, ...] | None = None
    gold_total: int | None = None
    absent: tuple[bool, ...] | None = None  # evidence-stage flags (stage source)


@dataclass(frozen=True)
class JointConfig:
    """``share``: read-indicator parameters per criterion (J3) or per evidence
    stratum (J2). ``absence``: fit absence indicators (J3; off = J1).
    ``constrain``: keep an item inside its compatible set when that set is a
    proper subset (J4). ``absence_source``: ``"read"`` takes the absence flag
    from each channel's own missing reads; ``"stage"`` takes it from
    ``JointParticipant.absent``, one indicator per criterion for all channels."""

    share: Share = "criterion"
    absence: bool = True
    constrain: bool = False
    cutoff: int = 10
    n_grid: int = 61
    lo: float = -4.0
    hi: float = 4.0
    absence_source: AbsenceSource = "read"


@dataclass(frozen=True)
class AbsenceItem:
    intercept: float
    slope: float

    def p(self, theta: float) -> float:
        return _sigmoid(self.intercept + self.slope * theta)


def read_key(share: Share, channel: str, item: int, stratum: str) -> str:
    return f"{channel}|{item}" if share == "criterion" else f"{channel}|{stratum}"


def absence_key(channel: str, item: int) -> str:
    return f"{channel}|{item}"


def _log(p: float) -> float:
    return math.log(max(p, 1e-12))


def _allowed(
    person: JointParticipant, channels: Sequence[str], n_items: int
) -> list[tuple[int, ...] | None]:
    """Per item, the intersection of the proper compatible sets over channels."""

    out: list[tuple[int, ...] | None] = []
    for i in range(n_items):
        keep: set[int] | None = None
        for ch in channels:
            c = person.channels[ch][i].compatible
            if c and len(c) < LEVELS:
                keep = set(c) if keep is None else keep & set(c)
        out.append(tuple(sorted(keep)) if keep else None)
    return out


@dataclass(frozen=True)
class JointModel:
    grm: GRM
    reads: dict[str, GRMItem]
    absences: dict[str, AbsenceItem]
    config: JointConfig
    channels: tuple[str, ...]
    n_iter: int = 0  # EM iterations used (0: not a fitted model)
    converged: bool = False  # parameter change fell below ``tol`` before ``max_iter``

    @cached_property
    def _read_log(self) -> dict[str, list[tuple[float, ...]]]:
        return {
            key: [tuple(_log(p) for p in item.probs(t)) for t in self.grm.nodes]
            for key, item in self.reads.items()
        }

    @cached_property
    def _absence_log(self) -> dict[str, list[tuple[float, float]]]:
        """(log P(read present | θ), log P(absent | θ)) per node."""

        return {
            key: [(_log(1.0 - it.p(t)), _log(it.p(t))) for t in self.grm.nodes]
            for key, it in self.absences.items()
        }

    def _check(self, person: JointParticipant) -> None:
        if self.config.absence_source == "stage" and (
            person.absent is None or len(person.absent) != len(self.grm.items)
        ):
            raise ValueError(f"{person.participant}: stage absence flags missing")
        for ch in self.channels:
            if ch not in person.channels:
                raise ValueError(f"{person.participant}: no read channel {ch!r}")
            if len(person.channels[ch]) != len(self.grm.items):
                raise ValueError(f"{person.participant}: {ch!r} has the wrong length")

    def _node_loglik(self, person: JointParticipant) -> list[float]:
        n = len(self.grm.nodes)
        ll = [0.0] * n
        stage = self.config.absence_source == "stage"
        if stage:
            for i, flag in enumerate(person.absent or ()):
                ab = self._absence_log.get(absence_key(STAGE, i))
                if ab is not None:
                    ll = [x + row[flag] for x, row in zip(ll, ab, strict=True)]
        for ch in self.channels:
            for i, cr in enumerate(person.channels[ch]):
                ab = None if stage else self._absence_log.get(absence_key(ch, i))
                if cr.read is None:
                    if ab is not None:
                        ll = [x + row[1] for x, row in zip(ll, ab, strict=True)]
                    continue
                if ab is not None:
                    ll = [x + row[0] for x, row in zip(ll, ab, strict=True)]
                tab = self._read_log.get(read_key(self.config.share, ch, i, cr.stratum))
                if tab is not None:
                    ll = [x + row[cr.read] for x, row in zip(ll, tab, strict=True)]
        return ll

    def _node_state(
        self, person: JointParticipant
    ) -> tuple[list[float], list[list[list[float]]]]:
        self._check(person)
        ll = self._node_loglik(person)
        top = max(ll)
        weights = [
            p * math.exp(x - top) for p, x in zip(self.grm.prior, ll, strict=True)
        ]
        keep = (
            _allowed(person, self.channels, len(self.grm.items))
            if self.config.constrain
            else [None] * len(self.grm.items)
        )
        cond: list[list[list[float]]] = []
        for q in range(len(weights)):
            per_item: list[list[float]] = []
            for i in range(len(self.grm.items)):
                p = self.grm.table[i][q]
                allow = keep[i]
                if allow is None:
                    per_item.append(list(p))
                    continue
                joint = [p[y] if y in allow else 0.0 for y in range(LEVELS)]
                z = sum(joint)
                weights[q] *= z
                per_item.append([j / z for j in joint] if z > 0 else list(p))
            cond.append(per_item)
        total = sum(weights)
        return [w / total for w in weights], cond

    def theta_posterior(self, person: JointParticipant) -> list[float]:
        return self._node_state(person)[0]

    def predict(self, person: JointParticipant) -> Fused:
        weights, cond = self._node_state(person)
        estimated = tuple(
            all(person.channels[ch][i].read is None for ch in self.channels)
            for i in range(len(self.grm.items))
        )
        return _summarise(weights, cond, estimated, self.config.cutoff)

    def to_dict(self) -> dict[str, Any]:
        c = self.config
        return {
            "schema": SCHEMA,
            "config": {
                "share": c.share,
                "absence": c.absence,
                "constrain": c.constrain,
                "cutoff": c.cutoff,
                "n_grid": c.n_grid,
                "lo": c.lo,
                "hi": c.hi,
                "absence_source": c.absence_source,
            },
            "channels": list(self.channels),
            "grm": {
                "n_grid": self.grm.n_grid,
                "lo": self.grm.lo,
                "hi": self.grm.hi,
                "items": [{"a": it.a, "b": list(it.b)} for it in self.grm.items],
            },
            "reads": {
                k: {"a": it.a, "b": list(it.b)} for k, it in sorted(self.reads.items())
            },
            "absences": {
                k: {"intercept": it.intercept, "slope": it.slope}
                for k, it in sorted(self.absences.items())
            },
            "fit": {"iterations": self.n_iter, "converged": self.converged},
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> JointModel:
        if raw.get("schema") != SCHEMA:
            raise ValueError(f"not a {SCHEMA} artifact")

        def item(d: Mapping[str, Any]) -> GRMItem:
            b = d["b"]
            return GRMItem(float(d["a"]), (float(b[0]), float(b[1]), float(b[2])))

        c = raw["config"]
        g = raw["grm"]
        return cls(
            GRM(
                tuple(item(d) for d in g["items"]),
                int(g["n_grid"]),
                float(g["lo"]),
                float(g["hi"]),
            ),
            {k: item(d) for k, d in raw["reads"].items()},
            {
                k: AbsenceItem(float(d["intercept"]), float(d["slope"]))
                for k, d in raw["absences"].items()
            },
            JointConfig(
                share=c["share"],
                absence=bool(c["absence"]),
                constrain=bool(c["constrain"]),
                cutoff=int(c["cutoff"]),
                n_grid=int(c["n_grid"]),
                lo=float(c["lo"]),
                hi=float(c["hi"]),
                absence_source=c.get("absence_source", "read"),
            ),
            tuple(raw["channels"]),
            int(raw.get("fit", {}).get("iterations", 0)),
            bool(raw.get("fit", {}).get("converged", False)),
        )


# ------------------------------------------------------------------ fitting


def _u_of(item: GRMItem) -> list[float]:
    """The unconstrained parametrisation of :func:`nesyprom.fusion.grm._maximise`."""

    return [
        math.log(item.a),
        item.b[0],
        math.log(item.b[1] - item.b[0]),
        math.log(item.b[2] - item.b[1]),
    ]


def _binary_value(
    c: float, d: float, counts: Sequence[tuple[float, float]], nodes: Sequence[float]
) -> float:
    val = -0.5 * (c / _C_SD) ** 2 - 0.5 * (d / _D_SD) ** 2
    for t, (n0, n1) in zip(nodes, counts, strict=True):
        s = _sigmoid(c + d * t)
        val += n1 * _log(s) + n0 * _log(1.0 - s)
    return val


def _maximise_binary(
    start: tuple[float, float],
    counts: Sequence[tuple[float, float]],
    nodes: Sequence[float],
) -> tuple[float, float]:
    """Newton ascent for one absence indicator (concave: logistic + Gaussian prior)."""

    c, d = start
    val = _binary_value(c, d, counts, nodes)
    for _ in range(30):
        g = [-c / _C_SD**2, -d / _D_SD**2]
        h = [[1.0 / _C_SD**2, 0.0], [0.0, 1.0 / _D_SD**2]]
        for t, (n0, n1) in zip(nodes, counts, strict=True):
            s = _sigmoid(c + d * t)
            r = n1 - (n0 + n1) * s
            w = (n0 + n1) * s * (1.0 - s)
            g[0] += r
            g[1] += r * t
            h[0][0] += w
            h[0][1] += w * t
            h[1][1] += w * t * t
        h[1][0] = h[0][1]
        step = _solve(h, g)
        scale = 1.0
        for _try in range(20):
            nc, nd = c + scale * step[0], d + scale * step[1]
            nval = _binary_value(nc, nd, counts, nodes)
            if nval >= val - 1e-12:
                break
            scale /= 2.0
        else:
            break
        moved = max(abs(nc - c), abs(nd - d))
        c, d, val = nc, nd, nval
        if moved < 1e-8:
            break
    return c, d


@dataclass
class _Obs:
    graded: list[tuple[int, int]]  # (graded indicator index, level)
    binary: list[tuple[int, int]]  # (absence indicator index, 1 = absent)


def _gap(a: Sequence[float], b: Sequence[float]) -> float:
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def _e_step(
    obs: Sequence[_Obs],
    prior: Sequence[float],
    glog: Sequence[Sequence[Sequence[float]]],
    blog: Sequence[Sequence[Sequence[float]]],
) -> tuple[list[list[list[float]]], list[list[list[float]]]]:
    """Posterior of θ per participant, accumulated into the expected counts of
    every graded indicator (node x level) and absence indicator (node x 0/1)."""

    nq = len(prior)
    gcounts = [[[0.0] * LEVELS for _ in range(nq)] for _ in glog]
    bcounts = [[[0.0, 0.0] for _ in range(nq)] for _ in blog]
    log_prior = [math.log(p) for p in prior]
    for o in obs:
        ll = list(log_prior)
        for gi, y in o.graded:
            row = glog[gi]
            ll = [x + row[q][y] for q, x in enumerate(ll)]
        for bi, y in o.binary:
            brow = blog[bi]
            ll = [x + brow[q][y] for q, x in enumerate(ll)]
        top = max(ll)
        post = [math.exp(x - top) for x in ll]
        z = sum(post)
        post = [x / z for x in post]
        for gi, y in o.graded:
            cnt = gcounts[gi]
            for q in range(nq):
                cnt[q][y] += post[q]
        for bi, y in o.binary:
            bcnt = bcounts[bi]
            for q in range(nq):
                bcnt[q][y] += post[q]
    return gcounts, bcounts


def _validate(
    train: Sequence[JointParticipant], stage: bool = False
) -> tuple[tuple[str, ...], int]:
    channels = tuple(sorted(train[0].channels))
    if not channels or any("|" in ch or ch == STAGE for ch in channels):
        raise ValueError("channel names must be non-empty and contain no '|'")
    n_items = len(train[0].channels[channels[0]])
    for p in train:
        if tuple(sorted(p.channels)) != channels:
            raise ValueError(f"{p.participant}: channels differ from the first row")
        if any(len(p.channels[ch]) != n_items for ch in channels):
            raise ValueError(f"{p.participant}: channels differ in length")
        if p.gold is not None and len(p.gold) != n_items:
            raise ValueError(f"{p.participant}: gold length differs from the reads")
        if stage and (p.absent is None or len(p.absent) != n_items):
            raise ValueError(f"{p.participant}: stage absence flags missing")
    return channels, n_items


def fit_joint(
    train: Sequence[JointParticipant],
    config: JointConfig = JointConfig(),  # noqa: B008 - frozen, shared default
    *,
    max_iter: int = 100,
    tol: float = 1e-4,
) -> JointModel:
    """Marginal MAP EM over gold items, read indicators and absence indicators.
    Participants without gold still inform the read and absence indicators."""

    if not train:
        raise ValueError("no participants to fit")
    stage = config.absence_source == "stage"
    channels, n_items = _validate(train, stage)
    gold_rows = [list(p.gold) for p in train if p.gold is not None]
    if not gold_rows:
        raise ValueError("no gold labels to anchor the latent scale")

    # indicator registry
    read_keys: dict[str, list[int]] = {}
    absent_counts: dict[str, list[int]] = {}
    for p in train:
        if stage:
            for i, flag in enumerate(p.absent or ()):
                absent_counts.setdefault(absence_key(STAGE, i), [0, 0])[flag] += 1
        for ch in channels:
            for i, cr in enumerate(p.channels[ch]):
                if not stage:
                    ab = absent_counts.setdefault(absence_key(ch, i), [0, 0])
                    ab[cr.read is None] += 1
                if cr.read is not None:
                    key = read_key(config.share, ch, i, cr.stratum)
                    read_keys.setdefault(key, []).append(cr.read)
    graded_keys = [f"gold|{i}" for i in range(n_items)] + [
        f"read|{k}" for k in sorted(read_keys)
    ]
    graded_index = {k: n for n, k in enumerate(graded_keys)}
    binary_keys = (
        sorted(k for k, (n_read, n_abs) in absent_counts.items() if n_read and n_abs)
        if config.absence
        else []
    )
    binary_index = {k: n for n, k in enumerate(binary_keys)}

    obs: list[_Obs] = []
    for p in train:
        graded: list[tuple[int, int]] = []
        binary: list[tuple[int, int]] = []
        if p.gold is not None:
            graded += [(i, y) for i, y in enumerate(p.gold) if y is not None]
        if stage:
            for i, flag in enumerate(p.absent or ()):
                bk = absence_key(STAGE, i)
                if bk in binary_index:
                    binary.append((binary_index[bk], int(flag)))
        for ch in channels:
            for i, cr in enumerate(p.channels[ch]):
                if cr.read is not None:
                    key = read_key(config.share, ch, i, cr.stratum)
                    graded.append((graded_index[f"read|{key}"], cr.read))
                bk = absence_key(ch, i)
                if not stage and bk in binary_index:
                    binary.append((binary_index[bk], int(cr.read is None)))
        obs.append(_Obs(graded, binary))

    # start values: gold GRM fitted alone, read items from their marginals
    # (a warm start only: the joint EM below moves every gold item again)
    start = fit_grm(
        gold_rows,
        n_grid=config.n_grid,
        lo=config.lo,
        hi=config.hi,
        max_iter=min(max_iter, 20),
        tol=1e-3,
    )
    gu = [_u_of(it) for it in start.items] + [
        _start(read_keys[k[len("read|") :]]) for k in graded_keys[n_items:]
    ]
    bu: list[tuple[float, float]] = []
    for k in binary_keys:
        n_read, n_abs = absent_counts[k]
        rate = min(max(n_abs / (n_read + n_abs), 0.02), 0.98)
        bu.append((math.log(rate / (1.0 - rate)), 0.0))

    nodes, prior = start.nodes, start.prior
    n_iter, converged = 0, False
    for _ in range(max_iter):
        n_iter += 1
        glog = [
            [
                tuple(_log(p) for p in GRMItem(math.exp(u[0]), _b(u)).probs(t))
                for t in nodes
            ]
            for u in gu
        ]
        blog = [
            [
                (_log(1.0 - _sigmoid(c + d * t)), _log(_sigmoid(c + d * t)))
                for t in nodes
            ]
            for c, d in bu
        ]
        gcounts, bcounts = _e_step(obs, prior, glog, blog)
        new_gu = [_maximise(list(u), gcounts[i], nodes) for i, u in enumerate(gu)]
        new_bu = [
            _maximise_binary(v, [(n0, n1) for n0, n1 in bcounts[i]], nodes)
            for i, v in enumerate(bu)
        ]
        delta = max(
            [_gap(a, b) for a, b in zip(gu, new_gu, strict=True)]
            + [_gap(a, b) for a, b in zip(bu, new_bu, strict=True)]
        )
        gu, bu = new_gu, new_bu
        if delta < tol:
            converged = True
            break

    items = [GRMItem(math.exp(u[0]), _b(u)) for u in gu]
    return JointModel(
        GRM(tuple(items[:n_items]), config.n_grid, config.lo, config.hi),
        {k[len("read|") :]: items[graded_index[k]] for k in graded_keys[n_items:]},
        {k: AbsenceItem(c, d) for k, (c, d) in zip(binary_keys, bu, strict=True)},
        config,
        channels,
        n_iter,
        converged,
    )
