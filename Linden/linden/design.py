"""A common drawing of weighted open lines, point loads and fields. No rooms."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from .volume import C, unit

H = 34
SITES = {"knoll": 40, "elder": 96, "tide": 95, "pond": 15}
CORE_METHODS = ("fork", "court", "delta", "span")
HABITATS = (*CORE_METHODS, "perch", "crag")
METHODS = (*HABITATS, "calyx")
THEMES = ("lagoon", "oxblood", "iris", "juniper")


@dataclass
class Stroke:
    path: list
    radius: float
    level: int
    rise: float
    section: str
    power: float = 2.0
    eaves: float = 7.0
    taper: float = 0.0
    twist: float = 0.0
    first: int = 0
    lift: float = 0.0
    field: dict | None = None
    tags: tuple = ()
    # The fraction of an end that slopes back, zero for a gable.
    hip: float = 0.0
    # Displacement of lower sections from the upper cornice, in voxels.
    drift: tuple[float, float] = (0.0, 0.0)
    belly: float = 0.0
    angle: float = 0.0
    crown: float = 0.0

    @property
    def tip(self):
        return len(self.path) == 1 and self.field is None

    @property
    def peak(self):
        return H * self.level + self.rise + self.lift


@dataclass
class Plan:
    method: str
    seed: int
    site: str
    strokes: list[Stroke] = field(default_factory=list)
    voids: list[dict] = field(default_factory=list)
    traces: dict[str, Any] = field(default_factory=dict)
    origin: np.ndarray = field(default_factory=lambda: np.array([C, C + 4], float))

    datum: int | None = None

    @property
    def z(self):
        return SITES[self.site] if self.datum is None else self.datum

    @property
    def theme(self):
        if "theme" in self.traces:
            return self.traces["theme"]
        return THEMES[(self.seed // 2 + METHODS.index(self.method)) % len(THEMES)]

    def rng(self, stage):
        return np.random.default_rng([self.seed, stage])

    def trace(self, points, radius, level, rise, section="sail", **opts):
        s = Stroke(
            np.asarray(points, float).tolist(), float(radius), int(level), float(rise), section, **opts
        )
        self.strokes.append(s)
        return s

    def load(self, xy, r, level, rng, kind=None, *, first=0, scale=1.0, tags=()):
        """Concentrate the roof around a single point. The load can start on a ledge."""
        kind = kind or rng.choice(
            ["needle", "bell", "lantern", "dome", "spire"], p=[0.24, 0.25, 0.13, 0.14, 0.24]
        )
        relative = {
            "needle": 2.78,
            "bell": 1.65,
            "lantern": 1.4,
            "dome": 1.16,
            "spire": 2.16,
            "parapet": 0.25,
            "ogee": 1.63,
            "hood": 1.38,
            "petal": 1.54,
        }[kind]
        power = float(rng.choice([2.0, 2.0, 2.12, 2.65, 7.4, 10.0]))
        if kind in ("lantern", "dome"):
            power = 2.0
        return self.trace(
            [xy],
            r,
            level,
            r * relative * rng.uniform(0.89, 1.14) * scale,
            str(kind),
            first=first,
            power=power,
            eaves=min(10.0, r * 0.27 + 2.3),
            twist=float(rng.uniform(-1.0, 1.0)),
            tags=tags,
        )

    def fit(self):
        """Keep all proposals in the sculpture with room for eaves and finials."""
        for s in self.strokes:
            limit = min(6, int((344 - self.z - s.lift) // H))
            s.level = min(s.level, limit)
            s.first = min(s.first, s.level - 1)
            reserve = 324 if s.section == "lantern" else 349
            s.rise = max(6.0, min(reserve - self.z - H * s.level - s.lift, s.rise))
            if s.field is None:
                skew = 1.32 if s.angle and s.power > 3 else 1
                margin = skew * (s.radius * (1 + abs(s.taper)) + s.eaves) + 12 + np.linalg.norm(s.drift)
                pts = np.clip(np.asarray(s.path), margin, 2 * C - margin)
                if len(pts) > 1:
                    valid = np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > 0.5]
                    pts = pts[valid] if valid.sum() > 1 else pts[[0, -1]]
                s.path = pts.tolist()
                if len(pts) > 1 and np.linalg.norm(pts[0] - pts[-1]) < 2:
                    # Translate a short compressed crest back toward the center.
                    a = np.array(s.path[0])
                    inward = unit(np.array([C, C]) - a)
                    s.path = [(a + inward * 9).tolist(), a.tolist()]


def turn(v):
    return np.array([-v[1], v[0]])


def bowed(a, b, drift):
    a, b = np.asarray(a), np.asarray(b)
    side = turn(unit(b - a))
    return [a, a * 0.64 + b * 0.36 + side * drift, a * 0.27 + b * 0.73 + side * drift * 0.76, b]


def design(method="fork", seed=1, site="knoll"):
    from . import planners

    if method not in METHODS or site not in SITES:
        raise ValueError((method, site))
    if method == "crag":
        from .littoral import coast
        from .citadel import plan_on

        return plan_on(coast(seed))
    if method == "calyx":
        from .calyx import inflorescence

        return inflorescence(seed)[0]
    plan = Plan(method, seed, site)
    getattr(planners, method)(plan)
    plan.fit()
    return plan
