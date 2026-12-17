"""Typed interaction graphs compiled in the Tinkalune grammar lab.

A vertex reserves somewhere to stand and a rigid piece of furniture in reach.
Its adjacent vertices request clear footpaths. None of the nodes has a room
volume or knows how to draw a roof.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from functools import lru_cache
import json
import numpy as np

from .volume import ROOT, polar


@dataclass(frozen=True)
class Fixture:
    label: str
    half: int
    back: int
    height: int
    importance: float = 1.0


# extents from the socket origin in the object's local right, forward, up
KIT = {
    "Entrance": Fixture("入口", 0, 0, 0, 0.6),
    "Counter": Fixture("前台", 14, 5, 16, 1.2),
    "Anvil": Fixture("铁砧", 8, 5, 12, 1.55),
    "Furnace": Fixture("锻炉", 13, 9, 30, 2.4),
    "Bellows": Fixture("鼓风机", 10, 6, 16, 1.1),
    "Showcase": Fixture("陈列架", 12, 5, 19),
    "Water": Fixture("水槽", 10, 8, 10),
    "Bench": Fixture("长凳", 13, 5, 11),
    "Desk": Fixture("书桌", 13, 6, 17),
    "Shelf": Fixture("货柜", 13, 5, 24),
    "Crates": Fixture("货箱", 10, 7, 15),
    "Garden": Fixture("药草圃", 14, 8, 23),
}

# Preferred step counts between stations before the footprint is chosen.
LENGTHS = {
    ("Entrance", "Counter"): 35,
    ("Counter", "Anvil"): 54,
    ("Anvil", "Furnace"): 32,
    ("Furnace", "Bellows"): 26,
    ("Counter", "Desk"): 67,
    ("Water", "Garden"): 42,
    ("Garden", "Desk"): 61,
    ("Desk", "Shelf"): 40,
    ("Counter", "Showcase"): 44,
}


@dataclass(frozen=True)
class Brief:
    source: str
    seed: int
    nodes: tuple[str, ...]
    edges: tuple[tuple[int, int], ...]
    ids: tuple[int, ...]

    @property
    def furniture(self):
        return [KIT[t] for t in self.nodes]

    def rest(self):
        def length(a, b):
            return LENGTHS.get((a, b), LENGTHS.get((b, a), 42))

        return np.asarray([length(self.nodes[a], self.nodes[b]) for a, b in self.edges], np.float32)

    def as_dict(self):
        return dict(
            source=self.source,
            seed=self.seed,
            nodes=self.nodes,
            edges=self.edges,
            ids=self.ids,
            rest=self.rest().tolist(),
        )


@lru_cache(maxsize=16)
def corpus(source):
    base = ROOT / "rules" / source
    compiled = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
    text = base.with_suffix(".grammar").read_text(encoding="utf-8")
    if compiled["grammar"] != hashlib.sha256(text.encode()).hexdigest():
        raise ValueError(
            f"Grammar changed. Rebuild with node --experimental-transform-types studies/graph.mjs {source}"
        )
    return compiled["graphs"]


def request(seed, source="smith"):
    samples = corpus(source)
    row = samples[seed % len(samples)]
    if row["nodes"][0] != "Entrance" or not all(k in KIT for k in row["nodes"]):
        raise ValueError("Incomplete or unknown furniture kit")
    return Brief(
        source,
        row["seed"],
        tuple(row["nodes"]),
        tuple(tuple(pair) for pair in row["edges"]),
        tuple(row["ids"]),
    )


@dataclass
class Layout:
    brief: Brief
    pos: np.ndarray  # first pair is the standing point, the last value a heading in radians
    cost: float
    components: dict

    @property
    def feet(self):
        return self.pos[:, :2]

    @property
    def forward(self):
        return polar(self.pos[:, 2])

    @property
    def centers(self):
        reach = np.array([6 + f.back for f in self.brief.furniture])
        reach[0] = 0
        return self.feet + reach[:, None] * self.forward

    def records(self, z):
        records = []
        for i, f in enumerate(self.brief.furniture):
            node = self.brief.nodes[i]
            records.append(
                dict(
                    id=self.brief.ids[i],
                    role=node,
                    name=f.label,
                    stand=[*self.feet[i].astype(int).tolist(), z],
                    look=self.forward[i].round(7).tolist(),
                    socket=[*self.centers[i].round(4).tolist(), z + 1],
                    size=[f.half * 2 + 1, f.back * 2 + 1, f.height],
                )
            )
        return dict(
            graph=self.brief.as_dict(), anchors=records, score=round(self.cost, 5), terms=self.components
        )
