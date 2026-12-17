"""Scene grammar shared by the three planners. All distances in voxels."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Program:
    kind: str
    tasks: tuple[str, ...]
    relations: tuple[tuple[str, str, float], ...]
    pairs: tuple[tuple[str, str], ...]


PROGRAMS = {
    "smith": Program(
        "smith",
        ("counter", "forge", "anvil", "bellows"),
        (("forge", "bellows", 5), ("forge", "anvil", 4), ("counter", "anvil", 1)),
        (("forge", "bellows"),),
    ),
    "inn": Program(
        "inn",
        ("counter", "bed", "table", "stove"),
        (("counter", "table", 3), ("table", "stove", 5), ("bed", "counter", 1)),
        (("table", "stove"),),
    ),
    "post": Program(
        "post",
        ("desk", "mail", "sacks", "table"),
        (("desk", "mail", 4), ("mail", "sacks", 5), ("desk", "table", 2), ("table", "sacks", 3)),
        (("mail", "sacks"),),
    ),
}

# Strict ablation: quadruple only forge-to-anvil traffic. Keep identity and all assets.
PROGRAMS["rush"] = replace(
    PROGRAMS["smith"],
    relations=tuple(
        (a, b, w * 4 if (a, b) == ("forge", "anvil") else w) for a, b, w in PROGRAMS["smith"].relations
    ),
)


@dataclass
class Pod:
    x: float
    y: float
    r: int
    tasks: tuple[str, ...]
    roof: str = "bell"
    rise: int = 0
    p: float = 2.0
    lean: tuple[float, float] = (0.0, 0.0)


@dataclass
class Layout:
    pods: list[Pod]
    edges: list[tuple[int, int]]
    notes: dict
