"""Plan-only paired experiment. Run python -m planners.growth_bench from Sylva."""

from collections import Counter
import csv
from itertools import combinations, permutations
from math import dist, hypot
from pathlib import Path
from statistics import mean

from environment import make_site
from planners import growth, search, relax
from schema import PROGRAMS


METHODS = dict(growth=growth, search=search, relax=relax)
CASES = (
    ("tree", "smith"),
    ("cliff", "smith"),
    ("flower", "smith"),
    ("cave", "smith"),
    ("co", "smith"),
    ("tree", "inn"),
    ("tree", "post"),
)


def graph_key(edges, n):
    """A canonical graph rooted at the lift, ignoring pod order, task names and geometry."""
    candidates = []
    for ids in permutations(range(n)):
        labels = ids + (-1,)
        candidates.append(sorted(tuple(sorted((labels[i], labels[j]))) for i, j in edges))
    return ",".join(f"{a}>{b}" for a, b in min(candidates))


def group_key(pods, program):
    """Give each job the same labels for its entrance, mandatory pair and solo station."""
    roles = {name: "P" for name in program.pairs[0]}
    roles[program.tasks[0]] = "E"
    groups = []
    for pod in pods:
        roles_here = {roles.get(task, "S") for task in pod.tasks if task in program.tasks}
        if roles_here:
            groups.append("".join(sorted(roles_here)))
    return "/".join(sorted(groups))


def inspect_layout(site, program, layout):
    pods, edges = layout.pods, layout.edges
    n = len(pods)
    errors = []
    if not 2 <= n <= 4:
        errors.append("pod count")
    tasks = Counter(t for p in pods for t in p.tasks)
    if any(tasks[t] != 1 for t in program.tasks):
        errors.append("workstation count")
    if set(tasks) - set(program.tasks) - {"barrel", "chest", "flowers"}:
        errors.append("unknown task")
    for a, b in program.pairs:
        if not any({a, b} <= set(p.tasks) for p in pods):
            errors.append("split pair")
    rooms = [(float(p.x), float(p.y)) for p in pods]
    centers = rooms + [site.lift]
    for i, p in enumerate(pods):
        if not 1 <= len(p.tasks) <= 3 or not (0, 19, 22, 26)[len(p.tasks)] <= p.r <= 31:
            errors.append("radius/capacity")
        if sum(t not in program.tasks for t in p.tasks) > 1:
            errors.append("extras")
        if site.clear(p.x, p.y) < p.r + 4 or dist(rooms[i], site.lift) < p.r + 21:
            errors.append("site/lift spacing")
        if not (p.rise in (0, 1, 2) and 2 <= p.p <= 3.6 and hypot(*p.lean) <= 8):
            errors.append("shape")
        if p.roof not in ("bell", "petal", "spire", "hood"):
            errors.append("roof")
    for i, j in combinations(range(n), 2):
        if dist(rooms[i], rooms[j]) < pods[i].r + pods[j].r + 9:
            errors.append("pod spacing")
    seen = {-1}
    if len(set(tuple(sorted(e)) for e in edges)) != len(edges):
        errors.append("duplicate edge")
    for _ in pods:
        for a, b in edges:
            if a == b or not (-1 <= a < n and -1 <= b < n):
                raise ValueError("invalid edge")
            if {a, b} & seen:
                seen.update((a, b))
    if len(seen) != n + 1:
        errors.append("disconnected")
    length = sum(dist(centers[i], centers[j]) for i, j in edges)
    return dict(
        error=", ".join(sorted(set(errors))),
        rooms=n,
        total_length=round(length, 2),
        graph=graph_key(edges, n),
        grouping=group_key(pods, program),
        edges=" ".join(f"{a}>{b}" for a, b in edges),
        tasks="/".join("+".join(p.tasks) for p in pods),
        centers=" ".join(f"{x:.3f},{y:.3f}" for x, y in rooms),
        radii=" ".join(str(p.r) for p in pods),
    )


def benchmark():
    rows = []
    for seed in range(1, 13):
        for habitat, job in CASES:
            for method, planner in METHODS.items():
                site = make_site("tree", seed, True) if habitat == "co" else make_site(habitat, seed)
                row = dict(method=method, seed=seed, site=habitat, job=job)
                try:
                    layout = planner.plan(site, PROGRAMS[job], seed)
                    row.update(inspect_layout(site, PROGRAMS[job], layout))
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__} {exc}"
                rows.append(row)
    fields = "method seed site job error rooms total_length graph grouping edges tasks centers radii".split()
    with Path(__file__).with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def moved(a, b):
    """Do they differ even after optimally matching unordered room centers?"""
    x, y = [[tuple(map(float, p.split(","))) for p in row["centers"].split()] for row in (a, b)]
    return len(x) != len(y) or all(max(map(dist, x, order)) > 8 for order in permutations(y))


def report(rows):
    for method in METHODS:
        subset = [r for r in rows if r["method"] == method]
        for row in subset:
            if row["error"]:
                print(row)
        good = [r for r in subset if not r["error"]]
        print("rooted bridge graphs", Counter(r["graph"] for r in good))
        for n in (2, 3, 4):
            lengths = [r["total_length"] for r in good if r["rooms"] == n]
            if lengths:
                print(n, "rooms, mean length", round(mean(lengths), 1))
        for case in [None, *CASES]:
            data = [r for r in good if not case or (r["site"], r["job"]) == case]
            if data:
                print(
                    method,
                    case,
                    len(data),
                    Counter(r["rooms"] for r in data),
                    round(mean(r["total_length"] for r in data), 1),
                    Counter(r["grouping"] for r in data),
                    len(set(r["graph"] for r in data)),
                )
        plans = {(r["seed"], r["site"], r["job"]): r for r in good}
        for case in [("tree", "inn"), ("tree", "post"), ("co", "smith")]:
            pairs = [
                (plans[s, "tree", "smith"], plans[(s, *case)])
                for s in range(1, 13)
                if (s, "tree", "smith") in plans and (s, *case) in plans
            ]
            print(
                case,
                len(pairs),
                {k: sum(a[k] != b[k] for a, b in pairs) for k in ["rooms", "grouping", "graph"]},
                "moved",
                sum(moved(a, b) for a, b in pairs),
                "moved at same count",
                sum(moved(a, b) and a["rooms"] == b["rooms"] for a, b in pairs),
            )


if __name__ == "__main__":
    report(benchmark())
