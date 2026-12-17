"""Grow inhabited boughs. Each new pod consumes light and competes for the next branch."""

import numpy as np
from scipy.spatial.distance import cdist

from schema import Layout, Pod

MIN_RADIUS = (0, 19, 22, 26)


def _affinity(program, a, b):
    return sum(w for i, j, w in program.relations if (i in a and j in b) or (i in b and j in a))


def _families(program):
    """Close over mandatory working pairs before any task can leave the lift."""
    groups = [(t,) for t in program.tasks]
    for a, b in program.pairs:
        left, right = (next(g for g in groups if t in g) for t in (a, b))
        if left != right:
            groups[groups.index(left)] = left + right
            groups.remove(right)
    return groups


def _light(site, rng):
    """Scattered sun patches over buildable ground, with diffuse light between patches."""
    space = np.argwhere(site.field >= MIN_RADIUS[1] + 4)
    if not len(space):
        raise ValueError("No clear ground for a room")
    centers = space[rng.integers(len(space), size=rng.integers(3, 7))]
    # A growing host can reach into open air. A static host attracts us to existing supports.
    if site.anchors and not site.co:
        anchors = rng.permutation(site.anchors)
        centers = np.vstack([centers, anchors[:3]])
    patches = rng.normal(centers[:, None], 14, (len(centers), 160, 2)).reshape(-1, 2)
    diffuse = space[rng.integers(len(space), size=540)] + rng.uniform(-0.5, 0.5, (540, 2))
    points = np.vstack([patches, diffuse])
    points = points[np.all((points > 23) & (points < 232), axis=1)]
    points = points[site.field[tuple(np.rint(points).astype(int).T)] >= 23]
    return points


def _pull(delta, distance):
    """Circular kernel density. Interpolate votes to keep growth directions continuous."""
    angle = np.arctan2(delta[:, 1], delta[:, 0])
    phase = np.rint(angle * (48 / (2 * np.pi))).astype(int) % 48
    bins = np.bincount(phase, weights=1 / (1 + (distance / 125) ** 2), minlength=48)
    kernel = np.exp(14 * (np.cos(np.arange(48) * (2 * np.pi / 48)) - 1))
    density = np.convolve(np.tile(bins, 2), kernel)[48:96]
    return np.interp(angle, np.arange(48) * (2 * np.pi / 48), density, period=2 * np.pi)


def _directions(parent, edges, centers):
    for a, b in edges:
        if parent in (a, b):
            delta = centers[b if parent == a else a] - centers[parent]
            yield delta / np.linalg.norm(delta)


def _sprout(site, program, rng, points, pods, edges, pending):
    """Each point votes at its nearest living node, except the lift after rooting."""
    centers = np.array([(p.x, p.y) for p in pods] + [site.lift])
    radii = np.array([p.r for p in pods] + [13])
    dist = cdist(points, centers)
    cap = np.minimum(site.field[tuple(np.rint(points).astype(int).T)] - 5, (dist - radii - 11).min(axis=1))
    owner = np.argmin(dist[:, :-1], axis=1) if pods else np.full(len(points), -1)
    best = None
    for parent in range(len(pods)) if pods else [-1]:
        sel = (owner == parent) & (cap >= MIN_RADIUS[1])
        if not sel.any():
            continue
        q, d, room = points[sel], dist[sel, parent], cap[sel]
        delta = q - centers[parent]
        v = delta / d[:, None]
        votes = _pull(delta, d)
        # Check line of sight for the full width of the bridge and keep doorways separate.
        spine = centers[parent] + delta[:, None] * np.linspace(0, 1, 36)[None, :, None]
        clear = site.field[tuple(np.rint(spine).astype(int).transpose(2, 0, 1))].min(axis=1)
        legal = (clear >= 11) & (d <= 96)
        for a, b in edges:
            span = centers[b] - centers[a]
            t = np.clip(((q - centers[a]) @ span) / (span @ span), 0, 1)
            separation = np.linalg.norm(q - centers[a] - t[:, None] * span, axis=1)
            room = np.minimum(room, separation - 10)
        for old in _directions(parent, edges, centers):
            legal &= (v @ old) < 0.53

        for family in pending if pods else pending[:1]:
            affinity = _affinity(program, family, pods[parent].tasks) if pods else 0
            minimum = MIN_RADIUS[len(family)]
            traffic = _affinity(program, family, set(program.tasks) - set(family))
            target = min(31, minimum + rng.uniform(0.5, 5) + 0.92 * traffic)
            radius = np.minimum(target, room).astype(int)
            gap = d - radii[parent] - radius
            # The branch that receives the most light competes with short routes and
            # work that benefits from a neighbouring room. Exposed spans can grow longer.
            strength = votes**0.65 * (1 + 0.25 * affinity)
            reach = rng.uniform(13, 35) + (9 if site.co else 0) - 2 * affinity
            strength *= np.exp(-np.abs(gap - max(12, reach)) / 35)
            strength *= np.clip(1 - 0.08 * (target - radius), 0.4, 1)
            strength *= 0.80 + 0.20 * np.abs(v[:, 0])
            strength *= rng.uniform(0.91, 1.09, len(q))
            strength[~legal | (radius < minimum)] = -1
            i = int(strength.argmax())
            if strength[i] > 0 and (best is None or strength[i] > best[0]):
                best = (
                    float(strength[i]),
                    parent,
                    family,
                    q[i],
                    int(radius[i]),
                    int(room[i]),
                    v[i],
                    round(float(votes[i]), 1),
                )
    return best


def _buds(site, points, pods, edges):
    """Residual light can draw out a small ornament after all work is housed."""
    centers = np.array([(p.x, p.y) for p in pods] + [site.lift])
    buds = []
    if not len(points):
        return buds
    dist = cdist(points, centers)
    for i, pod in enumerate(pods):
        sel = (dist.argmin(axis=1) == i) & (dist[:, i] < 95)
        if not sel.any():
            continue
        delta, d = points[sel] - centers[i], dist[sel, i]
        v = delta / d[:, None]
        vote = _pull(delta, d)
        for old in _directions(i, edges, centers):
            vote[v @ old > 0.48] = 0
        tip = np.rint(centers[i] + v * (pod.r + 10)).astype(int)
        valid = np.all((tip > 6) & (tip < 249), axis=1)
        valid &= site.field[tuple(np.clip(tip, 0, 255).T)] >= 7
        vote[~valid] = 0
        if vote.max() > 5:
            buds.append((i, *v[vote.argmax()].tolist()))
    return buds


def _grow(site, program, rng):
    points = _light(site, rng)
    pending = _families(program)
    pods, edges = [], []
    notes = {"light": len(points), "growth": []}
    while pending:
        winner = _sprout(site, program, rng, points, pods, edges, pending)
        if winner is None:
            return None
        _, parent, family, pos, r, cap, direction, votes = winner
        pending.remove(family)
        # If a strongly related task fits on the same broad bough, it can stay here.
        if pending and (pods or len(pending) > 1):
            other = max(pending, key=lambda g: _affinity(program, family, g))
            bond = _affinity(program, family, other)
            size = len(family + other)
            if size <= 3 and cap >= MIN_RADIUS[size] and rng.random() < 0.12 * bond:
                family += other
                pending.remove(other)
                r = max(r, MIN_RADIUS[size])

        # Larger working groups carry more mass below deck. Narrow outer shoots bend
        # further in the direction of growth. Leave extra room for squarer corners.
        rise = min(2, len(family) - 1 + int(rng.random() < 0.32))
        power = min(rng.uniform(2.15, 3.5), 2 + 0.24 * (cap - r))
        lean = direction * rng.uniform(3, 8) * (19 / r)
        roof = str(rng.choice(("spire", "petal") if r < 23 else ("bell", "hood")))
        edges.append((parent, len(pods)))
        pods.append(Pod(*pos.tolist(), r, family, roof, rise, power, tuple(lean.tolist())))
        alive = np.linalg.norm(points - pos, axis=1) >= r + MIN_RADIUS[1] + 11
        notes["growth"].append({"parent": parent, "votes": votes, "consumed": int((~alive).sum())})
        points = points[alive]
    notes["buds"] = _buds(site, points, pods, edges)
    return Layout(pods, edges, notes)


def plan(site, program, seed):
    rng = np.random.default_rng([seed, 861])
    for attempt in range(12):
        layout = _grow(site, program, rng)
        if layout:
            layout.notes["attempts"] = attempt + 1
            return layout
    raise ValueError(f"Growth stalled at {site.kind} {site.seed}, {program.kind} seed {seed}")
