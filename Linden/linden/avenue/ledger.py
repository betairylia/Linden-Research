"""Draw a day of trade on an open curve before deciding where any wall goes."""

from __future__ import annotations

from dataclasses import dataclass
from math import tau

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..fixtures import asset
from ..port.spine import coords
from ..port.stalls import display

# Public tasks occupy continuous frontage. A large reservation may acquire
# several roof crests; a cluster of small ones may share a single vault.
BUSINESS = {
    "bindery": ("Desk", "Shelf", "Counter", "Bench"),
    "tea": ("tea", "Water", "Bench", "Crates"),
    "herbs": ("Garden", "Water", "Shelf", "Desk"),
    "post": ("tickets", "Crates", "Desk", "Shelf"),
    "silk": ("Showcase", "Counter", "Crates", "Bench"),
    "bells": ("Anvil", "Showcase", "Bench", "Counter"),
    "home": ("Bench", "Desk", "Shelf"),
    "chime": ("Chime", "Desk", "Bench"),
}


def object_for(role):
    if role == "Chime":
        from ..city.chime import chimes

        return chimes()
    return display(role) if role in ("tea", "tickets") else asset(role)


@dataclass(frozen=True)
class Order:
    trade: str
    item: str
    pitch: float
    depth: float
    loft: float
    crowded: float


def trade(rng, name=None):
    if not name:
        name = str(rng.choice(("bindery", "tea", "herbs", "post", "silk", "bells")))
    for item in BUSINESS[name][: rng.choice([1, 2, 2, 2, 3, 3, 4])]:
        w, d, h = object_for(item).shape
        yield Order(
            name,
            item,
            w + rng.uniform(25, 43),
            27 + 1.72 * d + rng.uniform(7, 24),
            h + rng.uniform(14, 24),
            rng.random(),
        )


def remap(x, period):
    return (x + period * 0.5) % period - period * 0.5


def sample(period, value, table):
    u = (np.asarray(value) % period) * (len(table) / period)
    i = np.floor(u).astype(int)
    return table[i % len(table)] * (i + 1 - u) + table[(i + 1) % len(table)] * (u - i)


@dataclass
class Way:
    radius: float
    angle: np.ndarray
    frequency: np.ndarray
    amplitude: np.ndarray
    phase: np.ndarray
    well: float

    @property
    def pitch(self):
        return self.radius + 22.0

    @property
    def around(self):
        return tau * self.pitch

    @property
    def mouths(self):
        return self.angle * self.pitch

    def near_mouth(self, s):
        return np.min(abs(remap(np.asarray(s)[..., None] - self.mouths, self.around)), axis=-1)

    def lane(self, s):
        t = np.asarray(s) / self.pitch
        w = self.radius
        for n, a, b in zip(self.frequency, self.amplitude, self.phase):
            w = w + a * np.cos(t * n + b)
        return w

    def inside(self, s):
        return np.maximum(self.well, self.lane(s) - 21.0 - 3.7 * np.cos(4 * s / self.pitch + self.phase[0]))

    def polar(self, s, r, h=0.0):
        a = np.asarray(s) / self.pitch
        return coords(np.cos(a) * r, np.sin(a) * r, h)

    def at(self, s, offset=0.0, h=0.0):
        return self.polar(s, self.lane(s) + offset, h)

    def chart(self, xy):
        x, y = np.moveaxis(xy, -1, 0)
        return np.arctan2(y, x) * self.pitch, np.hypot(x, y)


def street(seed, exits, radius, well=0.0):
    """The well reserves space through the floor for a trunk or a stair."""
    rng = np.random.default_rng([seed, 6183])
    a = np.sort(np.asarray(exits) % tau)
    if not a.size or radius < 48 or radius < well + 26:
        raise ValueError("No clear circuit around the trunk")
    # Bounded derivatives keep rigid shop fittings off the shoulders.
    rates = np.array([1, 2, 3, 5])
    amps = rng.dirichlet([1.2, 2, 1, 0.54]) * rng.uniform(0.26, 0.62) * radius / rates
    amps *= min(1.0, (radius - well - 22) / amps.sum())
    return Way(radius, a, rates, amps, rng.uniform(0, tau, len(rates)), well)


@dataclass
class Run:
    first: float
    last: float
    centers: np.ndarray
    orders: list[Order]
    inset: float

    @property
    def length(self):
        return self.last - self.first

    def local(self, s, road):
        return remap(s - 0.5 * (self.first + self.last), road.around) + 0.5 * self.length

    def depth(self, s):
        # A soft average in front of each work surface, shared between
        # neighbors. Moving one workbench changes both sides of the seam.
        weight = np.exp(-0.5 * ((np.asarray(s)[..., None] - self.centers) / 30.0) ** 2)
        vals = np.array([q.depth for q in self.orders])
        return np.sum(vals * weight, axis=-1) / np.maximum(1e-16, weight.sum(axis=-1))


@dataclass
class Plan:
    seed: int
    way: Way
    runs: list[Run]
    outer: np.ndarray
    style: str
    theme: str
    start: float
    end: float
    lead: int

    @property
    def span(self):
        return self.end - self.start

    @property
    def open(self):
        return self.span < self.way.around - 0.01

    def linear(self, s):
        return self.start + (s - self.start) % self.way.around

    def taper(self, s):
        if not self.open:
            return 0.0
        x = self.linear(s) - self.start
        u = np.minimum(x, self.span - x)
        return 1 - np.sqrt(np.maximum(0.0, 1 - np.maximum(0, 1 - u / 18) ** 2))

    def edge(self, s):
        raw = sample(self.way.around, s, self.outer)
        return raw - 0.48 * (raw - self.way.inside(s)) * self.taper(s)

    def inner(self, s):
        raw = self.way.inside(s)
        return raw + 0.48 * (sample(self.way.around, s, self.outer) - raw) * self.taper(s)

    def outside(self, s, h=0.0, move=0.0):
        return self.way.polar(s, self.edge(s) + move, h)

    def corners(self):
        return self.outside(self.way.mouths)


def assign(way, seed, *, commerce=None, density=0.89):
    rng = np.random.default_rng([seed, 6184])
    gates = way.mouths
    # Keep the swept approach to a bridge clear. The width is measured
    # along the actual inside edge of the frontage, not an abstract angle.
    clearance = 23.0 * np.maximum(1.0, way.pitch / (way.lane(gates) + 16.0))
    starts = gates + clearance
    stops = np.roll(gates - clearance, -1)
    stops[-1] += way.around
    bars = []
    # Fill long opportunities first so the requested activity gets the
    # least constrained frontage. Allow some uninterrupted views.
    for i in np.argsort(starts - stops):
        start = starts[i]
        remaining = stops[i] - start
        while remaining > 47:
            items = list(trade(rng, commerce if not bars else None))
            if bars and remaining > 103 and rng.random() > density:
                gap = rng.uniform(34.0, min(remaining - 43, 90))
                start += gap
                remaining -= gap
            while len(items) > 1 and sum(q.pitch for q in items) > remaining * 1.07:
                items.pop()
            if bars and remaining < 57 and rng.random() > 0.55:
                break
            width = min(remaining, sum(q.pitch for q in items))
            rest = remaining - width
            if rest < 55:
                free = rest * rng.uniform(0.08, 0.96)
                start += free * rng.random()
                width += rest - free
            edge = np.cumsum([0.0, *[q.pitch for q in items]])
            x = start + edge * width / edge[-1]
            bars.append(Run(start, start + width, (x[:-1] + x[1:]) / 2, items, rng.uniform(19, 26)))
            if rest < 55:
                break
            start += width + rng.choice([3.0, 6.0, 12.0, 23.0])
            remaining = stops[i] - start
    return sorted(bars, key=lambda run: run.first)


def outline(way, bars):
    """The outside of the foundation is the union of activity margins."""
    n = round(way.around * 3)
    s = np.arange(n) * way.around / n
    k = way.lane(s)
    apron = k + 26.0
    for bar in bars:
        u = bar.local(s, way)
        dx = np.maximum(0.0, np.maximum(-u, u - bar.length))
        active = dx < 57
        t = bar.first + np.clip(u[active], 0, bar.length)
        # Deck follows the deep shop counter and falls away outside it.
        occupied = k[active] + bar.inset + bar.depth(t)
        apron[active] = np.maximum(apron[active], occupied + 14.0 - 0.039 * dx[active] ** 2)
    # At the gangway the floor must meet a plane across its entire width.
    # Extend narrow plots gently, so no tooth of rail clips the landing.
    apron = gaussian_filter1d(apron, 5.0 * n / way.around, mode="wrap")
    for gate in way.mouths:
        v = abs(remap(s - gate, way.around))
        radius = sample(way.around, gate, apron)
        cut = radius / np.cos(np.minimum(0.5, v / way.pitch))
        w = np.clip((v - 11.0) / 10.0, 0, 1)
        apron = apron + (cut - apron) * (1 - w * w * (3 - 2 * w))
    return apron


def service(way, bars, seed, commerce, share, circuit):
    """Take orders, starting at one busy frontage, and stop when served.

    The remaining gaps are potential views. Drop one section of street
    only when all requested landings and service points stay connected.
    """
    rng = np.random.default_rng([seed, 6252])
    weight = np.array(
        [
            max(o.crowded for o in b.orders)
            + 0.24 * np.log(len(b.orders))
            + 2 * int(commerce == b.orders[0].trade)
            for b in bars
        ]
    )
    center = np.array([(b.first + b.last) * 0.5 for b in bars])
    main = np.argmax(weight)
    fall = abs(remap(center - center[main], way.around))
    order = np.argsort(fall - rng.uniform(14, 69) * weight)
    total = sum(b.length for b in bars)
    chosen = {int(main)}
    needs = total * share - bars[main].length
    for other in order:
        if other in chosen:
            continue
        if needs < bars[other].length * 0.45:
            break
        chosen.add(int(other))
        needs -= bars[other].length
    selected = [bars[i] for i in sorted(chosen)]
    head = sorted(chosen).index(main)
    lo, hi = 0, way.around
    if not circuit:
        # Form the complement of the union of route and shop reservations.
        takes = [(b.first - 27, b.last + 27) for b in selected]
        takes.extend((s - 43, s + 43) for s in way.mouths)
        candidates = []
        for a, b in takes:
            # Skip a point already covered by another reservation.
            gaps = np.array([(x - b) % hi for x, y in takes])
            if all(((b - x) % hi) >= y - x - 1e-6 for x, y in takes):
                candidates.append((gaps.min(), b))
        if candidates:
            gap, finish = max(candidates)
            if gap > 39:
                lo = (finish + gap) % hi
                hi = lo + hi - gap
    return selected, head, lo, hi


def market(
    seed,
    exits=(-1.67, 0.46, 2.9),
    radius=83.0,
    *,
    well=0.0,
    commerce=None,
    density=0.89,
    style=None,
    theme=None,
    share=None,
    circuit=False,
):
    way = street(seed, exits, radius, well)
    bars = assign(way, seed, commerce=commerce, density=density)
    if not bars:
        raise ValueError("No street frontage left after fitting the bridges")
    rng = np.random.default_rng([seed, 6185])
    if share is None:
        share = np.random.default_rng([seed, 6249]).uniform(0.28, 0.99)
    bars, lead, lo, hi = service(way, bars, seed, commerce, share, circuit)
    return Plan(
        seed,
        way,
        bars,
        outline(way, bars),
        style or str(rng.choice(["lantern", "wing", "garden", "steeple"])),
        theme or str(rng.choice(["lagoon", "oxblood", "juniper", "iris"])),
        lo,
        hi,
        lead,
    )
