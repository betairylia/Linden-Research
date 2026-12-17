"""Check the filmed journey against space and test clearance at a rising gate."""

import json
from dataclasses import dataclass

import numpy as np

from linden.ferry import WALKABLE
from linden.passage import walk
from linden.port.harbor import Harbor
from linden.port.travel import Trip
from linden.traveller import costume
from linden.world import World

from .concourse import OUT
from .departure import DURATION, vantage
from .ports import options, serialize


def windows(h):
    """Crop the undisturbed landing at the gate. Change one thing, grille height."""
    t = h.terminal
    d = t.dock
    source = h.stage.copy()
    d.install(source)
    # Both landing marks are on the pier before the hinge plane.
    lo = t.pivot - [67, 93, 12]
    pier = World(160)
    pier.banks = source.banks.copy()
    pier.stamp(source.patch(lo, [134, 93, 98]), [0, 0, 0], None)
    marks = t.pivot + np.array([[0, -54, 0], [0, -14, 0]]) - lo
    scans = {}
    for k in range(25):
        w = pier.copy()
        p = d.board.grille(k / 24)
        w.stamp(p.a, p.low + t.pivot - lo)
        for height in (12, 15, 18, 20, 22, 24, 25, 26, 29):
            r = walk(w, marks[0], materials=WALKABLE, height=height)
            j, miss = r.nearest(marks[1])
            scans.setdefault(height, []).append(len(r.path(j)) - 1 if miss == 0 else None)
    return scans


@dataclass
class Permit:
    landing: int
    ticket: int | None = None
    entered: bool = False
    checked: bool = False

    def issue(self, trip, at):
        if np.any(np.rint(at) != trip.keys["tickets"]) or self.ticket is not None:
            return False
        self.ticket = self.landing
        return True

    def command(self, arrival, length):
        if arrival < 1:
            return 0.0
        if self.ticket != self.landing and not self.entered:
            return min(0.77, length)
        return float(length)

    def cross(self, arrival, opening, lift):
        if self.entered or min(arrival, opening, lift) < 1 or self.ticket != self.landing:
            return False
        self.entered = True
        return True

    def submit(self, trip, at):
        if not self.entered or self.checked or np.any(np.rint(at) != trip.keys["desk"]):
            return False
        self.ticket = None
        self.checked = True
        return True


def gate_trial(h, trip):
    t = h.terminal
    results = []
    for source in ["miss", "different", "issue"]:
        permit = Permit(t.route.hall)
        if source == "different":
            permit.ticket = t.route.hall + 1
        elif source == "issue":
            permit.issue(trip, trip.at(17.97)[0])
        pos = permit.command(1, 1)
        w = h.stage.copy()
        t.lift.put(w, t.lift.span)
        t.dock.arrive(w, t=pos)
        at = walk(w, trip.keys["wait"], materials=WALKABLE)
        q, err = at.nearest(trip.keys["desk"])
        results.append(dict(test=source, phase=pos, approach=len(at.path(q)) - 1 if err == 0 else None))
    return results


def run(h, trip, times):
    """The moving passenger is checked even in shots from their own eyes."""
    t = h.terminal
    a, gate, theta = trip.dock(times)
    lo = trip.keys["lower"]
    hi = trip.keys["upper"]
    key = Permit(t.route.hall)
    events = []
    poses = [trip.at(k) for k in times]
    ride = trip.car(times)
    for j, (k, (pos, look, gait)) in enumerate(zip(times, poses)):
        if 0 < ride[j] < t.lift.span:
            if not np.array_equal(pos, lo + [0, 0, ride[j]]):
                raise ValueError("Left lift in motion")
        if k >= 17.77 and key.ticket is None and not key.entered:
            if not key.issue(trip, pos):
                raise ValueError("No customer at ticket window")
            events.append(["ticket", float(k)])
        if gate[j] != key.command(a[j], gate[j]):
            raise ValueError("Door opened before boarding")
        if not key.entered and pos[1] >= t.pivot[1] - 38:
            if not key.cross(a[j], *t.dock.board.phase(gate[j])):
                raise ValueError("Crossed closed gate")
            events.append(["cross", float(k)])
        if k >= 39.5 and not key.checked:
            if not key.submit(trip, pos):
                raise ValueError("Ticket not on desk")
            events.append(["check", float(k)])
        if k >= 39.4 and pos[1] < trip.keys["board"][1]:
            raise ValueError("Left vessel before departure")
    assert key.checked
    # Use each settled pose of the active route. Intermediate lift travel was
    # checked against every static voxel separately, so compare on-board poses
    # in cabin coordinates. After boarding, follow the translating hull.
    rows = []
    for part in range(3):
        w = h.display(car=0 if part == 0 else None, settled=part == 2, passenger=None)
        actor = []
        feet = []
        eyes = []
        for k, (pos, look, gait), height in zip(times, poses, ride):
            phase = int(np.searchsorted([13.4, 31.67], k, side="right"))
            if phase != part:
                continue
            shift = np.zeros(3, int)
            if part == 0:
                shift[2] = -height
            if part == 2 and k > 43.57:
                shift[1] = int(round(trip.keys["desk"][1] - pos[1]))
            g, ink = costume(pos, look, gait)
            actor.append(g + shift)
            feet.append(np.rint(pos).astype(int) + shift)
            if k >= 4:
                view, _ = vantage(trip, h.site.passage, k, 0)
                if view[5] < 0:
                    eyes.append(np.floor(view[2:5]).astype(int) + shift)
        samples = np.vstack(actor)
        hits = w.sample(samples)
        q = w.sample(feet)
        row = dict(
            part=part,
            frames=len(actor),
            points=len(hits),
            blocked=int(np.sum(hits != 0)),
            origins=len(eyes),
            blind=int(np.count_nonzero(w.sample(eyes))),
            feet=int(np.sum(~np.isin(q % 256, WALKABLE))),
        )
        rows.append(row)
    return dict(checks=rows, events=events, frames=len(times), height=int(hi[2] - lo[2]))


def report():
    h = Harbor.build(3, *options(3))
    trip = Trip(h)
    scan = windows(h)
    body = run(h, trip, np.arange(round(DURATION * 30)) / 30)
    print(body, flush=True)
    probes = gate_trial(h, trip)
    print(probes, flush=True)
    print([(k, next((j for j, v in enumerate(row) if v is not None), None)) for k, row in scan.items()])
    data = dict(aperture=scan, body=body, alternatives=probes)
    (OUT / "admission.json").write_text(json.dumps(data, indent=2, default=serialize))
    assert all(not any(row[w] for w in ("blocked", "blind", "feet")) for row in body["checks"])
    assert [q["approach"] is not None for q in probes] == [False, False, True]


if __name__ == "__main__":
    report()
