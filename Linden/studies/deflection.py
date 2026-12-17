"""Repeat the two recorded crown collisions after easing the live branches."""

from __future__ import annotations

import json

from linden.city.canopy import MAY, cultivate

from .festival import at_height
from .ports import serialize
from .vespers import OUT


def repeat():
    saved = json.loads((OUT / "leaves" / "samples.json").read_text())
    results = []
    for record in saved:
        if not record["contact"]["conflicts"]:
            continue
        seed = record["seed"]
        mode = record["kind"]
        town = at_height(seed)
        forest = cultivate(
            town, MAY, mode=mode, braces=False, divert=True, reserve=0.39 if mode == "arcade" else 0.25
        )
        scene, hit = forest.draw()
        audit = scene.audit(find_pieces=True)
        results.append(
            dict(
                seed=seed,
                mode=mode,
                before=record["contact"],
                contact=hit,
                audit=audit,
                deflection=forest.proposal["deflection"],
            )
        )
        print(mode, hit, audit["missing"], audit["changed"], audit["outside"], flush=True)
        del town, forest, scene
    (OUT / "leaves" / "repairs.json").write_text(json.dumps(results, default=serialize, indent=2))


if __name__ == "__main__":
    repeat()
