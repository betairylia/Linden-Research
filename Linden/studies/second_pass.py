"""Keep the first failure log, then allow extra sites for its missing sides."""

from __future__ import annotations
import json
from .bearings import OUT
from linden.training import GrowAround
from linden.lantern import lantern
from linden.fig import Grove
from linden.habits import grow


def run():
    rows = json.loads((OUT / "young.json").read_text())
    records = []
    for row in rows:
        for k, side in (("left", -1), ("right", 1)):
            if "result" in row[k]:
                continue
            i = row["seed"]
            t = grow(i, "banyan")
            g = Grove(t)
            h = lantern(i, clean_foliage=True)
            pair, log = GrowAround(g, h).fit(side, tries=12)
            records.append(dict(seed=i, side=k, record=log))
            print(i, k, len(log["failed"]), bool(pair), flush=True)
    (OUT / "extra.json").write_text(json.dumps(records, indent=1))


if __name__ == "__main__":
    run()
