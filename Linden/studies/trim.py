"""A playable choice of two freight positions with a fixed amount of cargo."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

from linden.port.freight import choices, survey
from linden.port.harbor import Harbor
from linden.port.refit import change
from linden.port.strain import response
from linden.volume import BUILD

from .concourse import OUT
from .ports import serialize
from .weather import pulls
from .windward import cases, order

RAW = BUILD / "trim"


def stage(i):
    models, edit = cases(i)
    selected = order({k: response(v) for k, v in models.items() if v})[0]
    m = models[selected]
    mode = "unchanged"
    if edit["turns"] and selected in ("turned", "open", "both"):
        mode = "divert"
        m = change(models["original"], m, mode, socket=selected != "turned")
    return Harbor.onshore(m, i), selected, mode


def job(i):
    try:
        h, selected, mode = stage(i)
        row = choices(h.host, pulls)
        row.update(seed=i, choice=selected, crown=mode)
        w = h.display()
        for label, v in row["loads"].items():
            table = survey(w.copy(), h.terminal, v["positions"])
            if any(n is None for results in table for n in results):
                raise ValueError(f"{label}: blocked by freight")
            v["paths"] = table
        verify = row["loads"]
        assert verify["best"]["peak"] <= min(q["peak"] for q in verify.values()) + 1e-7
    except (ValueError, IndexError, RuntimeError) as e:
        row = dict(seed=i, error=str(e))
    (RAW / f"{i}.json").write_text(json.dumps(row, default=serialize))
    return i, row.get("error", "")


def main(n, workers, resume):
    RAW.mkdir(exist_ok=True)
    ids = range(97, 97 + n)
    fresh = [i for i in ids if not resume or not (RAW / f"{i}.json").exists()]
    with ProcessPoolExecutor(workers) as pool:
        for result in pool.map(job, fresh):
            print(*result, flush=True)
    rows = [json.loads((RAW / f"{i}.json").read_text()) for i in ids]
    (OUT / "trim.json").write_text(json.dumps(rows, separators=(",", ":")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--resume", action="store_true")
    main(**vars(parser.parse_args()))
