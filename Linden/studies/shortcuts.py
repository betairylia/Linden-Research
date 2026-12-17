"""Compare fixed switchbacks to choosing at each site from audited candidates."""

import json
from statistics import median

from .galleries import OUT


def valid(r):
    return not (r.get("fail") or r["blocked"] or r["items"] or r["outside"]) and r["steps"] is not None


def select(r, budget):
    """Accept only complete visits. Preserve the incumbent on an exact tie."""
    base = r["base"]
    if not valid(base):
        raise ValueError("No valid incumbent")
    options = [("base", base), *r["new"].items()]
    eligible = [(k, x) for k, x in options if valid(x) and x["weight"] <= base["weight"] * (1 + budget)]
    key, x = min(eligible, key=lambda kv: (kv[1]["steps"], kv[1]["weight"]))
    return dict(
        seed=r["seed"],
        choice=key,
        saved=base["steps"] - x["steps"],
        percent=1 - x["steps"] / base["steps"],
        added=x["weight"] / base["weight"] - 1,
    )


def main():
    rows = json.loads((OUT / "service.json").read_text())
    report = []
    for budget in [0.0, 0.01, 0.02, 0.03, 0.05, 0.1]:
        cases = [select(r, budget) for r in rows]
        report.append(
            dict(
                budget=budget,
                improved=sum(c["saved"] > 0 for c in cases),
                total=sum(c["saved"] for c in cases),
                median=median(c["percent"] for c in cases),
                weight=median(c["added"] for c in cases),
                cases=cases,
            )
        )
    (OUT / "shortcuts.json").write_text(json.dumps(report), encoding="utf8")


if __name__ == "__main__":
    main()
