"""One test per CRR3 requirement in ``data/requirements.yaml``.

Expected values come from that table, never from ``floors.yaml``: the code reads
its floors from ``floors.yaml``, so a wrong value there must make a test fail.

Name each test after its requirement, so ``pytest -k R01`` runs only that one.
"""

from pathlib import Path

import yaml

from risk_weights import apply_floors

TABLE = Path(__file__).resolve().parents[1] / "data" / "requirements.yaml"
REQUIREMENTS = {
    r["id"]: r for r in yaml.safe_load(TABLE.read_text())["requirements"]
}


def make_row(**changes):
    """A normal corporate exposure; pass only the fields your test is about."""
    row = {
        "exposure_class": "corporate",
        "collateral_type": "none",
        "pd": 0.01,
        "lgd": 0.6,
        "maturity_years": 2.5,
    }
    return {**row, **changes}


def test_R01_pd_floor_corporates():
    # 1. Read the expected values from the table.
    expected = REQUIREMENTS["R01"]["expected"]

    for exposure_class, floor in expected.items():
        # 2. A PD below the floor is raised to the floor.
        low = apply_floors(make_row(exposure_class=exposure_class, pd=floor / 2))
        assert low["pd"] == floor

        # 3. A PD above the floor stays as it is.
        high = apply_floors(make_row(exposure_class=exposure_class, pd=floor * 2))
        assert high["pd"] == floor * 2
