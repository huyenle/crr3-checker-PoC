"""One test per CRR3 requirement in ``data/requirements.yaml``.

Expected values come from that table, never from ``floors.yaml``: the code reads
its floors from ``floors.yaml``, so a wrong value there must make a test fail.

Each test runs a full RWA calculation and looks at the inputs it used. A mistake
in one rule therefore fails that rule's test and not the others.
Run one requirement with ``pytest -k R05``.
"""

from __future__ import annotations

from math import exp, log, sqrt
from pathlib import Path
from statistics import NormalDist

import pytest
import yaml

import risk_weights
import vasicek

TABLE = Path(__file__).resolve().parents[1] / "data" / "requirements.yaml"
REQUIREMENTS = {
    r["id"]: r for r in yaml.safe_load(TABLE.read_text())["requirements"]
}
PDS = (0.001, 0.01, 0.1)
CORPORATES = ("corporate", "corporate_sme")
RETAIL = ("retail_mortgage", "qrre", "other_retail")


def expected(req_id):
    return REQUIREMENTS[req_id]["expected"]


def example_result(req_id):
    return REQUIREMENTS[req_id]["example"]["result"]


@pytest.fixture
def calculate(monkeypatch):
    """Run the RWA calculation and return the inputs it used, plus the result.

    Defaults are clear of every floor and limit, so a test changes only the
    inputs its rule is about.
    """
    used = {}
    real_k = vasicek.capital_requirement_performing
    real_adjustment = vasicek.maturity_adjustment

    def spy_k(pd, lgd, correlation, maturity_factor=1.0):
        used.update(pd=pd, lgd=lgd, correlation=correlation, factor=maturity_factor)
        return real_k(pd, lgd, correlation, maturity_factor)

    def spy_adjustment(maturity, pd):
        used["maturity"] = maturity
        return real_adjustment(maturity, pd)

    monkeypatch.setattr(vasicek, "capital_requirement_performing", spy_k)
    monkeypatch.setattr(vasicek, "maturity_adjustment", spy_adjustment)

    def run(exposure_class, **changes):
        used.clear()
        row = {
            "exposure_class": exposure_class,
            "collateral_type": (
                "residential_re" if exposure_class == "retail_mortgage" else "none"
            ),
            "qrre_type": "revolver" if exposure_class == "qrre" else None,
            "pd": 0.01,
            "lgd": 0.6,
            "maturity_years": 2.5,
            "annual_revenue_eur": 20_000_000,
            "ead": 1.0,
            "default_flag": 0,
            **changes,
        }
        used["risk_weight"] = risk_weights.rwa_after_floors(row)
        return dict(used)

    return run


def correlation_curve(pd, at_high_pd, at_low_pd, decay):
    w = (1 - exp(-decay * pd)) / (1 - exp(-decay))
    return at_high_pd * w + at_low_pd * (1 - w)


def test_R01_pd_floor_corporates(calculate):
    for cls, floor in expected("R01").items():
        assert calculate(cls, pd=floor / 2)["pd"] == floor
        assert calculate(cls, pd=floor * 2)["pd"] == floor * 2


def test_R02_lgd_floor_corporates(calculate):
    for collateral, floor in expected("R02").items():
        for cls in CORPORATES:
            low = calculate(cls, collateral_type=collateral, lgd=floor / 2)
            high = calculate(cls, collateral_type=collateral, lgd=floor + 0.01)
            assert low["lgd"] == floor, (cls, collateral)
            assert high["lgd"] == floor + 0.01, (cls, collateral)


def test_R03_correlation_corporates(calculate):
    for pd in PDS:
        curve = correlation_curve(pd, **expected("R03"))
        assert calculate("corporate", pd=pd)["correlation"] == pytest.approx(curve)
    result = calculate("corporate", pd=0.01)["correlation"]
    assert result == pytest.approx(example_result("R03")["correlation"], abs=1e-6)


def test_R04_maturity_adjustment_corporates_only(calculate):
    e = expected("R04")
    for pd in PDS:
        b = (e["b_constant"] - e["b_slope"] * log(pd)) ** 2
        for m in (1.5, 2.5, 4.5):
            factor = (1 + (m - e["reference_maturity"]) * b) / (1 - 1.5 * b)
            for cls in CORPORATES:
                used = calculate(cls, pd=pd, maturity_years=m)
                assert used["factor"] == pytest.approx(factor)
    for cls in RETAIL:
        assert calculate(cls, maturity_years=4.5)["factor"] == e["retail_factor"]


def test_R05_maturity_limits_corporates(calculate):
    low, high = expected("R05")["min_years"], expected("R05")["max_years"]
    for cls in CORPORATES:
        assert calculate(cls, maturity_years=low / 2)["maturity"] == low
        assert calculate(cls, maturity_years=high + 2)["maturity"] == high
        assert calculate(cls, maturity_years=3)["maturity"] == 3


def test_R06_firm_size_adjustment_sme(calculate):
    e = expected("R06")
    low, high = e["turnover_lower_eur_m"], e["turnover_upper_eur_m"]
    corporate = calculate("corporate")["correlation"]
    for turnover, share in ((low / 2, 1), (low, 1), ((low + high) / 2, 0.5), (high, 0)):
        sme = calculate("corporate_sme", annual_revenue_eur=turnover * 1_000_000)
        reduction = corporate - sme["correlation"]
        assert reduction == pytest.approx(e["max_reduction"] * share), turnover


def test_R07_pd_floor_retail(calculate):
    for name, floor in expected("R07").items():
        cls, changes = name, {}
        if name.startswith("qrre_"):
            cls, changes = "qrre", {"qrre_type": name.removeprefix("qrre_")}
        assert calculate(cls, pd=floor / 2, **changes)["pd"] == floor
        assert calculate(cls, pd=floor * 2, **changes)["pd"] == floor * 2


def test_R08_lgd_floor_retail(calculate):
    for cls, floor in expected("R08").items():
        assert calculate(cls, lgd=floor / 2)["lgd"] == floor
        assert calculate(cls, lgd=floor + 0.01)["lgd"] == floor + 0.01


def test_R09_correlation_retail(calculate):
    e = expected("R09")
    for pd in PDS:
        curve = correlation_curve(pd, **e["other_retail"])
        assert calculate("other_retail", pd=pd)["correlation"] == pytest.approx(curve)
        for cls in ("retail_mortgage", "qrre"):
            assert calculate(cls, pd=pd)["correlation"] == e[cls]
    result = calculate("other_retail", pd=0.01)["correlation"]
    assert result == pytest.approx(example_result("R09")["correlation"], abs=1e-6)


def test_R10_confidence_level_and_scaling(calculate):
    e = expected("R10")
    normal = NormalDist()
    for cls in CORPORATES + RETAIL:
        used = calculate(cls)
        pd, r = used["pd"], used["correlation"]
        stressed_pd = normal.cdf(
            (normal.inv_cdf(pd) + sqrt(r) * normal.inv_cdf(e["confidence"]))
            / sqrt(1 - r)
        )
        k = used["lgd"] * (stressed_pd - pd) * used["factor"]
        risk_weight = k * e["multiplier"] * e["scaling_factor"]
        assert used["risk_weight"] == pytest.approx(risk_weight), cls
