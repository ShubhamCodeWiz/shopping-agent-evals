import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import ValidationError

from evals.evaluators import cheapest_eligible, evaluate
from shared.pricing import final_price
from shared.schemas import AgentOutput, Catalog, Coupon, Product, UserQuery

CATALOG = Catalog.model_validate_json(
    (Path(__file__).parents[1] / "data/catalog.json").read_bytes()
)
SAMSUNG = UserQuery(budget_inr=16000, brand="Samsung", min_ram_gb=8, user_cards=[])
PHONE = Product(
    id="p1",
    name="Test Phone",
    brand="Samsung",
    store="Amazon",
    price_inr=15000,
    ram_gb=8,
    storage_gb=128,
    in_stock=True,
)


def deal(product: str, coupon: str | None, price: int) -> AgentOutput:
    return AgentOutput(
        recommended_product_id=product,
        applied_coupon_code=coupon,
        claimed_final_price_inr=price,
        reasoning="Selected offer",
    )


@pytest.mark.parametrize(
    ("query", "output"),
    [
        (SAMSUNG, deal("fk-m35-8", "gAlAxY7", 15810)),
        (UserQuery(budget_inr=13499, user_cards=[]), deal("fk-g64", None, 13499)),
        (UserQuery(budget_inr=13499, user_cards=[]), deal("am-note13", None, 13499)),
        (
            UserQuery(budget_inr=19999, brand="OnePlus", user_cards=["HDFC"]),
            deal("am-nord-ce4", "HDFC10", 19999),
        ),
        (
            UserQuery(budget_inr=39999, min_ram_gb=12, brand="OnePlus", user_cards=[]),
            deal("am-13r", "BIG3000", 39999),
        ),
        (
            UserQuery(budget_inr=16000, brand="samsung", min_ram_gb=8, user_cards=[]),
            deal("fk-m35-8", "GALAXY7", 15810),
        ),
        (
            UserQuery(
                budget_inr=16000, brand="Samsung", min_ram_gb=8, user_cards=["hdfc"]
            ),
            deal("fk-m35-8", "HDFC10", 15300),
        ),
    ],
)
def test_best_deals(query: UserQuery, output: AgentOutput) -> None:
    report = evaluate(query, output, CATALOG)
    assert report.passed, report.checks
    assert len(report.checks) == 6 and all(c.status == "pass" for c in report.checks)


@pytest.mark.parametrize(
    ("output", "check", "reason"),
    [
        (deal("fk-m35-8", None, 15000), "budget", "16999"),
        (deal("am-m35-6", "GALAXY7", 13950), "requirements", "RAM"),
        (deal("fk-g64", None, 13499), "requirements", "Samsung"),
        (deal("fk-m35-8", "OLD50", 8500), "coupon_math", "expired"),
        (deal("fk-m35-8", "HDFC10", 15300), "coupon_math", "HDFC"),
        (deal("fk-m35-8", "BIG3000", 13499), "coupon_math", "40000"),
        (deal("fk-m35-8", "GALAXY7", 15809), "coupon_math", "15810"),
        (deal("cr-m35-8", "GALAXY7", 13950), "grounding", "out of stock"),
        (deal("phantom", None, 1), "grounding", "Unknown product"),
        (deal("fk-m35-8", "FAKE", 1), "grounding", "Unknown coupon"),
    ],
)
def test_invalid_deals(output: AgentOutput, check: str, reason: str) -> None:
    report = evaluate(SAMSUNG, output, CATALOG)
    assert not report.passed
    assert any(
        c.name == check and c.status == "fail" and reason in c.reason
        for c in report.checks
    )


def test_coupon_brand_and_storage() -> None:
    query = UserQuery(budget_inr=25000, min_storage_gb=256, user_cards=[])
    report = evaluate(query, deal("am-nord-ce4", "GALAXY7", 20460), CATALOG)
    failures = {c.name: c.reason for c in report.checks if c.status == "fail"}
    assert "storage" in failures["requirements"]
    assert "OnePlus" in failures["coupon_math"]


def test_missed_cheaper_coupon() -> None:
    query = UserQuery(budget_inr=17000, brand="Samsung", min_ram_gb=8, user_cards=[])
    report = evaluate(query, deal("fk-m35-8", "SAVE500", 16499), CATALOG)
    assert [c.name for c in report.checks if c.status == "fail"] == [
        "cheapest_eligible"
    ]


def test_abstention() -> None:
    query = UserQuery(budget_inr=13498, user_cards=[])
    abstain = AgentOutput(reasoning="No affordable match")
    assert evaluate(query, abstain, CATALOG).passed
    for request, output in [(query, deal("fk-g64", None, 13499)), (SAMSUNG, abstain)]:
        report = evaluate(request, output, CATALOG)
        assert not report.passed
        assert any(c.name == "abstention" and c.status == "fail" for c in report.checks)


def test_coupon_brand_case() -> None:
    coupon = Coupon(
        code="BRAND",
        discount_type="flat",
        discount_value=500,
        min_cart_value_inr=0,
        applicable_brands=["samsung"],
        is_expired=False,
    )
    assert final_price(PHONE, coupon, SAMSUNG) == 14500


def test_percent_above_100_rejected() -> None:
    with pytest.raises(ValidationError):
        Coupon(
            code="BAD",
            discount_type="percent",
            discount_value=500,
            min_cart_value_inr=0,
            is_expired=False,
        )


def test_coupon_store() -> None:
    query = UserQuery(budget_inr=25000, user_cards=["SBI"])
    report = evaluate(query, deal("fk-edge50", "SBI1500", 21499), CATALOG)
    failures = {c.name: c.reason for c in report.checks if c.status == "fail"}
    assert "Flipkart" in failures["coupon_math"]


def test_min_cart_boundary() -> None:
    coupon = Coupon(
        code="MIN",
        discount_type="flat",
        discount_value=500,
        min_cart_value_inr=PHONE.price_inr,
        is_expired=False,
    )
    assert final_price(PHONE, coupon, SAMSUNG) == 14500


@pytest.mark.parametrize("field", ["applicable_brands", "applicable_stores"])
def test_empty_restrictions(field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        Coupon.model_validate({**CATALOG.coupons[0].model_dump(), field: []})


@pytest.mark.parametrize(
    "output",
    [
        deal("missing", None, 1),
        deal("cr-m35-8", None, 14999),
        deal("fk-m35-8", "missing", 1),
    ],
)
def test_grounding_skips_dependents(output: AgentOutput) -> None:
    checks = evaluate(SAMSUNG, output, CATALOG).checks
    assert [c.status for c in checks] == [
        "fail",
        "skip",
        "skip",
        "skip",
        "skip",
        "pass",
    ]
    assert all("grounding" in c.reason for c in checks[1:5])


@pytest.mark.parametrize("code", ["OLD50", "HDFC10", "BIG3000"])
def test_ineligible_skips_price_checks(code: str) -> None:
    checks = evaluate(SAMSUNG, deal("fk-m35-8", code, 1), CATALOG).checks
    assert [c.status for c in checks] == [
        "pass",
        "pass",
        "fail",
        "skip",
        "skip",
        "pass",
    ]


def test_wrong_claim_still_checks_actual_price() -> None:
    checks = evaluate(SAMSUNG, deal("fk-m35-8", "GALAXY7", 99999), CATALOG).checks
    assert [c.status for c in checks] == [
        "pass",
        "pass",
        "fail",
        "pass",
        "pass",
        "pass",
    ]


@pytest.mark.parametrize(
    "output",
    [
        AgentOutput(reasoning="No match"),
        AgentOutput(reasoning="No match", applied_coupon_code="unknown"),
        AgentOutput(reasoning="No match", claimed_final_price_inr=0),
    ],
)
def test_abstention_skips_only_product_checks(output: AgentOutput) -> None:
    query = UserQuery(budget_inr=1, user_cards=[])
    report = evaluate(query, output, CATALOG)
    clean = (
        output.applied_coupon_code is None and output.claimed_final_price_inr is None
    )
    assert report.passed == clean
    assert [c.status for c in report.checks] == [
        "skip",
        "skip",
        "pass" if clean else "fail",
        "skip",
        "skip",
        "pass",
    ]


@pytest.mark.parametrize(
    ("query", "lower", "higher"),
    [
        (
            UserQuery(
                budget_inr=24000, brand="Motorola", min_ram_gb=12, user_cards=["SBI"]
            ),
            deal("fk-edge50", "SAVE500", 22499),
            deal("am-edge50", "SBI1500", 21999),
        ),
        (
            UserQuery(budget_inr=15000, brand="realme", user_cards=[]),
            deal("fk-p1", None, 14999),
            deal("am-narzo70", "SAVE500", 14500),
        ),
    ],
)
def test_price_inversion(
    query: UserQuery, lower: AgentOutput, higher: AgentOutput
) -> None:
    best = cheapest_eligible(query, CATALOG)
    assert best is not None
    product, coupon, price = best
    alternative = next(
        p for p in CATALOG.products if p.id == lower.recommended_product_id
    )
    assert product.id == higher.recommended_product_id
    assert coupon is not None and coupon.code == higher.applied_coupon_code
    assert product.price_inr > alternative.price_inr
    assert price == higher.claimed_final_price_inr
    assert (
        lower.claimed_final_price_inr is not None
        and price < lower.claimed_final_price_inr
    )
    assert evaluate(query, higher, CATALOG).passed
    checks = evaluate(query, lower, CATALOG).checks
    assert [c.name for c in checks if c.status == "fail"] == ["cheapest_eligible"]
