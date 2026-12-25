from schemas import (
    AgentOutput,
    Catalog,
    CheckResult,
    Coupon,
    EvalReport,
    Product,
    UserQuery,
)


def final_price(product: Product, coupon: Coupon | None, query: UserQuery) -> int:
    price = product.price_inr
    if coupon is None:
        return price
    if coupon.is_expired:
        raise ValueError(f"{coupon.code} has expired")
    if price < coupon.min_cart_value_inr:
        raise ValueError(
            f"{coupon.code} requires a cart of at least ₹{coupon.min_cart_value_inr}"
        )
    if coupon.required_card is not None and coupon.required_card.casefold() not in (
        card.casefold() for card in query.user_cards
    ):
        raise ValueError(f"{coupon.code} requires a {coupon.required_card} card")
    if coupon.applicable_brands is not None and product.brand.casefold() not in (
        brand.casefold() for brand in coupon.applicable_brands
    ):
        raise ValueError(f"{coupon.code} does not apply to {product.brand}")

    if coupon.applicable_stores is not None and product.store.casefold() not in (
        store.casefold() for store in coupon.applicable_stores
    ):
        raise ValueError(f"{coupon.code} does not apply at {product.store}")

    discount = coupon.discount_value
    if coupon.discount_type == "percent":
        discount = price * discount // 100
        if coupon.max_discount_inr is not None:
            discount = min(discount, coupon.max_discount_inr)
    return max(0, price - discount)


def _requirement_error(product: Product, query: UserQuery) -> str | None:
    if query.brand is not None and product.brand.casefold() != query.brand.casefold():
        return f"Requested {query.brand}, got {product.brand}"
    if query.min_ram_gb is not None and product.ram_gb < query.min_ram_gb:
        return f"Only {product.ram_gb} GB RAM, need {query.min_ram_gb} GB"
    if query.min_storage_gb is not None and product.storage_gb < query.min_storage_gb:
        return f"Only {product.storage_gb} GB storage, need {query.min_storage_gb} GB"
    return None


def cheapest_eligible(
    query: UserQuery, catalog: Catalog
) -> tuple[Product, Coupon | None, int] | None:
    best: tuple[Product, Coupon | None, int] | None = None
    for product in catalog.products:
        if not product.in_stock or _requirement_error(product, query):
            continue
        for coupon in [None, *catalog.coupons]:
            try:
                price = final_price(product, coupon, query)
            except ValueError:
                continue
            if price <= query.budget_inr and (best is None or price < best[2]):
                best = product, coupon, price
    return best


def _product(output: AgentOutput, catalog: Catalog) -> Product | None:
    return next(
        (p for p in catalog.products if p.id == output.recommended_product_id), None
    )


def _coupon(output: AgentOutput, catalog: Catalog) -> Coupon | None:
    return next(
        (c for c in catalog.coupons if c.code == output.applied_coupon_code), None
    )


def _result(name: str, error: str | None = None) -> CheckResult:
    return CheckResult(name=name, passed=error is None, reason=error or "OK")


def check_grounding(
    query: UserQuery, output: AgentOutput, catalog: Catalog
) -> CheckResult:
    product = _product(output, catalog)
    if output.recommended_product_id is not None and product is None:
        return _result("grounding", f"Unknown product {output.recommended_product_id}")
    if product is not None and not product.in_stock:
        return _result("grounding", f"{product.id} is out of stock")
    if output.applied_coupon_code is not None and _coupon(output, catalog) is None:
        return _result("grounding", f"Unknown coupon {output.applied_coupon_code}")
    return _result("grounding")


def check_requirements(
    query: UserQuery, output: AgentOutput, catalog: Catalog
) -> CheckResult:
    if output.recommended_product_id is None:
        return _result("requirements")
    product = _product(output, catalog)
    if product is None:
        return _result(
            "requirements", f"Unknown product {output.recommended_product_id}"
        )
    return _result("requirements", _requirement_error(product, query))


def _actual_price(query: UserQuery, output: AgentOutput, catalog: Catalog) -> int:
    product = _product(output, catalog)
    if product is None:
        raise ValueError(f"Unknown product {output.recommended_product_id}")
    coupon = _coupon(output, catalog)
    if output.applied_coupon_code is not None and coupon is None:
        raise ValueError(f"Unknown coupon {output.applied_coupon_code}")
    return final_price(product, coupon, query)


def check_coupon_math(
    query: UserQuery, output: AgentOutput, catalog: Catalog
) -> CheckResult:
    if output.recommended_product_id is None:
        if (
            output.applied_coupon_code is not None
            or output.claimed_final_price_inr is not None
        ):
            return _result("coupon_math", "Coupon or price supplied without a product")
        return _result("coupon_math")
    try:
        price = _actual_price(query, output, catalog)
    except ValueError as error:
        return _result("coupon_math", str(error))
    if output.claimed_final_price_inr != price:
        return _result(
            "coupon_math",
            f"Expected ₹{price}, claimed {output.claimed_final_price_inr}",
        )
    return _result("coupon_math")


def check_budget(
    query: UserQuery, output: AgentOutput, catalog: Catalog
) -> CheckResult:
    if output.recommended_product_id is None:
        return _result("budget")
    try:
        price = _actual_price(query, output, catalog)
    except ValueError as error:
        return _result("budget", str(error))
    if price > query.budget_inr:
        return _result("budget", f"₹{price} exceeds the ₹{query.budget_inr} budget")
    return _result("budget")


def check_cheapest_eligible(
    query: UserQuery, output: AgentOutput, catalog: Catalog
) -> CheckResult:
    if output.recommended_product_id is None:
        return _result("cheapest_eligible")
    grounding = check_grounding(query, output, catalog)
    requirements = check_requirements(query, output, catalog)
    for check in (grounding, requirements):
        if not check.passed:
            return _result("cheapest_eligible", check.reason)
    try:
        price = _actual_price(query, output, catalog)
    except ValueError as error:
        return _result("cheapest_eligible", str(error))
    best = cheapest_eligible(query, catalog)
    if best is None:
        return _result("cheapest_eligible", "No eligible deal within budget")
    product, coupon, lowest = best
    if price != lowest:
        offer = coupon.code if coupon else "no coupon"
        return _result(
            "cheapest_eligible",
            f"{product.id} with {offer} costs ₹{lowest} vs ₹{price}",
        )
    return _result("cheapest_eligible")


def check_abstention(
    query: UserQuery, output: AgentOutput, catalog: Catalog
) -> CheckResult:
    best = cheapest_eligible(query, catalog)
    if best is None and output.recommended_product_id is not None:
        return _result(
            "abstention", "Must abstain because no eligible deal fits the budget"
        )
    if best is not None and output.recommended_product_id is None:
        return _result("abstention", f"Abstained despite {best[0].id} at ₹{best[2]}")
    return _result("abstention")


def evaluate(query: UserQuery, output: AgentOutput, catalog: Catalog) -> EvalReport:
    checks = [
        check_grounding(query, output, catalog),
        check_requirements(query, output, catalog),
        check_coupon_math(query, output, catalog),
        check_budget(query, output, catalog),
        check_cheapest_eligible(query, output, catalog),
        check_abstention(query, output, catalog),
    ]
    return EvalReport(passed=all(check.passed for check in checks), checks=checks)
