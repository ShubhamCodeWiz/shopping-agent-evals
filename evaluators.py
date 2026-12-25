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
        raise ValueError(
            f"{coupon.code} has expired. Remove it or select an active coupon."
        )
    if price < coupon.min_cart_value_inr:
        raise ValueError(
            f"{coupon.code} requires at least ₹{coupon.min_cart_value_inr}, got ₹{price}. Remove it or choose a qualifying listing."
        )
    if coupon.required_card is not None and coupon.required_card.casefold() not in (
        card.casefold() for card in query.user_cards
    ):
        raise ValueError(
            f"{coupon.code} requires a {coupon.required_card} card, available cards: {query.user_cards}. Remove it or use a compatible coupon."
        )
    if coupon.applicable_brands is not None and product.brand.casefold() not in (
        brand.casefold() for brand in coupon.applicable_brands
    ):
        raise ValueError(
            f"{coupon.code} requires one of {coupon.applicable_brands}, got {product.brand}. Remove it or choose a qualifying brand."
        )

    if coupon.applicable_stores is not None and product.store.casefold() not in (
        store.casefold() for store in coupon.applicable_stores
    ):
        raise ValueError(
            f"{coupon.code} requires one of {coupon.applicable_stores}, got {product.store}. Remove it or choose a qualifying store."
        )

    discount = coupon.discount_value
    if coupon.discount_type == "percent":
        discount = price * discount // 100
        if coupon.max_discount_inr is not None:
            discount = min(discount, coupon.max_discount_inr)
    return max(0, price - discount)


def _requirement_error(product: Product, query: UserQuery) -> str | None:
    if query.brand is not None and product.brand.casefold() != query.brand.casefold():
        return f"Requested {query.brand}, got {product.brand}. Choose a listing from the requested brand."
    if query.min_ram_gb is not None and product.ram_gb < query.min_ram_gb:
        return f"Only {product.ram_gb} GB RAM, choose a variant with at least {query.min_ram_gb} GB"
    if query.min_storage_gb is not None and product.storage_gb < query.min_storage_gb:
        return f"Only {product.storage_gb} GB storage, choose a variant with at least {query.min_storage_gb} GB"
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
    if output.applied_coupon_code is None:
        return None
    code = output.applied_coupon_code.casefold()
    return next((c for c in catalog.coupons if c.code.casefold() == code), None)


def _result(name: str, error: str | None = None) -> CheckResult:
    return CheckResult(
        name=name, status="fail" if error else "pass", reason=error or "OK"
    )


def _skip(name: str, reason: str) -> CheckResult:
    return CheckResult(name=name, status="skip", reason=reason)


def _grounded_deal(
    name: str, output: AgentOutput, catalog: Catalog
) -> tuple[Product, Coupon | None] | CheckResult:
    if output.recommended_product_id is None:
        return _skip(name, "No product recommended")
    product = _product(output, catalog)
    coupon = _coupon(output, catalog)
    if product is None:
        error = f"Unknown product {output.recommended_product_id!r}. Use an exact catalog ID."
    elif not product.in_stock:
        error = f"{product.id} is out of stock. Choose an in-stock listing."
    elif output.applied_coupon_code is not None and coupon is None:
        error = f"Unknown coupon {output.applied_coupon_code!r}. Use a catalog code or omit the coupon."
    else:
        return product, coupon
    if name == "grounding":
        return _result(name, error)
    return _skip(name, f"grounding failed: {error}")


def check_grounding(
    query: UserQuery, output: AgentOutput, catalog: Catalog
) -> CheckResult:
    deal = _grounded_deal("grounding", output, catalog)
    return deal if isinstance(deal, CheckResult) else _result("grounding")


def check_requirements(
    query: UserQuery, output: AgentOutput, catalog: Catalog
) -> CheckResult:
    deal = _grounded_deal("requirements", output, catalog)
    if isinstance(deal, CheckResult):
        return deal
    return _result("requirements", _requirement_error(deal[0], query))


def _actual_price(
    name: str, query: UserQuery, output: AgentOutput, catalog: Catalog
) -> int | CheckResult:
    deal = _grounded_deal(name, output, catalog)
    if isinstance(deal, CheckResult):
        return deal
    try:
        return final_price(*deal, query)
    except ValueError as error:
        if name == "coupon_math":
            return _result(name, str(error))
        return _skip(name, f"coupon_math failed: {error}")


def check_coupon_math(
    query: UserQuery, output: AgentOutput, catalog: Catalog
) -> CheckResult:
    if output.recommended_product_id is None:
        if (
            output.applied_coupon_code is not None
            or output.claimed_final_price_inr is not None
        ):
            return _result(
                "coupon_math",
                f"Received coupon {output.applied_coupon_code!r} and price {output.claimed_final_price_inr} "
                "without a product. Clear both fields when abstaining.",
            )
        return _result("coupon_math")
    price = _actual_price("coupon_math", query, output, catalog)
    if isinstance(price, CheckResult):
        return price
    if output.claimed_final_price_inr != price:
        return _result(
            "coupon_math",
            f"Expected ₹{price}, claimed {output.claimed_final_price_inr}. "
            "Set claimed_final_price_inr to the listing price minus the eligible discount.",
        )
    return _result("coupon_math")


def check_budget(
    query: UserQuery, output: AgentOutput, catalog: Catalog
) -> CheckResult:
    price = _actual_price("budget", query, output, catalog)
    if isinstance(price, CheckResult):
        return price
    if price > query.budget_inr:
        return _result(
            "budget",
            f"₹{price} exceeds the ₹{query.budget_inr} budget. "
            "Choose a cheaper deal or abstain if none qualifies.",
        )
    return _result("budget")


def check_cheapest_eligible(
    query: UserQuery, output: AgentOutput, catalog: Catalog
) -> CheckResult:
    price = _actual_price("cheapest_eligible", query, output, catalog)
    if isinstance(price, CheckResult):
        return price
    requirements = check_requirements(query, output, catalog)
    if requirements.status == "fail":
        return _result("cheapest_eligible", requirements.reason)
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
    return EvalReport(passed=all(c.status != "fail" for c in checks), checks=checks)
