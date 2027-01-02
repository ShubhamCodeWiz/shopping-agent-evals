from shared.pricing import final_price, find_coupon, find_product, requirement_error
from shared.schemas import Catalog, UserQuery


def quote_price_for_query(
    product_id: str, coupon_code: str | None, query: UserQuery, catalog: Catalog
) -> dict[str, object]:
    product = find_product(product_id, catalog)
    if product is None:
        return {"eligible": False, "reason": f"Unknown product {product_id!r}."}
    if not product.in_stock:
        return {"eligible": False, "reason": f"{product.id} is out of stock."}
    coupon = find_coupon(coupon_code, catalog)
    if coupon_code is not None and coupon is None:
        return {"eligible": False, "reason": f"Unknown coupon {coupon_code!r}."}
    try:
        price = final_price(product, coupon, query)
    except ValueError as error:
        return {"eligible": False, "reason": str(error)}
    return {"eligible": True, "final_price_inr": price}


def eligible_deals_for_query(
    query: UserQuery, catalog: Catalog
) -> dict[str, object]:
    """Return the five cheapest eligible deals for a query."""
    active_coupons = [coupon for coupon in catalog.coupons if not coupon.is_expired]
    deals: list[dict[str, object]] = []
    for product in catalog.products:
        if not product.in_stock or requirement_error(product, query):
            continue
        for coupon in [None, *active_coupons]:
            try:
                price = final_price(product, coupon, query)
            except ValueError:
                continue
            if price <= query.budget_inr:
                deals.append(
                    {
                        "product_id": product.id,
                        "coupon_code": coupon.code if coupon else None,
                        "final_price_inr": price,
                    }
                )

    deals.sort(key=lambda deal: deal["final_price_inr"])
    return {"eligible": bool(deals), "deals": deals[:5]}
