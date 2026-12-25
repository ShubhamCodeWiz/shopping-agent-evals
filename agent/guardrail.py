from shared.pricing import final_price, find_coupon, find_product, requirement_error
from shared.schemas import AgentOutput, Catalog, UserQuery


def validate_runtime(
    query: UserQuery, output: AgentOutput, catalog: Catalog
) -> list[str]:
    if output.recommended_product_id is None:
        if (
            output.applied_coupon_code is not None
            or output.claimed_final_price_inr is not None
        ):
            return ["Clear both coupon and price when no product is recommended."]
        return []

    product = find_product(output.recommended_product_id, catalog)
    if product is None:
        return [f"Unknown product {output.recommended_product_id!r}. Use a catalog ID."]
    if not product.in_stock:
        return [f"{product.id} is out of stock. Choose an in-stock listing."]
    coupon = find_coupon(output.applied_coupon_code, catalog)
    if output.applied_coupon_code is not None and coupon is None:
        return [
            f"Unknown coupon {output.applied_coupon_code!r}. Use a catalog code or omit it."
        ]

    errors: list[str] = []
    if error := requirement_error(product, query):
        errors.append(error)
    try:
        price = final_price(product, coupon, query)
    except ValueError as exc:
        return [*errors, str(exc)]
    if output.claimed_final_price_inr != price:
        errors.append(
            f"Claimed {output.claimed_final_price_inr}. Set claimed_final_price_inr to {price}."
        )
    if price > query.budget_inr:
        errors.append(
            f"₹{price} exceeds ₹{query.budget_inr}. Choose a deal within budget."
        )
    return errors
