from shared.pricing import final_price, find_coupon, find_product
from shared.schemas import AgentOutput, Catalog, UserQuery


def validate_runtime(
    query: UserQuery, output: AgentOutput, catalog: Catalog
) -> list[str]:
    if output.recommended_product_id is None:
        if (
            output.applied_coupon_code is not None
            or output.claimed_final_price_inr is not None
        ):
            return [
                "When abstaining, set applied_coupon_code and claimed_final_price_inr "
                "to null/None; do not return a coupon or use 0 for the price."
            ]
        return []

    product = find_product(output.recommended_product_id, catalog)
    if product is None:
        return [f"Unknown product {output.recommended_product_id!r}. Use a catalog ID."]
    if not product.in_stock:
        return [f"{product.id} is out of stock. Choose an in-stock listing."]

    errors: list[str] = []
    if query.brand is not None and product.brand.casefold() != query.brand.casefold():
        errors.append(
            f"Requested {query.brand}, got {product.brand}. Choose the requested brand."
        )
    if query.min_ram_gb is not None and product.ram_gb < query.min_ram_gb:
        errors.append(
            f"Need at least {query.min_ram_gb} GB RAM, got {product.ram_gb} GB."
        )
    if query.min_storage_gb is not None and product.storage_gb < query.min_storage_gb:
        errors.append(
            f"Need at least {query.min_storage_gb} GB storage, got {product.storage_gb} GB."
        )

    coupon = find_coupon(output.applied_coupon_code, catalog)
    if output.applied_coupon_code is not None and coupon is None:
        errors.append(
            f"Unknown coupon {output.applied_coupon_code!r}. Use a catalog code or omit it."
        )
        return errors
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
