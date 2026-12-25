from shared.schemas import Catalog, Coupon, Product, UserQuery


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


def requirement_error(product: Product, query: UserQuery) -> str | None:
    if query.brand is not None and product.brand.casefold() != query.brand.casefold():
        return f"Requested {query.brand}, got {product.brand}. Choose a listing from the requested brand."
    if query.min_ram_gb is not None and product.ram_gb < query.min_ram_gb:
        return f"Only {product.ram_gb} GB RAM, choose a variant with at least {query.min_ram_gb} GB"
    if query.min_storage_gb is not None and product.storage_gb < query.min_storage_gb:
        return f"Only {product.storage_gb} GB storage, choose a variant with at least {query.min_storage_gb} GB"
    return None


def find_product(product_id: str | None, catalog: Catalog) -> Product | None:
    return next((p for p in catalog.products if p.id == product_id), None)


def find_coupon(coupon_code: str | None, catalog: Catalog) -> Coupon | None:
    if coupon_code is None:
        return None
    code = coupon_code.casefold()
    return next((c for c in catalog.coupons if c.code.casefold() == code), None)
