from typing import Literal

from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveInt


class _Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Product(_Schema):
    id: str
    name: str
    brand: str
    store: str
    price_inr: NonNegativeInt
    ram_gb: PositiveInt
    storage_gb: PositiveInt
    in_stock: bool


class Coupon(_Schema):
    code: str
    discount_type: Literal["flat", "percent"]
    discount_value: NonNegativeInt
    max_discount_inr: NonNegativeInt | None = None
    min_cart_value_inr: NonNegativeInt
    applicable_brands: list[str] | None = None
    required_card: str | None = None
    is_expired: bool


class Catalog(_Schema):
    products: list[Product]
    coupons: list[Coupon]


class UserQuery(_Schema):
    budget_inr: NonNegativeInt
    brand: str | None = None
    min_ram_gb: PositiveInt | None = None
    min_storage_gb: PositiveInt | None = None
    user_cards: list[str]


class AgentOutput(_Schema):
    recommended_product_id: str | None = None
    applied_coupon_code: str | None = None
    claimed_final_price_inr: NonNegativeInt | None = None
    reasoning: str


class CheckResult(_Schema):
    name: str
    passed: bool
    reason: str


class EvalReport(_Schema):
    passed: bool
    checks: list[CheckResult]
