from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    NonNegativeInt,
    PositiveInt,
    field_validator,
    model_validator,
)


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
    applicable_stores: list[str] | None = None
    required_card: str | None = None
    is_expired: bool

    @field_validator("applicable_brands", "applicable_stores")
    @classmethod
    def nonempty_restrictions(cls, values: list[str] | None) -> list[str] | None:
        if values == []:
            raise ValueError("Use None or a non-empty list")
        return values

    @model_validator(mode="after")
    def check_percent(self) -> Self:
        if self.discount_type == "percent" and self.discount_value > 100:
            raise ValueError("percent discount cannot exceed 100")
        return self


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

    @field_validator("recommended_product_id", "applied_coupon_code", mode="before")
    @classmethod
    def normalize_none(cls, v):
        if isinstance(v, str) and v.strip().lower() in ("none", "null", ""):
            return None
        return v

class CheckResult(_Schema):
    name: str
    status: Literal["pass", "fail", "skip"]
    reason: str


class EvalReport(_Schema):
    passed: bool
    checks: list[CheckResult]


class AgentRunResult(_Schema):
    output: AgentOutput
    version: Literal["v1", "v2"]
    api_calls: NonNegativeInt
    total_tokens: NonNegativeInt
    input_tokens: NonNegativeInt = 0
    cache_read_tokens: NonNegativeInt = 0
    latency_ms: NonNegativeInt
    guardrail_retries: NonNegativeInt

