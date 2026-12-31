from pathlib import Path

from agent.shopping_agent import run_agent
from evals.evaluators import cheapest_eligible, evaluate
from shared.schemas import Catalog, UserQuery

RUNS = 3  # rate limit (429) आए तो 1 कर दो

catalog = Catalog.model_validate_json(Path("data/catalog.json").read_bytes())

QUERIES = {
    # महँगा phone, coupon के बाद सस्ता
    "motorola_inversion": UserQuery(budget_inr=24000, brand="Motorola", min_ram_gb=12, user_cards=["SBI"]),
    "realme_inversion": UserQuery(budget_inr=15000, brand="realme", user_cards=[]),
    # छूट की अधिकतम सीमा (cap), budget ठीक बराबर
    "oneplus_cap": UserQuery(budget_inr=19999, brand="OnePlus", user_cards=["HDFC"]),
    # budget 1 रुपया कम: मना करना चाहिए
    "must_abstain": UserQuery(budget_inr=13498, user_cards=[]),
    # कोई brand नहीं: सारे phones में ढूँढना पड़ेगा
    "any_brand_256gb": UserQuery(budget_inr=22000, min_storage_gb=256, user_cards=["SBI", "HDFC"]),
}

summary = []
for name, query in QUERIES.items():
    best = cheapest_eligible(query, catalog)
    expected = "no deal" if best is None else f"{best[0].id} + {best[1].code if best[1] else None} = {best[2]}"
    print(f"\n######## {name}\nexpected: {expected}")

    for version in ("v2", "v1"):
        passed = 0
        for i in range(1, RUNS + 1):
            try:
                r = run_agent(query, catalog, version=version)
            except Exception as e:
                print(f"{version} #{i} ERROR {type(e).__name__}: {str(e)[:120]}")
                continue
            o = r.output
            report = evaluate(query, o, catalog)
            passed += report.passed
            print(f"{version} #{i} {'PASS' if report.passed else 'FAIL'} | "
                  f"{o.recommended_product_id} + {o.applied_coupon_code} = {o.claimed_final_price_inr} | "
                  f"calls {r.api_calls}, tokens {r.total_tokens}, retries {r.guardrail_retries}")
            for c in report.checks:
                if c.status == "fail":
                    print(f"        {c.name}: {c.reason}")
        summary.append(f"{name:<20} {version}: {passed}/{RUNS}")

print("\n===== SUMMARY =====")
print("\n".join(summary))