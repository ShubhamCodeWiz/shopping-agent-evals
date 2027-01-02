from pathlib import Path
from time import sleep  # added for pacing between runs

from agent.shopping_agent import run_agent
from evals.evaluators import cheapest_eligible, evaluate
from shared.schemas import Catalog, UserQuery

import traceback

RUNS = 3
VERSIONS = ("v2",)  # isolate v2 cleanly without a break hack
PACE_SECONDS = 0  # pause between runs to avoid burst 429s

catalog = Catalog.model_validate_json(Path("data/catalog.json").read_bytes())

QUERIES = {
    "motorola_inversion": UserQuery(budget_inr=24000, brand="Motorola", min_ram_gb=12, user_cards=["SBI"]),
    "realme_inversion": UserQuery(budget_inr=15000, brand="realme", user_cards=[]),

    "oneplus_cap": UserQuery(budget_inr=19999, brand="OnePlus", user_cards=["HDFC"]),
    "must_abstain": UserQuery(budget_inr=13498, user_cards=[]),
    "any_brand_256gb": UserQuery(budget_inr=22000, min_storage_gb=256, user_cards=["SBI", "HDFC"]),
}

summary = []
total_passed = 0  # track overall pass count for summary
total_runs = 0  # track overall run count for summary
total_tokens = 0  # track overall token spend across runs

for name, query in QUERIES.items():
    best = cheapest_eligible(query, catalog)
    expected = "no deal" if best is None else f"{best[0].id} + {best[1].code if best[1] else None} = {best[2]}"
    print(f"\n######## {name}\nexpected: {expected}")

    for version in VERSIONS:  # iterate over configured versions instead of hardcoded tuple + break
        passed = 0
        for i in range(1, RUNS + 1):
            total_runs += 1  # increment total runs
            try:
                r = run_agent(query, catalog, version=version)
            except Exception as e:
                print(f"{version} #{i} ERROR {type(e).__name__}: {e}")
                traceback.print_exc()
                sleep(PACE_SECONDS)  # pace even after error before next query
                continue
            o = r.output
            report = evaluate(query, o, catalog)
            passed += report.passed
            total_passed += report.passed  # accumulate overall passes
            total_tokens += r.total_tokens  # accumulate overall tokens
            got = "no deal" if o.recommended_product_id is None else f"{o.recommended_product_id} + {o.applied_coupon_code} = {o.claimed_final_price_inr}"  # match expected format for quick scanning
            status = "PASS" if report.passed else "FAIL"  # extract status for cleaner print line
            print(  # fixed latency to seconds + added input/cached token split
                f"{version} #{i} {status} | got: {got} | "
                f"calls {r.api_calls}, tokens {r.total_tokens} (in {r.input_tokens}, cached {r.cache_read_tokens}), "
                f"retries {r.guardrail_retries}, latency {r.latency_ms / 1000:.2f}s"
            )
            for c in report.checks:
                if c.status == "fail":
                    print(f"        {c.name}: {c.reason}")
            sleep(PACE_SECONDS)  # pace between runs to avoid hitting burst rate limits
        summary.append(f"{name:<20} {version}: {passed}/{RUNS}")

print("\n===== SUMMARY =====")
print("\n".join(summary))
print(f"TOTAL: {total_passed}/{total_runs} passed | total_tokens={total_tokens}")  # one-line overall scoreboard