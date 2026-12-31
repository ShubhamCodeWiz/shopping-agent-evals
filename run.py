from pathlib import Path

from agent.shopping_agent import run_agent
from evals.evaluators import evaluate
from shared.schemas import Catalog, UserQuery

catalog = Catalog.model_validate_json(Path("data/catalog.json").read_bytes())
query = UserQuery(budget_inr=16000, brand="Samsung", min_ram_gb=8, user_cards=["HDFC"])

for version in ("v1", "v2"):
    result = run_agent(query, catalog, version=version)
    report = evaluate(query, result.output, catalog)
    print(version, result.output, result.total_tokens, result.latency_ms)
    for c in report.checks:
        print(" ", c.name, c.status, c.reason)

