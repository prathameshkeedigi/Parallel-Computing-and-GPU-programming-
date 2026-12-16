"""S3: save each endpoint's JSON for the component tests. Run from website/: python -m api.fixtures
A test fails if a saved fixture differs from the live response, so re-run this after any change to api/ or core/."""
import json
from pathlib import Path

FIXTURES = [("home", "/api/home"), ("schedulers", "/api/schedulers?upper=0"),
            ("schedulers_upper", "/api/schedulers?upper=1"), ("compare", "/api/compare?a=fifo&b=pbf"),
            ("lab", "/api/lab"), ("replay", "/api/replay?seed=3&policies=qssf,pbf"), ("setup", "/api/setup")]


def _example_body():
    from core import sim_runner
    jobs = [{"id": j.id, "user": j.user, "arrival": j.arrival, "ngpu": j.num_gpus, "duration": j.duration}
            for j in sim_runner.example_jobs()]
    return {"servers": 1, "gpus_per_server": 4, "policy": "fifo", "jobs": jobs}


POSTS = [("simulate_example", "/api/simulate", _example_body())]
OUT = Path(__file__).resolve().parents[1] / "web" / "src" / "fixtures"


def main():
    from fastapi.testclient import TestClient
    from api.main import app
    c = TestClient(app)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, url in FIXTURES:
        r = c.get(url)
        r.raise_for_status()
        (OUT / f"{name}.json").write_text(json.dumps(r.json(), ensure_ascii=False, indent=1), encoding="utf-8")
        print(name, len(r.content), "bytes")
    for name, url, body in POSTS:
        r = c.post(url, json=body)
        r.raise_for_status()
        (OUT / f"{name}.json").write_text(json.dumps(r.json(), ensure_ascii=False, indent=1), encoding="utf-8")
        print(name, len(r.content), "bytes")


if __name__ == "__main__":
    main()
