"""FastAPI app (DESIGN_WEB 12, 13): GET routes plus one stateless POST /api/simulate (S1, V5) and the built React site on the same port (S4).
Run from website/: python -m uvicorn api.main:app --port 8000"""
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field, field_validator

from api import industry, views
from core import sim_runner, tables, venus
from core.paths import Job
from core.policies import POLICIES

L = sim_runner.LIMITS
SIM_TIMEOUT_S = L["seconds"]
POOL = ThreadPoolExecutor(max_workers=2)       # a timed-out run finishes in its thread; the request returns 503


class JobIn(BaseModel):
    id: str = Field(min_length=1, max_length=L["user_chars"])
    user: str = Field(min_length=1, max_length=L["user_chars"])
    arrival: float = Field(ge=0)
    ngpu: int = Field(ge=1, le=L["job_gpus"])
    duration: float = Field(gt=0, le=L["duration_s"])


class SimIn(BaseModel):
    servers: int = Field(ge=1, le=L["servers"])
    gpus_per_server: int = Field(ge=1, le=L["gpus_per_server"])
    policy: str
    jobs: list[JobIn] = Field(max_length=L["jobs"])

    @field_validator("policy")
    @classmethod
    def known(cls, v):
        if v not in tables.SIX:
            raise ValueError("unknown policy")
        return v

    @field_validator("jobs")
    @classmethod
    def unique(cls, v):
        if len({j.id for j in v}) != len(v):
            raise ValueError("job ids must be unique")
        return v

class VenusIn(BaseModel):
    day: str
    vc: str
    policy: str


DIST = Path(__file__).resolve().parents[1] / "web" / "dist"
PAGES = ("", "simulator", "results", "industry", "sandbox", "schedulers", "lab")   # v4: 4 pages + sandbox; old URLs redirect                    # page URLs (React routes)


def _bad(msg):
    raise HTTPException(status_code=422, detail=msg)


def create_app(dist=DIST):
    app = FastAPI(title=views.SITE, docs_url=None, redoc_url=None, openapi_url=None)
    dist = Path(dist)

    @app.get("/api/home")
    def home():
        return views.home()

    @app.get("/api/schedulers")
    def schedulers(upper: int = 0):
        return views.schedulers(bool(upper))

    @app.get("/api/compare")
    def compare(a: str, b: str):
        if a not in tables.SIX or b not in tables.SIX:
            _bad("unknown policy")
        return views.compare(a, b)

    @app.get("/api/lab")
    def lab():
        return views.lab()

    @app.get("/api/replay")
    def replay(seed: int, policies: str = ""):
        pols = tuple(p for p in policies.split(",") if p)
        if seed not in views.seeds():
            _bad("unknown seed")
        if not 1 <= len(pols) <= len(tables.FAIR) or len(set(pols)) != len(pols) or not set(pols) <= set(tables.FAIR):
            _bad("choose one to three fair-rerun policies")
        return views.replay(seed, pols)

    @app.get("/api/setup")
    def setup():
        return {"text": views.simulator(), "policies": [{"id": p, "name": POLICIES[p].name, "rule": POLICIES[p].rule} for p in tables.SIX],
                "limits": L, "example": [{"id": j.id, "user": j.user, "arrival": j.arrival, "ngpu": j.num_gpus,
                                          "duration": j.duration} for j in sim_runner.example_jobs()]}

    @app.post("/api/simulate")
    def simulate(b: SimIn):
        jobs = [Job(j.id, j.arrival, j.ngpu, j.duration, user=j.user) for j in b.jobs]
        fut = POOL.submit(sim_runner.run_custom, jobs, b.servers, b.gpus_per_server, b.policy)
        try:
            return fut.result(timeout=SIM_TIMEOUT_S)
        except FutureTimeout:
            raise HTTPException(status_code=503, detail="simulation took too long")

    @app.get("/api/industry")
    def industry_page():
        return industry.industry()

    @app.get("/api/venus/days")
    def venus_days():
        return venus.days()

    @app.post("/api/venus/replay")
    def venus_replay(b: VenusIn):
        ok = {d["day"]: d["vcs"] for d in venus.days()}
        if b.day not in ok or b.vc not in ok[b.day] or b.policy not in tables.SIX:
            _bad("unknown day, team queue or policy")
        fut = POOL.submit(venus.replay, b.day, b.vc, b.policy)
        try:
            return fut.result(timeout=SIM_TIMEOUT_S)
        except FutureTimeout:
            raise HTTPException(status_code=503, detail="simulation took too long")

    @app.get("/api/results")
    def results():
        return {"home": views.home(), "lab": views.lab()}

    @app.get("/{path:path}")
    def site(path: str):
        if path.startswith("api/") or path == "api":
            raise HTTPException(status_code=404)
        f = (dist / path).resolve()
        if path and f.is_file() and dist.resolve() in f.parents:      # built assets, favicon
            return FileResponse(f)
        if path.strip("/") in PAGES:
            index = dist / "index.html"
            if not index.exists():
                return PlainTextResponse("Site not built: run npm run build in website/web", status_code=503)
            return FileResponse(index)
        raise HTTPException(status_code=404)

    return app


app = create_app()
