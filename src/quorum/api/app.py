"""Quorum API skeleton. Phase 0 ships /healthz only."""

from contextlib import asynccontextmanager

from fastapi import FastAPI


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Phase 0: nothing to load. Model and database wiring arrive at Phase 1+.
    yield


app = FastAPI(title="Quorum", lifespan=lifespan)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}
