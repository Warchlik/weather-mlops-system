from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.routes import api


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Start")
    yield
    print("Error with start")


app = FastAPI(
    title="Weatrher MLOps API",
    description="API do automatycznego trenowania i przewidywania pogody",
    version="1.0.0",
    lifespan=lifespan,
)


app.include_router(router=api)
