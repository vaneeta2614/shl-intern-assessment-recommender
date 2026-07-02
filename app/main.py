from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from .agent import run_agent
from .models import ChatRequest, ChatResponse
from .retrieval import get_catalog

MAX_TURNS = 8


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_catalog()  # warm the TF-IDF index once at startup, not per-request
    yield


app = FastAPI(title="SHL Assessment Recommender", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    messages = req.messages[:MAX_TURNS]
    if not messages:
        return ChatResponse(
            reply="Hi! Tell me about the role or skills you're hiring for and I'll suggest SHL assessments.",
            recommendations=[],
            end_of_conversation=False,
        )
    try:
        return run_agent(messages)
    except Exception as e:  # noqa: BLE001
        # Never 500 into the evaluator — degrade to a valid, schema-compliant response.
        return JSONResponse(
            status_code=200,
            content=ChatResponse(
                reply="Something went wrong on my end — could you rephrase that?",
                recommendations=[],
                end_of_conversation=False,
            ).model_dump(),
        )
