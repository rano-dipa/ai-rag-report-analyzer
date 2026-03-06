from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import traceback

from app.agent.graph import build_graph

app = FastAPI(title="Patronus Agent API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

agent = build_graph()


class Query(BaseModel):
    query: str


@app.get("/")
def health():
    return {"status": "running"}


@app.post("/query")
def query_endpoint(q: Query):

    try:

        state = agent.invoke({"query": q.query})

        answer = (
            state.get("answer")
            or state.get("answer_text")
            or "No answer generated."
        )

        source = state.get("source", "")

        trace = state.get("trace") or state.get("llm_output") or ""

        return {
            "query": q.query,
            "answer": answer,
            "source": source,
            "trace": trace
        }

    except Exception as e:

        return {
            "query": q.query,
            "answer": "Error processing query.",
            "error": str(e),
            "trace": traceback.format_exc()
        }