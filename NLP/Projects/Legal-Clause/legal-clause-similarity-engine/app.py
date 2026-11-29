
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.utils import load_model_artifacts
from src.similarity import retrieve_top_k


PROJECT_ROOT = Path(__file__).resolve().parent

# Store loaded model artifacts for reuse
artifacts = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model artifacts once when the API starts."""
    try:
        (
            artifacts["word2vec_model"],
            artifacts["clause_vectors"],
            artifacts["clauses"],
        ) = load_model_artifacts()

        print("Legal Clause Similarity Engine loaded successfully.")

    except Exception as exc:
        raise RuntimeError(
            f"Failed to load model artifacts: {exc}"
        ) from exc

    yield
    artifacts.clear()


app = FastAPI(
    title="Legal Clause Similarity Engine",
    description="Retrieve semantically similar legal clauses using Word2Vec.",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount(
    "/static",
    StaticFiles(directory=PROJECT_ROOT / "static"),
    name="static",
)


# Allow a local frontend to call the API.
# Adjust the origins to match your frontend development server.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SearchRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        description="Legal clause to search for",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of similar clauses to return",
    )
    clause_type: str | None = Field(
        default=None,
        max_length=200,
        description="Optional clause category filter",
    )


@app.get("/")
def home():
    return FileResponse(PROJECT_ROOT / "templates" / "index.html")


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": "word2vec_model" in artifacts,
    }


@app.get("/clause-types")
def clause_types():
    """Return available clause categories and the size of the library."""
    if "clauses" not in artifacts:
        raise HTTPException(
            status_code=503,
            detail="Model artifacts are not loaded.",
        )

    counts = {}
    for clause in artifacts["clauses"]:
        clause_type = str(clause.get("clause_type", "Unknown"))
        counts[clause_type] = counts.get(clause_type, 0) + 1

    return {
        "clause_count": len(artifacts["clauses"]),
        "clause_types": [
            {"name": name, "count": count}
            for name, count in sorted(
                counts.items(),
                key=lambda item: item[0].casefold(),
            )
        ],
    }


@app.post("/search")
def search_clauses(request: SearchRequest):
    """Retrieve the top-K clauses most similar to the query."""

    if "word2vec_model" not in artifacts:
        raise HTTPException(
            status_code=503,
            detail="Model artifacts are not loaded.",
        )

    try:
        results = retrieve_top_k(
            query=request.query,
            word2vec_model=artifacts["word2vec_model"],
            clause_vectors=artifacts["clause_vectors"],
            clauses=artifacts["clauses"],
            top_k=request.top_k,
            clause_type=request.clause_type,
        )

        return {
            "query": request.query,
            "count": len(results),
            "results": results,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Clause search failed: {exc}",
        ) from exc
