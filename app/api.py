"""FastAPI endpoints for hybrid job search and job details."""

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.agent import ChatRequest, ChatResponse, run_chat_turn
from app.config import Settings, get_settings
from app.db import JobStore, get_job_store
from app.embeddings import Embedder, get_local_embedder
from app.memory import (
    ChatMessage,
    PreferenceStore,
    SessionStore,
    UserPreferences,
    get_preference_store,
    get_session_store,
)
from app.models import CompanyType, JobRecord, SearchFilters, SearchResult, SourceName
from app.personalization import (
    EventType,
    FeedbackEvent,
    FeedbackStats,
    FeedbackStore,
    get_feedback_store,
    personalize_query_vector,
    summarize_feedback,
)
from app.search import hybrid_search, matches_filters


class HealthResponse(BaseModel):
    """Health check payload."""

    status: str = "ok"
    storage_backend: str
    active_jobs: int


class SearchRequest(BaseModel):
    """JSON body payload for POST /jobs/search."""

    q: str = ""
    remote: bool | None = None
    company_type: CompanyType | None = None
    source: SourceName | None = None
    location: str | None = None
    company: str | None = None
    user_id: str | None = None
    limit: int = Field(default=20, ge=1, le=100)


class SearchResponse(BaseModel):
    """Ranked search results returned by search endpoints."""

    query: str
    total: int
    personalized: bool = False
    results: list[SearchResult]


class FeedbackRequest(BaseModel):
    """Click, dwell, save, or dismiss event submitted from UI."""

    user_id: str = Field(default="default-user", min_length=1, max_length=100)
    job_id: int = Field(ge=1)
    event_type: EventType
    dwell_seconds: float = Field(default=0.0, ge=0.0, le=3600.0)


class FeedbackListResponse(BaseModel):
    """Recent user feedback events and profile readiness summary."""

    stats: FeedbackStats
    events: list[FeedbackEvent]


class JobListResponse(BaseModel):
    """Paginated list of active jobs."""

    total: int
    items: list[JobRecord]


def get_settings_dep() -> Settings:
    """FastAPI dependency returning application settings."""
    return get_settings()


def get_store_dep(settings: Settings = Depends(get_settings_dep)) -> JobStore:
    """FastAPI dependency returning active job store."""
    return get_job_store(settings)


def get_embedder_dep() -> Embedder:
    """FastAPI dependency returning cached local embedding model."""
    return get_local_embedder()


def get_pref_store_dep(settings: Settings = Depends(get_settings_dep)) -> PreferenceStore:
    """FastAPI dependency returning user preference store."""
    return get_preference_store(settings)


def get_session_store_dep(settings: Settings = Depends(get_settings_dep)) -> SessionStore:
    """FastAPI dependency returning conversational session memory store."""
    return get_session_store(settings)


def get_feedback_store_dep(settings: Settings = Depends(get_settings_dep)) -> FeedbackStore:
    """FastAPI dependency returning click/dwell feedback store."""
    return get_feedback_store(settings)


def _execute_search(
    q: str,
    filters: SearchFilters,
    limit: int,
    user_id: str | None,
    store: JobStore,
    embedder: Embedder,
    feedback_store: FeedbackStore,
    settings: Settings,
) -> SearchResponse:
    cleaned = q.strip()
    base_vec = embedder.embed_query(cleaned) if cleaned else None
    qvec, personalized = personalize_query_vector(
        user_id=user_id,
        base_query_vector=base_vec,
        job_store=store,
        feedback_store=feedback_store,
        embedder=embedder,
        settings=settings,
    )
    results = hybrid_search(
        query=q,
        store=store,
        embedder=embedder,
        filters=filters,
        limit=limit,
        query_vector=qvec,
        settings=settings,
    )
    return SearchResponse(
        query=q,
        total=len(results),
        personalized=personalized,
        results=results,
    )


def create_app() -> FastAPI:
    """Create and configure the Sift FastAPI application."""
    cfg = get_settings()
    origins = [origin.strip() for origin in cfg.cors_origins.split(",") if origin.strip()]
    application = FastAPI(
        title="Sift Job Matching API",
        version="0.8.0",
        description="Hybrid job search, agent chat, and personalization API for Sift.",
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/health", response_model=HealthResponse)
    def health(store: JobStore = Depends(get_store_dep)) -> HealthResponse:
        """Return API health and active job count."""
        return HealthResponse(
            status="ok",
            storage_backend=store.backend_name,
            active_jobs=store.count_active_jobs(),
        )

    @application.get("/jobs", response_model=JobListResponse)
    def list_jobs(
        remote: bool | None = None,
        company_type: CompanyType | None = None,
        source: SourceName | None = None,
        location: str | None = None,
        company: str | None = None,
        limit: int = Query(default=20, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
        store: JobStore = Depends(get_store_dep),
    ) -> JobListResponse:
        """List active jobs with optional structured filters and pagination."""
        filters = SearchFilters(
            remote=remote,
            company_type=company_type,
            source=source,
            location=location,
            company=company,
        )
        matched = [
            job for job in store.list_jobs(active_only=True) if matches_filters(job, filters)
        ]
        return JobListResponse(total=len(matched), items=matched[offset : offset + limit])

    @application.get("/jobs/search", response_model=SearchResponse)
    def search_jobs_get(
        q: str = "",
        remote: bool | None = None,
        company_type: CompanyType | None = None,
        source: SourceName | None = None,
        location: str | None = None,
        company: str | None = None,
        user_id: str | None = None,
        limit: int = Query(default=20, ge=1, le=100),
        store: JobStore = Depends(get_store_dep),
        embedder: Embedder = Depends(get_embedder_dep),
        feedback_store: FeedbackStore = Depends(get_feedback_store_dep),
        settings: Settings = Depends(get_settings_dep),
    ) -> SearchResponse:
        """Search active jobs using hybrid lexical + vector RRF search (plus optional Rocchio)."""
        filters = SearchFilters(
            remote=remote,
            company_type=company_type,
            source=source,
            location=location,
            company=company,
        )
        return _execute_search(
            q=q,
            filters=filters,
            limit=limit,
            user_id=user_id,
            store=store,
            embedder=embedder,
            feedback_store=feedback_store,
            settings=settings,
        )

    @application.post("/jobs/search", response_model=SearchResponse)
    def search_jobs_post(
        payload: SearchRequest,
        store: JobStore = Depends(get_store_dep),
        embedder: Embedder = Depends(get_embedder_dep),
        feedback_store: FeedbackStore = Depends(get_feedback_store_dep),
        settings: Settings = Depends(get_settings_dep),
    ) -> SearchResponse:
        """Search active jobs via JSON POST body."""
        filters = SearchFilters(
            remote=payload.remote,
            company_type=payload.company_type,
            source=payload.source,
            location=payload.location,
            company=payload.company,
        )
        return _execute_search(
            q=payload.q,
            filters=filters,
            limit=payload.limit,
            user_id=payload.user_id,
            store=store,
            embedder=embedder,
            feedback_store=feedback_store,
            settings=settings,
        )

    @application.get("/jobs/{job_id}", response_model=JobRecord)
    def get_job_details(
        job_id: int,
        store: JobStore = Depends(get_store_dep),
    ) -> JobRecord:
        """Return full details for a single job posting."""
        job = store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
        return job

    @application.post("/chat", response_model=ChatResponse)
    def chat_with_agent(
        payload: ChatRequest,
        store: JobStore = Depends(get_store_dep),
        embedder: Embedder = Depends(get_embedder_dep),
        pref_store: PreferenceStore = Depends(get_pref_store_dep),
        session_store: SessionStore = Depends(get_session_store_dep),
        feedback_store: FeedbackStore = Depends(get_feedback_store_dep),
        settings: Settings = Depends(get_settings_dep),
    ) -> ChatResponse:
        """Run one conversational turn with strict tools and dual-tier memory."""
        return run_chat_turn(
            request=payload,
            job_store=store,
            embedder=embedder,
            pref_store=pref_store,
            session_store=session_store,
            settings=settings,
            feedback_store=feedback_store,
        )

    @application.post("/feedback", response_model=FeedbackStats)
    def record_feedback(
        payload: FeedbackRequest,
        store: JobStore = Depends(get_store_dep),
        feedback_store: FeedbackStore = Depends(get_feedback_store_dep),
    ) -> FeedbackStats:
        """Record a click, dwell-time, save, or dismiss interaction for Rocchio."""
        if store.get_job(payload.job_id) is None:
            raise HTTPException(status_code=404, detail=f"Job {payload.job_id} not found")
        feedback_store.record_event(
            FeedbackEvent(
                user_id=payload.user_id,
                job_id=payload.job_id,
                event_type=payload.event_type,
                dwell_seconds=payload.dwell_seconds,
            )
        )
        return summarize_feedback(payload.user_id, feedback_store)

    @application.get("/feedback/{user_id}", response_model=FeedbackListResponse)
    def get_user_feedback(
        user_id: str,
        feedback_store: FeedbackStore = Depends(get_feedback_store_dep),
    ) -> FeedbackListResponse:
        """Return feedback summary and recent interaction events for a user."""
        return FeedbackListResponse(
            stats=summarize_feedback(user_id, feedback_store),
            events=feedback_store.list_events(user_id, limit=50),
        )

    @application.get("/preferences/{user_id}", response_model=UserPreferences)
    def get_preferences(
        user_id: str,
        pref_store: PreferenceStore = Depends(get_pref_store_dep),
    ) -> UserPreferences:
        """Return saved lasting preferences for a user."""
        return pref_store.get_preferences(user_id)

    @application.put("/preferences/{user_id}", response_model=UserPreferences)
    def put_preferences(
        user_id: str,
        prefs: UserPreferences,
        pref_store: PreferenceStore = Depends(get_pref_store_dep),
    ) -> UserPreferences:
        """Overwrite saved lasting preferences for a user."""
        return pref_store.save_preferences(prefs.model_copy(update={"user_id": user_id}))

    @application.get("/sessions/{session_id}", response_model=list[ChatMessage])
    def get_session_history(
        session_id: str,
        session_store: SessionStore = Depends(get_session_store_dep),
    ) -> list[ChatMessage]:
        """Return recent session messages stored in Redis or in-memory fallback."""
        return session_store.get_history(session_id)

    return application


app = create_app()
