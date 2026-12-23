"""Chat agent with Pydantic v2 strict tools, Postgres preferences, and Redis memory."""

import json
import re
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.config import Settings, get_settings
from app.db import JobStore
from app.embeddings import Embedder
from app.memory import ChatMessage, PreferenceStore, SessionStore, UserPreferences
from app.models import CompanyType, JobRecord, SearchFilters
from app.personalization import FeedbackStore, personalize_query_vector
from app.search import hybrid_search


class SearchJobsToolInput(BaseModel):
    """Strict Pydantic v2 arguments for the search_jobs tool."""

    model_config = ConfigDict(strict=True, extra="forbid")

    query: str = Field(description="Role, skills, or tech keywords to search for.")
    remote: bool | None = Field(default=None, description="Restrict to remote roles if True.")
    company_type: CompanyType | None = Field(
        default=None,
        description="Filter by 'startup' or 'large'.",
    )
    location: str | None = Field(default=None, description="City or country constraint.")
    company: str | None = Field(default=None, description="Specific company name filter.")
    limit: int = Field(default=5, ge=1, le=20, description="Max results to return.")


class GetJobDetailsToolInput(BaseModel):
    """Strict Pydantic v2 arguments for the get_job_details tool."""

    model_config = ConfigDict(strict=True, extra="forbid")

    job_id: int = Field(ge=1, description="Integer ID of the job posting.")


class SavePreferencesToolInput(BaseModel):
    """Strict Pydantic v2 arguments for updating persistent user preferences."""

    model_config = ConfigDict(strict=True, extra="forbid")

    preferred_roles: list[str] | None = None
    preferred_locations: list[str] | None = None
    remote_only: bool | None = None
    company_type: CompanyType | None = None
    excluded_companies: list[str] | None = None
    reset: bool = False


class GetPreferencesToolInput(BaseModel):
    """Strict empty arguments for fetching current saved user preferences."""

    model_config = ConfigDict(strict=True, extra="forbid")


class ToolCallTrace(BaseModel):
    """Recorded strict tool invocation returned with agent responses."""

    model_config = ConfigDict(extra="forbid")

    name: str
    arguments: dict[str, Any]
    result_count: int | None = None


class ChatRequest(BaseModel):
    """Incoming chat message payload."""

    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(default="default-user", min_length=1, max_length=100)
    session_id: str = Field(default="default-session", min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    """Agent chat response including matched jobs, memory state, and mock indicator."""

    model_config = ConfigDict(extra="forbid")

    reply: str
    user_id: str
    session_id: str
    jobs: list[JobRecord] = Field(default_factory=list)
    preferences: UserPreferences
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    is_mock: bool
    preference_backend: str
    session_backend: str


def _strict_tool_schema(model_cls: type[BaseModel], name: str, description: str) -> dict[str, Any]:
    """Build an OpenAI-compatible strict JSON tool schema from a Pydantic v2 model."""
    schema = model_cls.model_json_schema()
    schema["additionalProperties"] = False
    schema["required"] = list(schema.get("properties", {}).keys())
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "strict": True,
            "parameters": schema,
        },
    }


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    _strict_tool_schema(
        SearchJobsToolInput,
        "search_jobs",
        "Search active tech jobs using hybrid lexical + semantic search and filters.",
    ),
    _strict_tool_schema(
        GetJobDetailsToolInput,
        "get_job_details",
        "Fetch full description and metadata for a specific job ID.",
    ),
    _strict_tool_schema(
        SavePreferencesToolInput,
        "save_preferences",
        "Persist lasting user constraints (roles, locations, remote_only, company_type, exclusions).",
    ),
    _strict_tool_schema(
        GetPreferencesToolInput,
        "get_preferences",
        "Read saved persistent user preferences.",
    ),
]


class SiftToolExecutor:
    """Executes strict Pydantic v2 validated tools against Sift stores."""

    def __init__(
        self,
        user_id: str,
        job_store: JobStore,
        embedder: Embedder,
        pref_store: PreferenceStore,
        settings: Settings,
        feedback_store: FeedbackStore | None = None,
        query_vector_override: list[float] | None = None,
    ) -> None:
        self.user_id = user_id
        self.job_store = job_store
        self.embedder = embedder
        self.pref_store = pref_store
        self.settings = settings
        self.feedback_store = feedback_store
        self.query_vector_override = query_vector_override
        self.collected_jobs: list[JobRecord] = []
        self.traces: list[ToolCallTrace] = []

    def execute(self, name: str, raw_arguments: dict[str, Any] | str) -> dict[str, Any]:
        """Validate arguments strictly with Pydantic v2 and invoke tool."""
        parsed_args = (
            json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
        )

        if name == "search_jobs":
            args = SearchJobsToolInput.model_validate(parsed_args, strict=True)
            prefs = self.pref_store.get_preferences(self.user_id)
            filters = SearchFilters(
                remote=args.remote if args.remote is not None else prefs.remote_only,
                company_type=args.company_type or prefs.company_type,
                location=args.location
                or (prefs.preferred_locations[0] if prefs.preferred_locations else None),
                company=args.company,
            )
            qvec = self.query_vector_override
            if qvec is None and self.feedback_store is not None:
                base_qvec = (
                    self.embedder.embed_query(args.query.strip())
                    if args.query.strip()
                    else None
                )
                qvec, _ = personalize_query_vector(
                    user_id=self.user_id,
                    base_query_vector=base_qvec,
                    job_store=self.job_store,
                    feedback_store=self.feedback_store,
                    embedder=self.embedder,
                    settings=self.settings,
                )

            results = hybrid_search(
                query=args.query,
                store=self.job_store,
                embedder=self.embedder,
                filters=filters,
                limit=args.limit * 2,
                query_vector=qvec,
                settings=self.settings,
            )
            excluded = {c.lower() for c in prefs.excluded_companies}
            filtered_jobs = [
                res.job for res in results if res.job.company.lower() not in excluded
            ][: args.limit]
            self.collected_jobs = filtered_jobs
            self.traces.append(
                ToolCallTrace(
                    name=name,
                    arguments=args.model_dump(),
                    result_count=len(filtered_jobs),
                )
            )
            return {
                "count": len(filtered_jobs),
                "jobs": [
                    {
                        "id": j.id,
                        "title": j.title,
                        "company": j.company,
                        "company_type": j.company_type,
                        "location": j.location,
                        "remote": j.remote,
                        "url": j.url,
                    }
                    for j in filtered_jobs
                ],
            }

        if name == "get_job_details":
            args = GetJobDetailsToolInput.model_validate(parsed_args, strict=True)
            job = self.job_store.get_job(args.job_id)
            if job is not None:
                self.collected_jobs = [job]
            self.traces.append(
                ToolCallTrace(
                    name=name,
                    arguments=args.model_dump(),
                    result_count=1 if job else 0,
                )
            )
            return job.model_dump(mode="json") if job else {"error": "Job not found"}

        if name == "save_preferences":
            args = SavePreferencesToolInput.model_validate(parsed_args, strict=True)
            if args.reset:
                updated = UserPreferences(user_id=self.user_id)
            else:
                current = self.pref_store.get_preferences(self.user_id)
                updated = current.model_copy(
                    update={
                        "preferred_roles": (
                            args.preferred_roles
                            if args.preferred_roles is not None
                            else current.preferred_roles
                        ),
                        "preferred_locations": (
                            args.preferred_locations
                            if args.preferred_locations is not None
                            else current.preferred_locations
                        ),
                        "remote_only": (
                            args.remote_only
                            if args.remote_only is not None
                            else current.remote_only
                        ),
                        "company_type": (
                            args.company_type
                            if args.company_type is not None
                            else current.company_type
                        ),
                        "excluded_companies": (
                            args.excluded_companies
                            if args.excluded_companies is not None
                            else current.excluded_companies
                        ),
                    }
                )
            saved = self.pref_store.save_preferences(updated)
            self.traces.append(ToolCallTrace(name=name, arguments=args.model_dump()))
            return saved.model_dump(mode="json")

        if name == "get_preferences":
            GetPreferencesToolInput.model_validate(parsed_args, strict=True)
            prefs = self.pref_store.get_preferences(self.user_id)
            self.traces.append(ToolCallTrace(name=name, arguments={}))
            return prefs.model_dump(mode="json")

        raise ValueError(f"Unknown tool: {name}")


_JOB_ID_RE = re.compile(r"(?:job|id|#)\s*(\d+)\b", re.IGNORECASE)
_EXCLUDE_COMPANY_RE = re.compile(
    r"\b(?:exclude|skip|hide|avoid)\s+([a-z0-9.-]+(?:\s+[a-z0-9.-]+)*?)"
    r"(?=\s+(?:and|or|but|remember|prefer|please|from|for|in)\b|[,.!?]|$)",
    re.IGNORECASE,
)
_IN_LOCATION_RE = re.compile(r"\bin\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)")

_LOCATION_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("bengaluru", "Bengaluru"),
    ("bangalore", "Bengaluru"),
    ("hyderabad", "Hyderabad"),
    ("pune", "Pune"),
    ("mumbai", "Mumbai"),
    ("delhi", "Delhi"),
    ("gurgaon", "Gurugram"),
    ("gurugram", "Gurugram"),
    ("noida", "Noida"),
    ("india", "India"),
    ("london", "London"),
    ("san francisco", "San Francisco"),
    ("new york", "New York"),
    ("usa", "United States"),
)

_ROLE_KEYWORDS: tuple[str, ...] = (
    "python",
    "backend",
    "frontend",
    "full stack",
    "fullstack",
    "machine learning",
    "ml",
    "ai",
    "llm",
    "data engineer",
    "data scientist",
    "data analyst",
    "devops",
    "sre",
    "kubernetes",
    "security",
    "qa",
    "sdet",
    "rust",
    "golang",
    "go",
    "typescript",
    "react",
    "next.js",
    "distributed systems",
    "platform",
    "infra",
    "mobile",
    "ios",
    "android",
)


def _extract_location_hint(text: str) -> str | None:
    low = text.lower()
    for needle, canonical in _LOCATION_KEYWORDS:
        if re.search(rf"\b{re.escape(needle)}\b", low):
            return canonical
    match = _IN_LOCATION_RE.search(text)
    if match:
        candidate = match.group(1).strip()
        if candidate.lower() not in {"python", "java", "rust", "go", "react", "ml", "ai", "remote"}:
            return candidate
    return None


def _extract_role_terms(text: str) -> list[str]:
    low = text.lower()
    found: list[str] = []
    for kw in _ROLE_KEYWORDS:
        if re.search(rf"\b{re.escape(kw)}\b", low) and kw not in found:
            found.append(kw)
    return found


def _extract_remote_hint(text: str) -> bool | None:
    low = text.lower()
    if re.search(r"\b(?:onsite|in[-\s]?office|non[-\s]?remote|not remote)\b", low):
        return False
    if re.search(r"\bremote\b", low):
        return True
    return None


def _extract_company_type(text: str) -> CompanyType | None:
    low = text.lower()
    if re.search(r"\bstartups?\b", low):
        return "startup"
    if re.search(r"\b(?:large|enterprise|big tech)\b", low):
        return "large"
    return None


def _is_persistent_preference_intent(text: str) -> bool:
    low = text.lower()
    return any(
        phrase in low
        for phrase in (
            "remember",
            "save my",
            "my preference",
            "prefer ",
            "i only want",
            "always ",
            "never show",
            "exclude ",
            "avoid ",
            "skip ",
            "hide ",
            "reset my preference",
            "clear my preference",
        )
    )


def _run_mock_planner(
    message: str,
    history: list[ChatMessage],
    executor: SiftToolExecutor,
) -> str:
    """Deterministic mock planner that translates chat turns into strict tool calls."""
    low = message.lower().strip()

    if "reset my preference" in low or "clear my preference" in low:
        executor.execute("save_preferences", {"reset": True})
        return "Cleared your saved job preferences. (Mock agent — set OPENAI_API_KEY in .env for live LLM mode.)"

    if re.search(r"\b(?:what are|show|get|view|list)\b.*\bpreferences?\b", low):
        prefs = executor.execute("get_preferences", {})
        return (
            f"Saved preferences: roles={prefs['preferred_roles']}, "
            f"locations={prefs['preferred_locations']}, remote_only={prefs['remote_only']}, "
            f"company_type={prefs['company_type']}. (Mock agent)"
        )

    detail_match = _JOB_ID_RE.search(message)
    if detail_match and any(w in low for w in ("detail", "more about", "describe", "tell me about", "open", "show job")):
        job_id = int(detail_match.group(1))
        data = executor.execute("get_job_details", {"job_id": job_id})
        if "error" in data:
            return f"Could not find job #{job_id}. (Mock agent)"
        return (
            f"Job #{data['id']}: {data['title']} at {data['company']} ({data['location']}, "
            f"{'Remote' if data['remote'] else 'Onsite/Hybrid'}). "
            f"Summary: {data['description'][:240]}... (Mock agent)"
        )

    roles_here = _extract_role_terms(message)
    location_here = _extract_location_hint(message)
    remote_here = _extract_remote_hint(message)
    ctype_here = _extract_company_type(message)

    excluded_here: list[str] | None = None
    excl_match = _EXCLUDE_COMPANY_RE.search(message)
    if excl_match and any(word in low for word in ("exclude", "avoid", "skip", "hide")):
        candidate = excl_match.group(1).strip(" .")
        if candidate:
            current_excl = executor.pref_store.get_preferences(executor.user_id).excluded_companies
            if candidate not in current_excl:
                excluded_here = [*current_excl, candidate]

    if _is_persistent_preference_intent(message):
        save_args: dict[str, Any] = {}
        if roles_here:
            save_args["preferred_roles"] = roles_here
        if location_here:
            save_args["preferred_locations"] = [location_here]
        if remote_here is not None:
            save_args["remote_only"] = remote_here
        if ctype_here is not None:
            save_args["company_type"] = ctype_here
        if excluded_here is not None:
            save_args["excluded_companies"] = excluded_here
        if save_args:
            executor.execute("save_preferences", save_args)

    # Inherit role query from session history on conversational follow-ups ("what about remote?").
    current_prefs = executor.pref_store.get_preferences(executor.user_id)
    query_terms = list(roles_here)
    if not query_terms:
        for prev in reversed(history):
            if prev.role == "user":
                prev_roles = _extract_role_terms(prev.content)
                if prev_roles:
                    query_terms = prev_roles
                    break
    if not query_terms and current_prefs.preferred_roles:
        query_terms = list(current_prefs.preferred_roles)

    query_text = " ".join(query_terms) if query_terms else message
    # If user only changed constraints ("only startups", "in India"), keep semantic search focused.
    if not roles_here and (location_here or remote_here is not None or ctype_here):
        if current_prefs.preferred_roles:
            query_text = " ".join(current_prefs.preferred_roles)
        elif query_terms:
            query_text = " ".join(query_terms)
        elif _is_persistent_preference_intent(message):
            query_text = ""

    search_args: dict[str, Any] = {"query": query_text, "limit": 5}
    if remote_here is not None:
        search_args["remote"] = remote_here
    if ctype_here is not None:
        search_args["company_type"] = ctype_here
    if location_here is not None:
        search_args["location"] = location_here

    res = executor.execute("search_jobs", search_args)
    count = res["count"]
    if count == 0:
        return (
            "No matching active tech roles found for those filters. "
            "Try broadening your location or role keywords. (Mock agent)"
        )
    top_lines = [
        f"- [{j['id']}] {j['title']} at {j['company']} ({j['location']})"
        for j in res["jobs"][:3]
    ]
    return (
        f"Found {count} matching role(s):\n" + "\n".join(top_lines) + "\n(Mock agent)"
    )


def _run_openai_agent(
    message: str,
    history: list[ChatMessage],
    prefs: UserPreferences,
    executor: SiftToolExecutor,
    settings: Settings,
) -> str:
    """Execute real OpenAI tool-calling loop when OPENAI_API_KEY is configured."""
    system_prompt = (
        "You are Sift, a concise tech job-matching assistant. Use tools strictly for all "
        "job searches, job details, and saving lasting user preferences. "
        f"Current saved preferences: {prefs.model_dump(mode='json')}"
    )
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for msg in history[-8:]:
        messages.append({"role": msg.role, "content": msg.content})
    messages.append({"role": "user", "content": message})

    headers = {
        "Authorization": f"Bearer {settings.openai_api_key}",
        "Content-Type": "application/json",
    }
    with httpx.Client(timeout=30.0) as client:
        for _ in range(4):
            resp = client.post(
                "https://api.openai.com/v1/chat/completions",
                headers=headers,
                json={
                    "model": settings.openai_model,
                    "messages": messages,
                    "tools": TOOL_DEFINITIONS,
                    "tool_choice": "auto",
                },
            )
            resp.raise_for_status()
            choice = resp.json()["choices"][0]["message"]
            tool_calls = choice.get("tool_calls") or []
            if not tool_calls:
                return str(choice.get("content") or "").strip()

            messages.append(choice)
            for tc in tool_calls:
                fn = tc["function"]
                try:
                    result = executor.execute(fn["name"], fn["arguments"])
                except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                    result = {"error": str(exc)}
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": json.dumps(result),
                    }
                )
        final_resp = client.post(
            "https://api.openai.com/v1/chat/completions",
            headers=headers,
            json={
                "model": settings.openai_model,
                "messages": messages,
                "tools": TOOL_DEFINITIONS,
                "tool_choice": "none",
            },
        )
        final_resp.raise_for_status()
        final_choice = final_resp.json()["choices"][0]["message"]
        return str(final_choice.get("content") or "Completed tool execution.").strip()


def run_chat_turn(
    request: ChatRequest,
    job_store: JobStore,
    embedder: Embedder,
    pref_store: PreferenceStore,
    session_store: SessionStore,
    settings: Settings | None = None,
    feedback_store: FeedbackStore | None = None,
) -> ChatResponse:
    """Process one conversational turn using strict tools and persistent/session memory."""
    cfg = settings or get_settings()
    history = session_store.get_history(request.session_id, user_id=request.user_id)
    prefs = pref_store.get_preferences(request.user_id)

    executor = SiftToolExecutor(
        user_id=request.user_id,
        job_store=job_store,
        embedder=embedder,
        pref_store=pref_store,
        settings=cfg,
        feedback_store=feedback_store,
    )

    use_live_llm = cfg.llm_provider.lower() == "openai" and bool(cfg.openai_api_key.strip())
    if use_live_llm:
        reply = _run_openai_agent(request.message, history, prefs, executor, cfg)
        is_mock = False
    else:
        reply = _run_mock_planner(request.message, history, executor)
        is_mock = True

    session_store.append_messages(
        request.session_id,
        [
            ChatMessage(role="user", content=request.message),
            ChatMessage(role="assistant", content=reply),
        ],
        user_id=request.user_id,
    )
    updated_prefs = pref_store.get_preferences(request.user_id)
    return ChatResponse(
        reply=reply,
        user_id=request.user_id,
        session_id=request.session_id,
        jobs=executor.collected_jobs,
        preferences=updated_prefs,
        tool_calls=executor.traces,
        is_mock=is_mock,
        preference_backend=pref_store.backend_name,
        session_backend=session_store.backend_name,
    )
