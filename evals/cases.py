"""55-case deterministic evaluation dataset covering search, agent tools, and memory."""

from typing import Literal

from pydantic import BaseModel, Field

from app.models import JobRecord


class EvalCase(BaseModel):
    """Single reproducible evaluation case."""

    case_id: str
    category: Literal["search", "agent_tools", "memory", "filtering_edge"]
    turns: list[str]
    user_id: str = "eval-user"
    session_id: str = "eval-session"
    expected_tools: list[str] = Field(default_factory=list)
    expected_top_companies: list[str] = Field(default_factory=list)
    expected_job_ids: list[int] = Field(default_factory=list)
    forbidden_companies: list[str] = Field(default_factory=list)
    expected_remote: bool | None = None
    expected_company_type: Literal["startup", "large"] | None = None
    expected_pref_remote: bool | None = None
    expected_pref_company_type: Literal["startup", "large"] | None = None
    expected_pref_location: str | None = None
    expect_empty_jobs: bool = False
    use_new_session_on_last_turn: bool = False


def build_eval_corpus() -> list[JobRecord]:
    """Return 16 representative normalized tech jobs across startups, large, India, and remote."""
    return [
        JobRecord(
            title="Senior Backend Python Engineer",
            company="Sarvam AI",
            company_type="startup",
            location="Bengaluru, India",
            remote=False,
            description="FastAPI, Python, PostgreSQL, distributed microservices, and inference APIs.",
            url="https://eval.sift/jobs/1",
            source="ashby",
        ),
        JobRecord(
            title="ML Systems Engineer - LLM Inference",
            company="Modal",
            company_type="startup",
            location="Remote",
            remote=True,
            description="PyTorch, CUDA, distributed GPU scheduling, and LLM inference.",
            url="https://eval.sift/jobs/2",
            source="ashby",
        ),
        JobRecord(
            title="Site Reliability Engineer",
            company="GitLab",
            company_type="large",
            location="Remote - India",
            remote=True,
            description="Kubernetes, Terraform, Prometheus observability, and CI/CD infrastructure.",
            url="https://eval.sift/jobs/3",
            source="greenhouse",
        ),
        JobRecord(
            title="Frontend Engineer (Next.js / React)",
            company="Vercel",
            company_type="startup",
            location="Remote",
            remote=True,
            description="TypeScript, React, Next.js App Router, and developer experience.",
            url="https://eval.sift/jobs/4",
            source="greenhouse",
        ),
        JobRecord(
            title="Staff Security Engineer",
            company="Supabase",
            company_type="startup",
            location="Remote",
            remote=True,
            description="AppSec, cloud security, PostgreSQL hardening, and threat modeling.",
            url="https://eval.sift/jobs/5",
            source="ashby",
        ),
        JobRecord(
            title="SDE 2 Infra",
            company="FamPay",
            company_type="startup",
            location="Bengaluru, India",
            remote=False,
            description="Backend Go and Python infrastructure, AWS, Kubernetes, and payments.",
            url="https://eval.sift/jobs/6",
            source="lever",
        ),
        JobRecord(
            title="QA Automation Engineer (SDET)",
            company="Druva",
            company_type="startup",
            location="Pune, India",
            remote=False,
            description="Python pytest automation, API testing, and CI pipelines.",
            url="https://eval.sift/jobs/7",
            source="greenhouse",
        ),
        JobRecord(
            title="Senior Data Engineer",
            company="Meesho",
            company_type="startup",
            location="Bengaluru, India",
            remote=False,
            description="Spark, Kafka, Airflow, lakehouse ETL pipelines, and Python.",
            url="https://eval.sift/jobs/8",
            source="lever",
        ),
        JobRecord(
            title="Applied AI Research Scientist",
            company="Anthropic",
            company_type="startup",
            location="San Francisco, CA",
            remote=False,
            description="Large language models, RLHF, alignment, and Python PyTorch research.",
            url="https://eval.sift/jobs/9",
            source="greenhouse",
        ),
        JobRecord(
            title="Distributed Systems Engineer (Rust / Go)",
            company="Tailscale",
            company_type="startup",
            location="Remote",
            remote=True,
            description="Networking, WireGuard, Go, Rust, and zero-trust mesh infrastructure.",
            url="https://eval.sift/jobs/10",
            source="greenhouse",
        ),
        JobRecord(
            title="Backend Platform Engineer",
            company="CRED",
            company_type="startup",
            location="Bengaluru, India",
            remote=False,
            description="High-throughput Java and Python fintech backend services.",
            url="https://eval.sift/jobs/11",
            source="lever",
        ),
        JobRecord(
            title="DevOps & Cloud Platform Engineer",
            company="Grafana Labs",
            company_type="startup",
            location="Remote - India",
            remote=True,
            description="Kubernetes, Terraform, Helm, Go, and multi-cloud observability.",
            url="https://eval.sift/jobs/12",
            source="greenhouse",
        ),
        JobRecord(
            title="Senior Data Scientist",
            company="Stripe",
            company_type="large",
            location="Bengaluru, India",
            remote=False,
            description="Fraud modeling, Python ML pipelines, causal inference, and SQL.",
            url="https://eval.sift/jobs/13",
            source="greenhouse",
        ),
        JobRecord(
            title="Mobile Engineer (Android / Kotlin)",
            company="Linear",
            company_type="startup",
            location="Remote",
            remote=True,
            description="Offline-first sync engine, Kotlin, TypeScript, and mobile performance.",
            url="https://eval.sift/jobs/14",
            source="ashby",
        ),
        JobRecord(
            title="Backend Engineer - Database Kernel",
            company="Neon",
            company_type="startup",
            location="Remote",
            remote=True,
            description="Postgres storage engine, Rust, C, and serverless compute.",
            url="https://eval.sift/jobs/15",
            source="lever",
        ),
        JobRecord(
            title="Forward Deployed Software Engineer",
            company="Palantir",
            company_type="large",
            location="New York, NY",
            remote=False,
            description="Full stack Python, TypeScript, and enterprise data integration.",
            url="https://eval.sift/jobs/16",
            source="lever",
        ),
    ]


def build_eval_cases() -> list[EvalCase]:
    """Return 55 labeled evaluation cases across all Sift capabilities."""
    cases: list[EvalCase] = [
        # --- Search & Hybrid RRF (20 cases) ---
        EvalCase(case_id="search_01", category="search", turns=["Find Python backend jobs in India"], expected_tools=["search_jobs"], expected_top_companies=["Sarvam AI", "FamPay", "CRED", "Druva"]),
        EvalCase(case_id="search_02", category="search", turns=["Find remote ML inference jobs"], expected_tools=["search_jobs"], expected_top_companies=["Modal"], expected_remote=True),
        EvalCase(case_id="search_03", category="search", turns=["Kubernetes SRE roles in India"], expected_tools=["search_jobs"], expected_top_companies=["GitLab", "Grafana Labs", "FamPay"]),
        EvalCase(case_id="search_04", category="search", turns=["Frontend Next.js React jobs"], expected_tools=["search_jobs"], expected_top_companies=["Vercel"]),
        EvalCase(case_id="search_05", category="search", turns=["Remote security engineer jobs"], expected_tools=["search_jobs"], expected_top_companies=["Supabase"], expected_remote=True),
        EvalCase(case_id="search_06", category="search", turns=["QA automation SDET jobs in Pune"], expected_tools=["search_jobs"], expected_top_companies=["Druva"]),
        EvalCase(case_id="search_07", category="search", turns=["Data engineer Kafka Spark in Bengaluru"], expected_tools=["search_jobs"], expected_top_companies=["Meesho"]),
        EvalCase(case_id="search_08", category="search", turns=["Rust distributed systems remote"], expected_tools=["search_jobs"], expected_top_companies=["Tailscale", "Neon"], expected_remote=True),
        EvalCase(case_id="search_09", category="search", turns=["Remote startup devops in India"], expected_tools=["search_jobs"], expected_top_companies=["Grafana Labs"], expected_remote=True, expected_company_type="startup"),
        EvalCase(case_id="search_10", category="search", turns=["Large company data scientist in Bengaluru"], expected_tools=["search_jobs"], expected_top_companies=["Stripe"], expected_company_type="large"),
        EvalCase(case_id="search_11", category="search", turns=["AI research scientist PyTorch San Francisco"], expected_tools=["search_jobs"], expected_top_companies=["Anthropic"]),
        EvalCase(case_id="search_12", category="search", turns=["Postgres database kernel Rust remote"], expected_tools=["search_jobs"], expected_top_companies=["Neon"], expected_remote=True),
        EvalCase(case_id="search_13", category="search", turns=["Mobile Android Kotlin remote startup"], expected_tools=["search_jobs"], expected_top_companies=["Linear"], expected_remote=True, expected_company_type="startup"),
        EvalCase(case_id="search_14", category="search", turns=["Backend fintech payments Bengaluru"], expected_tools=["search_jobs"], expected_top_companies=["FamPay", "CRED", "Stripe"]),
        EvalCase(case_id="search_15", category="search", turns=["Remote TypeScript React startup"], expected_tools=["search_jobs"], expected_top_companies=["Vercel", "Linear"], expected_remote=True, expected_company_type="startup"),
        EvalCase(case_id="search_16", category="search", turns=["Large enterprise remote SRE India"], expected_tools=["search_jobs"], expected_top_companies=["GitLab"], expected_remote=True, expected_company_type="large"),
        EvalCase(case_id="search_17", category="search", turns=["Python FastAPI microservices Bengaluru startup"], expected_tools=["search_jobs"], expected_top_companies=["Sarvam AI"], expected_company_type="startup"),
        EvalCase(case_id="search_18", category="search", turns=["Cloud observability Terraform Go remote"], expected_tools=["search_jobs"], expected_top_companies=["Grafana Labs", "GitLab"], expected_remote=True),
        EvalCase(case_id="search_19", category="search", turns=["Data engineering lakehouse ETL Bengaluru"], expected_tools=["search_jobs"], expected_top_companies=["Meesho"]),
        EvalCase(case_id="search_20", category="search", turns=["WireGuard networking Go Rust remote"], expected_tools=["search_jobs"], expected_top_companies=["Tailscale"], expected_remote=True),

        # --- Agent Strict Tool Routing (15 cases) ---
        EvalCase(case_id="tool_01", category="agent_tools", turns=["Tell me more about job #1"], expected_tools=["get_job_details"], expected_job_ids=[1]),
        EvalCase(case_id="tool_02", category="agent_tools", turns=["Show job details for id 2"], expected_tools=["get_job_details"], expected_job_ids=[2]),
        EvalCase(case_id="tool_03", category="agent_tools", turns=["Open job #5 details"], expected_tools=["get_job_details"], expected_job_ids=[5]),
        EvalCase(case_id="tool_04", category="agent_tools", turns=["Describe job 10"], expected_tools=["get_job_details"], expected_job_ids=[10]),
        EvalCase(case_id="tool_05", category="agent_tools", turns=["What are my preferences?"], expected_tools=["get_preferences"], expect_empty_jobs=True),
        EvalCase(case_id="tool_06", category="agent_tools", turns=["Show my saved preferences"], expected_tools=["get_preferences"], expect_empty_jobs=True),
        EvalCase(case_id="tool_07", category="agent_tools", turns=["Remember I only want remote startup roles"], expected_tools=["save_preferences", "search_jobs"], expected_pref_remote=True, expected_pref_company_type="startup"),
        EvalCase(case_id="tool_08", category="agent_tools", turns=["Save my preference for Bengaluru backend jobs"], expected_tools=["save_preferences", "search_jobs"], expected_pref_location="Bengaluru"),
        EvalCase(case_id="tool_09", category="agent_tools", turns=["I prefer remote ML roles"], expected_tools=["save_preferences", "search_jobs"], expected_pref_remote=True),
        EvalCase(case_id="tool_10", category="agent_tools", turns=["Remember I prefer startups in India"], expected_tools=["save_preferences", "search_jobs"], expected_pref_company_type="startup", expected_pref_location="India"),
        EvalCase(case_id="tool_11", category="agent_tools", turns=["Remember I prefer startups", "Reset my preferences"], expected_tools=["save_preferences"], expect_empty_jobs=True),
        EvalCase(case_id="tool_12", category="agent_tools", turns=["Exclude Palantir and remember I prefer backend"], expected_tools=["save_preferences", "search_jobs"], forbidden_companies=["Palantir"]),
        EvalCase(case_id="tool_13", category="agent_tools", turns=["Find python backend jobs", "What about remote?"], expected_tools=["search_jobs"], expected_remote=True),
        EvalCase(case_id="tool_14", category="agent_tools", turns=["Find ML jobs", "Only startups please"], expected_tools=["search_jobs"], expected_company_type="startup"),
        EvalCase(case_id="tool_15", category="agent_tools", turns=["Find data engineer roles", "In Bengaluru"], expected_tools=["search_jobs"], expected_top_companies=["Meesho"]),

        # --- Lasting Preference & Session Memory (10 cases) ---
        EvalCase(case_id="mem_01", category="memory", user_id="m1", turns=["Remember I only want remote roles", "Find python jobs"], expected_remote=True, use_new_session_on_last_turn=True),
        EvalCase(case_id="mem_02", category="memory", user_id="m2", turns=["Remember I prefer startups", "Find backend jobs"], expected_company_type="startup", use_new_session_on_last_turn=True),
        EvalCase(case_id="mem_03", category="memory", user_id="m3", turns=["Remember I prefer India", "Find SRE jobs"], expected_top_companies=["GitLab", "Grafana Labs", "FamPay"], use_new_session_on_last_turn=True),
        EvalCase(case_id="mem_04", category="memory", user_id="m4", turns=["Remember I prefer remote startup roles", "Find frontend jobs"], expected_top_companies=["Vercel"], expected_remote=True, expected_company_type="startup", use_new_session_on_last_turn=True),
        EvalCase(case_id="mem_05", category="memory", user_id="m5", turns=["Exclude Palantir and remember I prefer backend", "Find Python jobs"], forbidden_companies=["Palantir"], use_new_session_on_last_turn=True),
        EvalCase(case_id="mem_06", category="memory", user_id="m6", turns=["Remember I prefer large companies", "Find data scientist jobs"], expected_top_companies=["Stripe"], expected_company_type="large", use_new_session_on_last_turn=True),
        EvalCase(case_id="mem_07", category="memory", user_id="m7", turns=["Remember I prefer Bengaluru", "Find data engineer jobs"], expected_top_companies=["Meesho"], use_new_session_on_last_turn=True),
        EvalCase(case_id="mem_08", category="memory", user_id="m8", turns=["Remember I prefer remote", "Actually find onsite Bengaluru backend jobs"], expected_remote=False, use_new_session_on_last_turn=True),
        EvalCase(case_id="mem_09", category="memory", user_id="m9", turns=["Remember I prefer remote", "Clear my preferences", "Find backend jobs"], expected_tools=["search_jobs"], use_new_session_on_last_turn=True),
        EvalCase(case_id="mem_10", category="memory", user_id="m10", turns=["Find security engineer jobs", "Only startups"], expected_top_companies=["Supabase"], expected_company_type="startup"),

        # --- Filtering & Edge Cases (10 cases) ---
        EvalCase(case_id="edge_01", category="filtering_edge", turns=["Tell me more about job #99999"], expected_tools=["get_job_details"], expect_empty_jobs=True),
        EvalCase(case_id="edge_02", category="filtering_edge", turns=["Find Cobol mainframe jobs in Antarctica"], expected_tools=["search_jobs"], expect_empty_jobs=True),
        EvalCase(case_id="edge_03", category="filtering_edge", turns=["Find remote jobs in Pune"], expected_tools=["search_jobs"], expect_empty_jobs=True),
        EvalCase(case_id="edge_04", category="filtering_edge", turns=["Find large company roles in Pune"], expected_tools=["search_jobs"], expect_empty_jobs=True),
        EvalCase(case_id="edge_05", category="filtering_edge", turns=["Find onsite ML jobs in London"], expected_tools=["search_jobs"], expect_empty_jobs=True),
        EvalCase(case_id="edge_06", category="filtering_edge", turns=["Find C++ / Kubernetes (Bengaluru) backend"], expected_tools=["search_jobs"], expected_top_companies=["FamPay", "Sarvam AI", "CRED"]),
        EvalCase(case_id="edge_07", category="filtering_edge", turns=["Find remote startup jobs in San Francisco"], expected_tools=["search_jobs"], expect_empty_jobs=True),
        EvalCase(case_id="edge_08", category="filtering_edge", turns=["Exclude Stripe and remember I prefer data science", "Find large company data scientist jobs in Bengaluru"], forbidden_companies=["Stripe"], expect_empty_jobs=True),
        EvalCase(case_id="edge_09", category="filtering_edge", turns=["Find Rust OR Go remote roles"], expected_tools=["search_jobs"], expected_top_companies=["Tailscale", "Neon", "Grafana Labs"], expected_remote=True),
        EvalCase(case_id="edge_10", category="filtering_edge", turns=["Find Python backend roles in Bangalore"], expected_tools=["search_jobs"], expected_top_companies=["Sarvam AI", "FamPay", "CRED"]),
    ]
    return cases
