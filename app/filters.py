"""Role filtering to keep tech positions and exclude non-tech roles."""

import re

from app.models import JobRecord

_EXCLUDE_TITLE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        # Sales & revenue
        r"\b(?:sales|account\s+executive|account\s+manager|account\s+director|sdr|bdr)\b",
        r"\b(?:business\s+development|customer\s+success|sales\s+engineer|solutions?\s+engineer(?:ing)?|pre[-\s]?sales)\b",
        r"\b(?:solutions?\s+consultant|revenue\s+operations|revops|deal\s+desk|alliances?)\b",
        r"\b(?:partnerships?|channel\s+manager|client\s+partner|commercial\s+director|field\s+cto)\b",
        # HR & recruiting
        r"\b(?:recruit(?:er|ing)?|talent\s+(?:acquisition|partner|scout)|sourcer)\b",
        r"\b(?:human\s+resources|people\s+(?:ops|operations|partner|(?:&|and)\s+culture)|hrbp|hr)\b",
        r"\b(?:total\s+rewards|compensation|payroll|benefits\s+manager)\b",
        # Finance & legal
        r"\b(?:finance|financial|accountant|accounting|controller|fp&a|treasury|tax)\b",
        r"\b(?:accounts\s+(?:payable|receivable)|audit(?:or)?|billing|bookkeeper)\b",
        r"\b(?:legal|counsel|attorney|paralegal|procurement|purchasing)\b",
        # Marketing, comms & ops/admin
        r"\b(?:marketing|copywriter|brand\s+manager|public\s+relations|communications)\b",
        r"\b(?:social\s+media|event\s+manager|community\s+manager|executive\s+assistant)\b",
        r"\b(?:office\s+manager|receptionist|facilities|workplace|supply\s+chain)\b",
        r"\b(?:logistics|warehouse|real\s+estate|physical\s+security)\b",
        # Non-engineering GRC / compliance / governance
        r"\b(?:grc|compliance|sox|governance|controls?\s+specialist)\b",
        # Non-software engineering
        r"\b(?:mechanical|electrical|civil|structural|chemical|manufacturing)\b",
        r"\b(?:industrial\s+engineer|aerospace|mechatronics|thermal|hvac|vlsi|asic)\b",
        r"\b(?:pcb\s+layout|silicon\s+engineer|rf\s+engineer|optical\s+engineer)\b",
        r"\b(?:biomedical|geotechnical|environmental\s+engineer|battery\s+engineer)\b",
        r"\bhardware\s+(?!security|software|firmware)engineer",
    )
)

_EXCLUDE_DEPT_RE = re.compile(
    r"\b(?:sales|finance|accounting|legal|people|recruiting|human\s+resources|hr|"
    r"marketing|communications|workplace|facilities|revenue|customer\s+success|g&a)\b",
    re.IGNORECASE,
)

_INCLUDE_TITLE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\b(?:software|developer|programmer|engineer(?:ing)?|architect|sde)\b",
        r"\b(?:backend|back-end|frontend|front-end|full[-\s]?stack|mobile|ios|android)\b",
        r"\b(?:devops|sre|site\s+reliability|platform|infrastructure|infra|cloud|kubernetes)\b",
        r"\b(?:data\s+(?:scientist|analyst|engineer)|analytics\s+engineer|bi\s+engineer)\b",
        r"\b(?:machine\s+learning|mlops|deep\s+learning|nlp|computer\s+vision|ai)\b",
        r"\b(?:research\s+(?:scientist|engineer)|applied\s+scientist|member\s+of\s+technical\s+staff)\b",
        r"\b(?:security|appsec|infosec|cybersecurity|penetration|threat|cryptograph\w*)\b",
        r"\b(?:qa|quality\s+assurance|sdet|test\s+engineer|automation\s+engineer)\b",
        r"\b(?:embedded|firmware|kernel|compiler|distributed\s+systems|database|dba)\b",
        r"\b(?:sysadmin|systems?\s+administrator|network\s+engineer|it\s+engineer)\b",
        r"\b(?:tech\s+lead|technical\s+lead|cto|vp\s+(?:of\s+)?engineering|head\s+of\s+engineering)\b",
    )
)

_STRONG_TECH_TITLE_RE = re.compile(
    r"\b(?:software\s+engineer|developer|sde|sdet|devops|sre|data\s+scientist|data\s+engineer|"
    r"machine\s+learning\s+engineer|ml\s+engineer|ai\s+engineer|security\s+engineer|"
    r"qa\s+engineer|backend|frontend|full[-\s]?stack|member\s+of\s+technical\s+staff)\b",
    re.IGNORECASE,
)


def is_tech_role(title: str, department: str | None = None) -> bool:
    """Return True if the job title represents a tech role and not an excluded function."""
    cleaned_title = title.strip()
    if not cleaned_title:
        return False

    for pattern in _EXCLUDE_TITLE_PATTERNS:
        if pattern.search(cleaned_title):
            return False

    if department and _EXCLUDE_DEPT_RE.search(department):
        if not _STRONG_TECH_TITLE_RE.search(cleaned_title):
            return False

    return any(pattern.search(cleaned_title) for pattern in _INCLUDE_TITLE_PATTERNS)


def filter_tech_jobs(jobs: list[JobRecord]) -> tuple[list[JobRecord], int]:
    """Keep tech roles and return (kept_jobs, excluded_count)."""
    kept = [job for job in jobs if is_tech_role(job.title, job.department)]
    return kept, len(jobs) - len(kept)
