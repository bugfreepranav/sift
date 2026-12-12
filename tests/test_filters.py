"""Tests for tech role filtering across real samples and edge cases."""

import json
from pathlib import Path

import pytest

from app.fetchers import parse_ashby_jobs, parse_greenhouse_jobs, parse_lever_jobs
from app.filters import filter_tech_jobs, is_tech_role
from app.models import CompanyConfig

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize(
    ("title", "department", "expected"),
    [
        ("Senior Software Engineer", "Engineering", True),
        ("SDE 2 Infra", "Engineering", True),
        ("Member of Technical Staff", "Research", True),
        ("Machine Learning Engineer", "AI", True),
        ("Data Scientist, Evaluations", "Research", True),
        ("Data Analyst", "Product", True),
        ("Site Reliability Engineer", "Platform", True),
        ("DevOps Engineer", "Infrastructure", True),
        ("Security Engineer 2", "Engineering", True),
        ("QA Automation Engineer", "Engineering", True),
        ("Account Executive", "Sales", False),
        ("Sales Engineer", "Sales Engineering", False),
        ("Enterprise Solutions Engineer", "Field", False),
        ("Technical Recruiter", "People", False),
        ("People and Culture Manager", "People", False),
        ("Senior Finance Manager", "Finance", False),
        ("Mechanical Engineer", "Hardware", False),
        ("Electrical Engineer", "Hardware", False),
        ("Civil Engineer", "Operations", False),
        ("Hardware Engineer", "Devices", False),
        ("Corporate Counsel", "Legal", False),
    ],
)
def test_is_tech_role_cases(title: str, department: str, expected: bool) -> None:
    assert is_tech_role(title, department) is expected


def test_filter_on_real_samples() -> None:
    gh = parse_greenhouse_jobs(
        json.loads((FIXTURES / "greenhouse_sample.json").read_text(encoding="utf-8")),
        CompanyConfig(slug="druva", name="Druva", source="greenhouse", company_type="startup"),
    )
    gh_kept, gh_excluded = filter_tech_jobs(gh)
    assert len(gh_kept) == 3
    assert gh_excluded == 5

    lv = parse_lever_jobs(
        json.loads((FIXTURES / "lever_sample.json").read_text(encoding="utf-8")),
        CompanyConfig(slug="fampay", name="FamPay", source="lever", company_type="startup"),
    )
    lv_kept, lv_excluded = filter_tech_jobs(lv)
    assert {job.title for job in lv_kept} == {"Data Analyst", "QA Engineer- 1", "SDE 2 Infra", "Security Engineer 2"}
    assert lv_excluded == 4

    ab = parse_ashby_jobs(
        json.loads((FIXTURES / "ashby_sample.json").read_text(encoding="utf-8")),
        CompanyConfig(slug="sarvam", name="Sarvam AI", source="ashby", company_type="startup"),
    )
    ab_kept, ab_excluded = filter_tech_jobs(ab)
    assert "Software Development Engineer 2, API" in {job.title for job in ab_kept}
    assert "Product Manager" not in {job.title for job in ab_kept}
    assert ab_excluded >= 2
