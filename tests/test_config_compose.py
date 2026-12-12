"""Validation tests for pinned dependencies, companies config, and Docker Compose."""

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def test_requirements_versions_are_pinned() -> None:
    lines = [
        line.strip()
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert lines
    assert all("==" in line for line in lines), lines


def test_frontend_package_json_versions_are_pinned() -> None:
    pkg = json.loads((ROOT / "frontend" / "package.json").read_text(encoding="utf-8"))
    for section in ("dependencies", "devDependencies"):
        for name, version in pkg.get(section, {}).items():
            assert not version.startswith(("^", "~", "*", ">", "<")), f"{name}: {version}"


def test_docker_compose_defines_all_services() -> None:
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = set(compose.get("services", {}).keys())
    assert {"db", "redis", "api", "ingest", "frontend"}.issubset(services)


def test_companies_yaml_loads_non_empty() -> None:
    data = yaml.safe_load((ROOT / "config" / "companies.yaml").read_text(encoding="utf-8"))
    companies = data.get("companies", [])
    assert len(companies) >= 10
    sources = {c["source"] for c in companies}
    assert sources == {"greenhouse", "lever", "ashby"}
