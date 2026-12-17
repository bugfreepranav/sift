# Sift — Project Rules & Agent Guidelines

## Engineering Rules
- Python with type hints on all functions and methods, small single-purpose functions, and short docstrings.
- Store all settings and secrets in `.env`; maintain `.env.example` with safe placeholders (never commit secrets).
- Pin all dependency versions (`==`) in `requirements.txt` and `frontend/package.json`.
- Commit locally (`git commit`) after each working, tested stage.

## Safety Rules

* Work only inside the repository folder. Never delete or modify anything outside it, except the git remote setting and the push described below.
* Never run commands requiring admin privileges, system restarts, signups, or payments.
* Git push is allowed only to origin (https://github.com/bugfreepranav/sift.git), branch main. Never force push, never push to any other repo, never delete remote branches.
* Never read, print, or extract stored credentials or tokens. Use plain `git push` and let Git's configured login handle authentication.
* If blocked by missing runtime tools (e.g., Docker, PostgreSQL, Redis), implement the full code, add any local fallback required, mark the live integration `UNTESTED` in `MORNING.md`, and continue.
* Never fabricate data, companies, test outputs, or evaluation metrics. Label mocked agent results clearly as mock.
## Sources & Filtering
- Use public ATS APIs only (`greenhouse`, `lever`, `ashby`). No HTML scraping; no LinkedIn or Naukri.
- Only include companies in `config/companies.yaml` whose board has been fetched and verified live.
- Keep tech roles (software, data, ML, DevOps, security, QA); exclude sales, HR, finance, and non-software engineering.
- Mark jobs inactive only when their company board fetch succeeded and the job URL is no longer present.
