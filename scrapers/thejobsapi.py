"""The Jobs API. Only account searches enter the application pipeline."""

import logging
import os

import requests

from models import Job, JobBoard, SearchQuery

logger = logging.getLogger(__name__)
BASE = "https://api.thejobsapi.com/v1"
COUNTRIES = {
    "us": "US", "usa": "US", "united states": "US", "united states of america": "US",
    "ca": "CA", "canada": "CA", "gb": "GB", "uk": "GB", "united kingdom": "GB",
    "au": "AU", "australia": "AU", "de": "DE", "germany": "DE", "deutschland": "DE",
}
TYPES = {"full-time": "FULL_TIME", "part-time": "PART_TIME", "contract": "CONTRACTOR",
         "internship": "INTERN", "temporary": "TEMPORARY"}


def _job(item: dict) -> Job:
    salary = item.get("salary") or {}
    low, high = salary.get("min"), salary.get("max")
    if not low and high:
        amount = f"up to {high}"
    else:
        amount = " - ".join(str(n) for n in (low, high) if n is not None)
    pay = " ".join(filter(None, (salary.get("currency"), amount, salary.get("period"))))
    return Job(
        title=item["title"],
        company=item.get("organization") or "Unknown",
        location="; ".join(p["label"] for p in item.get("locations") or [] if p.get("label")),
        url=item.get("url") or item.get("apply_url"),
        board=JobBoard.THEJOBSAPI,
        description=item.get("description_text") or "",
        salary=pay if amount else "",
        date_posted=item.get("posted_at") or "",
        job_type=", ".join(t.lower().replace("_", "-") for t in item.get("employment_types") or []),
        is_remote=item.get("remote") is True,
    )


def _search(endpoint, params, headers, max_results):
    jobs = []
    seen = set()
    for _ in range(5):
        if len(jobs) >= max_results:
            break
        params = {**params, "limit": min(max_results - len(jobs), 100)}
        response = requests.get(BASE + endpoint, params=params, headers=headers, timeout=20)
        response.raise_for_status()
        page = response.json()
        jobs.extend(_job(item) for item in page["jobs"]
                    if item.get("title") and (item.get("url") or item.get("apply_url")))
        cursor = page.get("next_cursor")
        if not cursor or cursor in seen:
            break
        seen.add(cursor)
        params = {**params, "cursor": cursor}
    return jobs[:max_results]


def preview(title="", limit=5):
    """Show US sample jobs without saving them or reading account credentials."""
    for job in _search("/demo/jobs", {"title": title} if title else {}, {}, limit):
        print(job.title, job.company, job.location, job.url, sep=" | ")


class TheJobsAPIScraper:
    def scrape(self, query: SearchQuery, max_results: int = 50) -> list[Job]:
        key = os.getenv("THEJOBSAPI_KEY", "").strip()
        if not key or not key.isascii() or not key.isprintable():
            logger.warning("Skipping The Jobs API (missing or invalid THEJOBSAPI_KEY)")
            return []

        place = query.location.strip().lower()
        country = "US" if place in ("", "remote") else COUNTRIES.get(place)
        if not country:
            logger.info("Skipping unsupported The Jobs API location: %s", query.location)
            return []
        params = {"country": country, "title": query.keywords, "description": "text"}
        if query.remote or place == "remote":
            params["remote"] = "true"
        if query.job_type in TYPES:
            params["employment_type"] = TYPES[query.job_type]
        return _search("/jobs", params, {"Authorization": f"Bearer {key}"}, max_results)

    def get_job_details(self, job: Job) -> Job:
        return job
