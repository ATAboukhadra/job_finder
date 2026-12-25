import io
import os
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import requests

from models import JobBoard, SearchQuery
from scrapers import SCRAPERS
from scrapers.thejobsapi import preview


def page(items, cursor=None):
    response = Mock()
    response.json.return_value = {"jobs": items, "next_cursor": cursor}
    return response


ITEM = {
    "title": "Software Engineer", "organization": "Example",
    "url": "https://example.org/jobs/1", "locations": [{"label": "Austin, TX"}],
    "description_text": "Build APIs.", "employment_types": ["FULL_TIME"],
    "remote": True, "salary": {"currency": "USD", "min": 90000, "period": "YEAR"},
}


@patch.dict(os.environ, {"THEJOBSAPI_KEY": "unused"})
@patch("scrapers.thejobsapi.requests.get")
class TestTheJobsAPI(unittest.TestCase):
    def test_preview_never_reads_account_or_returns_pipeline_jobs(self, get):
        get.return_value = page([ITEM])
        with redirect_stdout(io.StringIO()) as output:
            self.assertIsNone(preview("engineer"))
        self.assertIn("Austin, TX", output.getvalue())
        get.assert_called_once_with(
            "https://api.thejobsapi.com/v1/demo/jobs",
            params={"title": "engineer", "limit": 5}, headers={}, timeout=20,
        )

    def test_weekly_ceiling_is_not_a_zero_based_range(self, get):
        salary = {"currency": "USD", "min": 0, "max": 1200, "period": "WEEK"}
        get.return_value = page([dict(ITEM, salary=salary)])
        query = SearchQuery("Engineer", location="United States")
        job, = SCRAPERS["thejobsapi"]().scrape(query, max_results=1)
        self.assertEqual(job.salary, "USD up to 1200 WEEK")

    def test_account_search_follows_empty_pages_and_maps_job(self, get):
        get.side_effect = [page([], "next"), page([ITEM], "again")]
        query = SearchQuery("Engineer", location="United States", remote=True, job_type="full-time")
        scraper = SCRAPERS["thejobsapi"]()
        job, = scraper.scrape(query, max_results=1)
        first, second = get.call_args_list
        self.assertEqual(first.args[0], "https://api.thejobsapi.com/v1/jobs")
        self.assertEqual(first.kwargs["headers"], {"Authorization": "Bearer unused"})
        self.assertNotIn("cursor", first.kwargs["params"])
        self.assertEqual(second.kwargs["params"], {
            "title": "Engineer", "country": "US", "remote": "true", "description": "text",
            "employment_type": "FULL_TIME", "limit": 1, "cursor": "next",
        })
        self.assertIs(scraper.get_job_details(job), job)
        self.assertTrue(job.is_remote)
        self.assertEqual(job.board, JobBoard.THEJOBSAPI)
        self.assertEqual(job.salary, "USD 90000 YEAR")
        self.assertEqual(job.description, "Build APIs.")

    def test_no_fallback_on_missing_key_or_unsupported_location(self, get):
        scraper = SCRAPERS["thejobsapi"]()
        self.assertEqual(scraper.scrape(SearchQuery("Engineer", "Egypt")), [])
        del os.environ["THEJOBSAPI_KEY"]
        self.assertEqual(scraper.scrape(SearchQuery("Engineer", "US")), [])
        get.assert_not_called()

    def test_http_failure_does_not_fall_back_to_demo(self, get):
        get.return_value.raise_for_status.side_effect = requests.HTTPError("rate limited")
        with self.assertRaises(requests.HTTPError):
            SCRAPERS["thejobsapi"]().scrape(SearchQuery("Engineer"))
        get.assert_called_once()
