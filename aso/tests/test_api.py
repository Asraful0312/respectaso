"""Tests for the headless engine API (/api/v1/).

Network calls to iTunes are mocked — these tests cover auth,
input validation, and response shape only.
"""

import json
from unittest.mock import patch

from django.test import TestCase, override_settings

FAKE_COMPETITORS = [
    {
        "trackId": 1,
        "trackName": "Fake Meditation App",
        "userRatingCount": 5000,
        "averageUserRating": 4.5,
        "genres": ["Health & Fitness"],
    }
]


@override_settings(ENGINE_API_KEY="test-key")
class ApiAuthTest(TestCase):
    def test_health_needs_no_key(self):
        resp = self.client.get("/api/v1/health/")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["status"], "ok")
        self.assertTrue(resp.json()["api_enabled"])

    def test_search_rejects_missing_key(self):
        resp = self.client.post(
            "/api/v1/search/",
            data=json.dumps({"keywords": ["test"]}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 401)

    def test_search_rejects_wrong_key(self):
        resp = self.client.post(
            "/api/v1/search/",
            data=json.dumps({"keywords": ["test"]}),
            content_type="application/json",
            headers={"X-API-Key": "wrong"},
        )
        self.assertEqual(resp.status_code, 401)

    @override_settings(ENGINE_API_KEY="")
    def test_api_disabled_without_configured_key(self):
        resp = self.client.post(
            "/api/v1/search/",
            data=json.dumps({"keywords": ["test"]}),
            content_type="application/json",
            headers={"X-API-Key": "anything"},
        )
        self.assertEqual(resp.status_code, 503)


@override_settings(ENGINE_API_KEY="test-key")
class ApiSearchTest(TestCase):
    def _post(self, body):
        return self.client.post(
            "/api/v1/search/",
            data=json.dumps(body),
            content_type="application/json",
            headers={"X-API-Key": "test-key"},
        )

    def test_rejects_invalid_json(self):
        resp = self.client.post(
            "/api/v1/search/",
            data="not json",
            content_type="application/json",
            headers={"X-API-Key": "test-key"},
        )
        self.assertEqual(resp.status_code, 400)

    def test_rejects_empty_keywords(self):
        resp = self._post({"keywords": []})
        self.assertEqual(resp.status_code, 400)

    def test_rejects_non_integer_track_id(self):
        resp = self._post({"keywords": ["test"], "track_id": "abc"})
        self.assertEqual(resp.status_code, 400)

    @patch("aso.api_views.ITunesSearchService.search_apps")
    def test_search_returns_scored_results(self, mock_search):
        mock_search.return_value = FAKE_COMPETITORS
        resp = self._post({"keywords": ["Meditation"], "countries": ["us"]})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["errors"], [])
        results = data["results_by_country"]["us"]
        self.assertEqual(len(results), 1)
        result = results[0]
        self.assertEqual(result["keyword"], "meditation")
        for field in (
            "popularity_score",
            "difficulty_score",
            "opportunity_score",
            "classification",
            "difficulty_label",
            "difficulty_breakdown",
            "competitors",
        ):
            self.assertIn(field, result)
        self.assertIn("download_estimates", result["difficulty_breakdown"])

    @patch("aso.api_views.ITunesSearchService.search_apps")
    def test_search_writes_nothing_to_db(self, mock_search):
        from aso.models import Keyword, SearchResult

        mock_search.return_value = FAKE_COMPETITORS
        self._post({"keywords": ["meditation"]})
        self.assertEqual(Keyword.objects.count(), 0)
        self.assertEqual(SearchResult.objects.count(), 0)

    def test_keywords_are_deduped_and_capped(self):
        with patch("aso.api_views.ITunesSearchService.search_apps") as mock_search:
            mock_search.return_value = FAKE_COMPETITORS
            with patch("aso.api_views.AdaptiveITunesRateLimiter.wait"):
                keywords = [f"kw{i}" for i in range(30)] + ["kw0"]
                resp = self._post({"keywords": keywords})
        results = resp.json()["results_by_country"]["us"]
        self.assertEqual(len(results), 20)
