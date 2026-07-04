"""JSON API for running RespectASO as a headless scoring engine.

Exposes the keyword scoring pipeline over authenticated HTTP so an
external backend can call this container as a stateless service.
Nothing here reads or writes the local database — the caller owns
storage, caching, and user data.

Authentication: every request must send an `X-API-Key` header matching
the ENGINE_API_KEY environment variable. If ENGINE_API_KEY is unset,
the API is disabled and every endpoint returns 503.
"""

from __future__ import annotations

import json
import logging
import re
from functools import wraps

from django.conf import settings
from django.http import HttpRequest, JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_POST

from aso.scoring import calc_opportunity, classify_keyword
from aso.services import (
    DifficultyCalculator,
    DownloadEstimator,
    ITunesRateLimited,
    ITunesSearchService,
    PopularityEstimator,
    SearchAPIUnavailableError,
)
from aso.throttle import ABORT_AFTER_FAILURES, AdaptiveITunesRateLimiter

logger = logging.getLogger(__name__)

MAX_KEYWORDS = 20
MAX_COUNTRIES = 5


def _difficulty_label(score: int) -> str:
    """Human-readable difficulty label (mirrors SearchResult.difficulty_label)."""
    if score <= 15:
        return "Very Easy"
    elif score <= 35:
        return "Easy"
    elif score <= 55:
        return "Moderate"
    elif score <= 75:
        return "Hard"
    elif score <= 90:
        return "Very Hard"
    return "Extreme"


def require_api_key(view_func):
    """Reject requests whose X-API-Key header doesn't match ENGINE_API_KEY.

    When ENGINE_API_KEY is not configured the whole API is disabled —
    503 rather than 401 so callers can tell "bad key" from "not set up".
    """

    @wraps(view_func)
    def wrapper(request: HttpRequest, *args, **kwargs):
        configured = settings.ENGINE_API_KEY
        if not configured:
            return JsonResponse(
                {"error": "API disabled: ENGINE_API_KEY is not configured."},
                status=503,
            )
        provided = request.headers.get("X-API-Key", "")
        if provided != configured:
            return JsonResponse({"error": "Invalid or missing API key."}, status=401)
        return view_func(request, *args, **kwargs)

    return wrapper


def _parse_json_body(request: HttpRequest) -> dict | None:
    try:
        return json.loads(request.body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None


@require_GET
def health_view(request):
    """Unauthenticated liveness probe with version info."""
    return JsonResponse(
        {
            "status": "ok",
            "version": settings.VERSION,
            "api_enabled": bool(settings.ENGINE_API_KEY),
        }
    )


@csrf_exempt
@require_POST
@require_api_key
def search_view(request):
    """Score keywords across countries without touching the local DB.

    Request JSON:
        {
          "keywords": ["budget tracker", "expense manager"],   (1-20)
          "countries": ["us", "gb"],                           (optional, 1-5, default ["us"])
          "track_id": 123456789                                (optional — include app rank)
        }

    Response JSON mirrors the web search endpoint:
        {"results_by_country": {"us": [{keyword, popularity_score,
         difficulty_score, opportunity_score, classification,
         difficulty_label, difficulty_breakdown, competitors,
         app_rank}, ...]}, "errors": [...]}

    Keywords that fail (rate-limit, upstream outage) are reported in
    "errors" instead of aborting the whole batch, unless Apple throttles
    us so hard the run is pointless (ABORT_AFTER_FAILURES).
    """
    body = _parse_json_body(request)
    if body is None:
        return JsonResponse({"error": "Request body must be valid JSON."}, status=400)

    raw_keywords = body.get("keywords") or []
    if isinstance(raw_keywords, str):
        raw_keywords = raw_keywords.split(",")
    keywords = [str(kw).strip().lower() for kw in raw_keywords if str(kw).strip()]
    keywords = list(dict.fromkeys(keywords))[:MAX_KEYWORDS]
    if not keywords:
        return JsonResponse({"error": "No keywords provided."}, status=400)

    raw_countries = body.get("countries") or ["us"]
    if isinstance(raw_countries, str):
        raw_countries = raw_countries.split(",")
    countries = [str(c).strip().lower() for c in raw_countries if str(c).strip()]
    countries = list(dict.fromkeys(countries))[:MAX_COUNTRIES] or ["us"]

    track_id = body.get("track_id")
    if track_id is not None:
        try:
            track_id = int(track_id)
        except (TypeError, ValueError):
            return JsonResponse({"error": "track_id must be an integer."}, status=400)

    itunes_service = ITunesSearchService()
    difficulty_calc = DifficultyCalculator()
    popularity_est = PopularityEstimator()
    download_est = DownloadEstimator()
    limiter = AdaptiveITunesRateLimiter()

    results_by_country: dict[str, list[dict]] = {}
    errors: list[dict] = []
    call_count = 0

    for country in countries:
        country_results = []
        for kw_text in keywords:
            if limiter.consecutive_failures >= ABORT_AFTER_FAILURES:
                errors.append(
                    {
                        "keyword": kw_text,
                        "country": country,
                        "error": "Aborted: upstream API repeatedly throttled.",
                    }
                )
                continue

            if call_count > 0:
                limiter.wait()
            call_count += 1

            try:
                competitors = itunes_service.search_apps(
                    kw_text, country=country, limit=25
                )
                limiter.record_success()
            except ITunesRateLimited as e:
                limiter.record_failure(e.retry_after)
                errors.append({"keyword": kw_text, "country": country, "error": str(e)})
                continue
            except SearchAPIUnavailableError as e:
                limiter.record_failure()
                errors.append({"keyword": kw_text, "country": country, "error": str(e)})
                continue

            difficulty_score, breakdown = difficulty_calc.calculate(
                competitors, keyword=kw_text
            )

            app_rank = None
            if track_id:
                try:
                    app_rank = itunes_service.find_app_rank(
                        kw_text, track_id, country=country
                    )
                except SearchAPIUnavailableError:
                    pass  # Rank is optional — continue without it

            popularity = popularity_est.estimate(competitors, kw_text)
            breakdown["download_estimates"] = download_est.estimate(
                popularity or 0, country=country
            )

            country_results.append(
                {
                    "keyword": kw_text,
                    "country": country,
                    "popularity_score": popularity,
                    "difficulty_score": difficulty_score,
                    "opportunity_score": calc_opportunity(
                        popularity or 0, difficulty_score
                    ),
                    "classification": classify_keyword(
                        popularity or 0, difficulty_score
                    ),
                    "difficulty_label": _difficulty_label(difficulty_score),
                    "difficulty_breakdown": breakdown,
                    "competitors": competitors,
                    "app_rank": app_rank,
                }
            )
        results_by_country[country] = country_results

    return JsonResponse(
        {
            "results_by_country": results_by_country,
            "countries": countries,
            "errors": errors,
        }
    )


@require_GET
@require_api_key
def app_lookup_view(request):
    """Search the App Store for apps by name or App Store URL.

    GET params: q (App Store URL or search query), country (default us).
    Returns {"apps": [{trackId, trackName, artworkUrl100, bundleId,
    sellerName, averageUserRating, userRatingCount}, ...]}.
    """
    query = request.GET.get("q", "").strip()
    country = request.GET.get("country", "us").strip().lower() or "us"
    if not query or len(query) < 2:
        return JsonResponse({"apps": []})

    itunes_service = ITunesSearchService()

    url_match = re.search(r"/id(\d+)", query)
    if url_match:
        url_country = re.search(r"apps\.apple\.com/([a-z]{2})/", query, re.IGNORECASE)
        if url_country:
            country = url_country.group(1).lower()
        app_data = itunes_service.lookup_by_id(int(url_match.group(1)), country=country)
        return JsonResponse({"apps": [app_data] if app_data else []})

    try:
        results = itunes_service.search_apps(query, country=country, limit=10)
    except SearchAPIUnavailableError as e:
        return JsonResponse({"error": str(e)}, status=503)
    return JsonResponse({"apps": results})


@csrf_exempt
@require_POST
@require_api_key
def rank_view(request):
    """Find an app's rank in the top-200 results for a keyword.

    Request JSON: {"keyword": "...", "track_id": 123, "country": "us"}.
    Returns {"keyword", "track_id", "country", "rank"} — rank is null
    when the app is not in the top 200.
    """
    body = _parse_json_body(request)
    if body is None:
        return JsonResponse({"error": "Request body must be valid JSON."}, status=400)

    keyword = str(body.get("keyword", "")).strip().lower()
    country = str(body.get("country", "us")).strip().lower() or "us"
    try:
        track_id = int(body.get("track_id"))
    except (TypeError, ValueError):
        return JsonResponse({"error": "track_id must be an integer."}, status=400)
    if not keyword:
        return JsonResponse({"error": "keyword is required."}, status=400)

    try:
        rank = ITunesSearchService().find_app_rank(keyword, track_id, country=country)
    except SearchAPIUnavailableError as e:
        return JsonResponse({"error": str(e)}, status=503)

    return JsonResponse(
        {"keyword": keyword, "track_id": track_id, "country": country, "rank": rank}
    )
