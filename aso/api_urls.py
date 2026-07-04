from django.urls import path

from . import api_views

app_name = "aso_api"

urlpatterns = [
    path("health/", api_views.health_view, name="health"),
    path("search/", api_views.search_view, name="search"),
    path("apps/", api_views.app_lookup_view, name="app_lookup"),
    path("rank/", api_views.rank_view, name="rank"),
]
