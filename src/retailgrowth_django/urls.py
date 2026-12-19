from django.urls import path
from . import views

urlpatterns = [
    path("", views.root),
    path("health", views.health),
    path("ready", views.readiness),
    path("api/v1/overview", views.overview),
    path("api/v1/quality", views.quality),
    path("api/v1/trends", views.trends),
    path("api/v1/segments", views.segments),
    path("api/v1/customers", views.customers),
    path("api/v1/customers/<str:customer_id>", views.customer_detail),
    path("api/v1/models", views.models),
    path("api/v1/clv", views.clv),
    path("api/v1/survival", views.survival),
    path("api/v1/cohorts", views.cohorts),
    path("api/v1/monitoring", views.monitoring),
    path("api/v1/products", views.products),
    path("api/v1/metadata", views.metadata),
]
