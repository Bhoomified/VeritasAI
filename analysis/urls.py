from django.urls import path

from . import views, evidence_views

app_name = "analysis"
urlpatterns = [
    path("analysis/<int:pk>/reanalyse/",views.reanalyse,name="reanalyse"),
    path("analysis/<int:pk>/view/<str:kind>/",evidence_views.visualization,name="visualization"),
    path("demo-inbox/",views.demo_inbox,name="demo_inbox"),
    path("reviews/", views.reviews, name="reviews"),
    path("alerts/", views.preferences, name="preferences"),
    path("verify/<str:token>/", views.verify, name="verify"),
    path("analysis/<int:pk>/review/", views.request_review, name="request_review"),
    path("analysis/<int:pk>/report.pdf", views.pdf, name="pdf"),
    path("analysis/<int:pk>/report.json", views.report_json, name="report_json"),
    path("", views.landing, name="landing"),
    path("research/", views.research, name="research"),
    path("dashboard/", views.dashboard, name="dashboard"),
    path("upload/", views.upload, name="upload"),
    path("history/", views.history, name="history"),
    path("analysis/<int:pk>/", views.detail, name="detail"),
    path("analysis/<int:pk>/loading/", views.loading, name="loading"),
    path("analysis/<int:pk>/status/", views.status, name="status"),
    path("analysis/<int:pk>/video/", views.video, name="video"),
    path("analysis/<int:pk>/cancel/", views.cancel, name="cancel"),
    path("analysis/<int:pk>/delete-video/", views.delete_video, name="delete_video"),
    path("analysis/<int:pk>/delete/", views.delete_record, name="delete"),
]
