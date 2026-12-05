from django.views.decorators.http import require_POST
from django.contrib.auth import views as auth_views
from django.urls import path

from . import views

app_name = "accounts"
urlpatterns = [
    path("register/", views.register, name="register"),
    path("login/", views.ThrottledLoginView.as_view(), name="login"),
    path("logout/", require_POST(auth_views.LogoutView.as_view()), name="logout"),   # POST only (form in navbar)
    path("settings/", views.account_settings, name="settings"),
    path("settings/delete-videos/", views.delete_all_videos, name="delete_videos"),
    path("settings/delete-account/", views.delete_account, name="delete_account"),
]
