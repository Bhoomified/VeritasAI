from django.contrib import admin
from django.urls import include, path

# Uploaded media are deliberately NOT routed publicly (not even with DEBUG=True):
# videos are streamed only through the owner-checked view analysis:video.
urlpatterns = [
    path("admin/", admin.site.urls),
    path("accounts/", include("accounts.urls")),
    path("", include("analysis.urls")),
]
