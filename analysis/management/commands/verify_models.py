from django.core.management.base import BaseCommand, CommandError
from analysis.model_registry import active_image_model, active_model


class Command(BaseCommand):
    help = "Load and smoke-test the configured image detector"

    def handle(self, **options):
        try:
            card = active_image_model(raise_bundle_errors=True)
        except Exception as exc:
            raise CommandError(
                f"Image bundle failed to load ({type(exc).__name__}): {exc}"
            ) from exc
        self.stdout.write(
            "Video available: " + str(active_model().get("available", False))
        )
        if not card["available"]:
            raise CommandError(
                "No usable image detector. Check VERITAS_MODEL_DIR or IMAGE_CHECKPOINT_PATH."
            )
        self.stdout.write("Image: " + str(card["version"]))
