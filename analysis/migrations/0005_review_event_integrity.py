"""Protect the event ledger against bulk changes on the application's SQLite database."""
from django.db import migrations


def create_triggers(apps, schema_editor):
    if schema_editor.connection.vendor == "sqlite":
        for operation in ("UPDATE", "DELETE"):
            schema_editor.execute(f"""
                CREATE TRIGGER review_event_no_{operation} BEFORE {operation} ON analysis_reviewevent
                BEGIN SELECT RAISE(ABORT, 'Review events are append-only'); END
            """)


def drop_triggers(apps, schema_editor):
    if schema_editor.connection.vendor == "sqlite":
        for operation in ("UPDATE", "DELETE"):
            schema_editor.execute(f"DROP TRIGGER review_event_no_{operation}")


class Migration(migrations.Migration):
    dependencies = [("analysis", "0004_workflows")]
    operations = [migrations.RunPython(create_triggers, drop_triggers)]
