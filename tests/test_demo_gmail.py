import smtplib
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from demo import connect_gmail


class GmailTests(unittest.TestCase):
    def test_secure_fallback(self):
        settings = SimpleNamespace()
        attempts = []

        def connection():
            attempts.append((settings.EMAIL_PORT, settings.EMAIL_USE_SSL, settings.EMAIL_USE_TLS))
            if len(attempts) == 1:
                raise smtplib.SMTPServerDisconnected()
            return MagicMock()

        connect_gmail(settings, connection)
        self.assertEqual(attempts, [(465, True, False), (587, False, True)])
        self.assertEqual(settings.EMAIL_PORT, 587)

    def test_login_rejection_stops(self):
        connection = MagicMock(side_effect=smtplib.SMTPAuthenticationError(535, b"private"))
        with self.assertRaisesRegex(SystemExit, "SMTP 535") as error:
            connect_gmail(SimpleNamespace(), connection)
        self.assertNotIn("private", str(error.exception))
        connection.assert_called_once()
