import unittest

from auth_bridge import create_ticket, verify_ticket


class AuthBridgeTests(unittest.TestCase):
    def setUp(self):
        self.secret = "local-development-secret-for-tests-32"
        self.now = 1_800_000_000

    def test_accepts_valid_ticket(self):
        ticket = create_ticket(self.secret, lifetime_seconds=120, now=self.now)

        payload = verify_ticket(ticket, self.secret, now=self.now)

        self.assertEqual(payload["aud"], "herflow-ai")
        self.assertEqual(payload["scope"], "embedded-chat")
        self.assertEqual(payload["exp"], self.now + 120)

    def test_rejects_expired_ticket(self):
        ticket = create_ticket(self.secret, lifetime_seconds=30, now=self.now)

        self.assertIsNone(verify_ticket(ticket, self.secret, now=self.now + 30))

    def test_rejects_wrong_secret_and_tampered_ticket(self):
        ticket = create_ticket(self.secret, now=self.now)

        self.assertIsNone(verify_ticket(ticket, "different-secret-that-is-long-enough", now=self.now))
        self.assertIsNone(verify_ticket(ticket + "x", self.secret, now=self.now))


if __name__ == "__main__":
    unittest.main()
