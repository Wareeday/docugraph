import unittest
from types import SimpleNamespace
from unittest import mock

from fastapi import HTTPException

from docugraph import api


def settings(key="s3cret"):
    return SimpleNamespace(api_key=key)


class RequireKeyTests(unittest.TestCase):
    def test_accepts_matching_key(self):
        with mock.patch.object(api, "get_settings", return_value=settings()):
            self.assertIsNone(api.require_key("s3cret"))

    def test_rejects_wrong_or_missing_key(self):
        with mock.patch.object(api, "get_settings", return_value=settings()):
            for given in ("wrong", "s3cret ", None):
                with self.subTest(given=given):
                    with self.assertRaises(HTTPException) as ctx:
                        api.require_key(given)
                    self.assertEqual(ctx.exception.status_code, 401)

    def test_no_configured_key_skips_check(self):
        with mock.patch.object(api, "get_settings", return_value=settings(key="")):
            self.assertIsNone(api.require_key(None))

    def test_uses_constant_time_comparison(self):
        # Even an exactly equal key goes through hmac.compare_digest:
        # the patched result (False) is what decides the request.
        with mock.patch.object(api, "get_settings", return_value=settings()), \
             mock.patch.object(api.hmac, "compare_digest", return_value=False) as compare:
            with self.assertRaises(HTTPException):
                api.require_key("s3cret")
            compare.assert_called_once_with("s3cret", "s3cret")


if __name__ == "__main__":
    unittest.main()
