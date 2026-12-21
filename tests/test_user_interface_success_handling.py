import os
import unittest
from unittest.mock import Mock, patch

import user_interface


class UserInterfaceSuccessHandlingTests(unittest.TestCase):
    def test_get_gateway_history_limit_uses_bounded_default(self):
        with patch.dict(os.environ, {}, clear=True):
            limit = user_interface.get_gateway_history_limit()

        self.assertEqual(limit, 6)

    def test_get_gateway_history_limit_rejects_invalid_values(self):
        invalid_values = ("0", "-2", "invalid")

        for raw_value in invalid_values:
            with (
                self.subTest(raw_value=raw_value),
                patch.dict(
                    os.environ,
                    {"API_MAX_HISTORY_TURNS": raw_value},
                    clear=True,
                ),
            ):
                self.assertEqual(
                    user_interface.get_gateway_history_limit(),
                    6 if raw_value == "invalid" else 1,
                )

    def test_bound_chat_history_retains_only_newest_turns(self):
        history = [{"role": "user", "content": str(index)} for index in range(10)]

        with patch.dict(os.environ, {"API_MAX_HISTORY_TURNS": "3"}, clear=True):
            bounded = user_interface.bound_chat_history(history)

        self.assertEqual(
            [item["content"] for item in bounded],
            ["7", "8", "9"],
        )

    def test_get_gateway_health_timeout_uses_bounded_default(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(user_interface.get_gateway_health_timeout(), 5.0)

        with patch.dict(os.environ, {"GATEWAY_HEALTH_TIMEOUT": "0"}, clear=True):
            self.assertEqual(user_interface.get_gateway_health_timeout(), 0.1)

    def test_get_gateway_timeout_uses_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            timeout = user_interface.get_gateway_timeout()

        self.assertEqual(timeout, (10.0, 180.0))

    def test_get_gateway_timeout_uses_environment_values(self):
        with patch.dict(
            os.environ,
            {"GATEWAY_CONNECT_TIMEOUT": "5", "GATEWAY_READ_TIMEOUT": "240"},
            clear=True,
        ):
            timeout = user_interface.get_gateway_timeout()

        self.assertEqual(timeout, (5.0, 240.0))

    def test_gateway_url_accepts_explicit_compose_service_host(self):
        with patch.dict(os.environ, {"GATEWAY_ALLOWED_HOSTS": "gateway"}, clear=True):
            self.assertTrue(
                user_interface.is_allowed_gateway_url("http://gateway:8000/api/v1/query")
            )

    def test_gateway_url_rejects_lookalike_local_host(self):
        self.assertFalse(
            user_interface.is_allowed_gateway_url("http://127.0.0.1.attacker.example/api/v1/query")
        )

    def test_resolve_gateway_url_prefers_a_ready_endpoint_without_query_execution(self):
        good_response = Mock()
        good_response.status_code = 200
        good_response.json.return_value = {"status": "ready", "dependencies": {}}
        bad_response = Mock()
        bad_response.status_code = 503
        bad_response.json.return_value = {"status": "not_ready", "dependencies": {}}

        with (
            patch(
                "user_interface.requests.get",
                side_effect=[bad_response, good_response],
            ) as readiness_get,
            patch("user_interface.requests.post") as analytics_post,
        ):
            resolved = user_interface.resolve_gateway_url("http://127.0.0.1:8000/api/v1/query")

        self.assertEqual(resolved, "http://127.0.0.1:8000/api/v1/query")
        self.assertEqual(
            readiness_get.call_args_list[0].args[0],
            "http://127.0.0.1:8000/health/ready",
        )
        analytics_post.assert_not_called()

    def test_readiness_url_preserves_origin_and_discards_query_path(self):
        self.assertEqual(
            user_interface.get_readiness_url("http://gateway:8000/api/v1/query?ignored=true"),
            "http://gateway:8000/health/ready",
        )

    def test_analytics_payload_without_error_is_treated_as_success(self):
        payload_data = {
            "generated_sql": "SELECT 1",
            "execution_results": [{"id": 1}],
            "total_records": 1,
        }

        with (
            patch.object(user_interface.st, "markdown") as markdown_mock,
            patch.object(user_interface.st, "code") as code_mock,
            patch.object(user_interface.st, "dataframe") as dataframe_mock,
        ):
            with patch.object(user_interface.st, "chat_message") as chat_message_mock:
                chat_message_mock.return_value.__enter__.return_value = None
                chat_message_mock.return_value.__exit__.return_value = None

                result = user_interface.render_analytics_result(payload_data)

        self.assertEqual(result["content"], "Data successfully compiled and loaded below.")
        self.assertEqual(result["sql"], "SELECT 1")
        self.assertEqual(result["data"], [{"id": 1}])
        self.assertTrue(markdown_mock.called)
        self.assertTrue(code_mock.called)
        self.assertTrue(dataframe_mock.called)


if __name__ == "__main__":
    unittest.main()
