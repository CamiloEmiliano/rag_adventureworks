import unittest
from unittest.mock import Mock, patch

import health
from async_runtime import AsyncRuntime


class DependencyHealthProbeTests(unittest.TestCase):
    @patch("health.release_db_connection")
    @patch("health.get_db_connection")
    def test_database_probe_uses_fixed_statement_and_releases_connection(
        self,
        get_db_connection,
        release_db_connection,
    ) -> None:
        connection = Mock()
        cursor = Mock()
        cursor.fetchone.return_value = (1,)
        connection.cursor.return_value = cursor
        get_db_connection.return_value = connection

        result = health.probe_database_dependency()

        self.assertEqual(result.status, "healthy")
        self.assertEqual(result.detail, "database reachable")
        connection.set_session.assert_called_once_with(readonly=True, autocommit=False)
        cursor.execute.assert_called_once_with("SELECT 1")
        cursor.close.assert_called_once_with()
        release_db_connection.assert_called_once_with(connection, discard=False)

    @patch("health.release_db_connection")
    @patch("health.get_db_connection")
    def test_database_probe_sanitizes_connection_failure_and_discards_session(
        self,
        get_db_connection,
        release_db_connection,
    ) -> None:
        connection = Mock()
        cursor = Mock()
        cursor.execute.side_effect = RuntimeError("password and host details")
        connection.cursor.return_value = cursor
        get_db_connection.return_value = connection

        result = health.probe_database_dependency()

        self.assertEqual(result.status, "unhealthy")
        self.assertEqual(result.detail, "database unavailable")
        self.assertNotIn("password", result.detail)
        release_db_connection.assert_called_once_with(connection, discard=True)

    @patch("health.release_db_connection")
    @patch("health.get_db_connection")
    def test_database_probe_discards_connection_when_cursor_cleanup_fails(
        self,
        get_db_connection,
        release_db_connection,
    ) -> None:
        connection = Mock()
        cursor = Mock()
        cursor.fetchone.return_value = (1,)
        cursor.close.side_effect = RuntimeError("cleanup failure")
        connection.cursor.return_value = cursor
        get_db_connection.return_value = connection

        result = health.probe_database_dependency()

        self.assertEqual(result.status, "healthy")
        release_db_connection.assert_called_once_with(connection, discard=True)

    @patch("health.ollama.embed")
    @patch("health.ollama.chat")
    @patch("health.ollama.list")
    def test_ollama_probe_accepts_dict_response_with_latest_suffix(
        self,
        list_models,
        chat,
        embed,
    ) -> None:
        list_models.return_value = {
            "models": [
                {"name": f"{health.EMBEDDING_MODEL}:latest"},
                {"model": health.LLM_MODEL},
            ]
        }

        result = health.probe_ollama_dependency()

        self.assertEqual(result.status, "healthy")
        list_models.assert_called_once_with()
        chat.assert_not_called()
        embed.assert_not_called()

    @patch("health.ollama.list")
    def test_ollama_probe_accepts_object_response(self, list_models) -> None:
        embedding = Mock(name=health.EMBEDDING_MODEL)
        embedding.name = health.EMBEDDING_MODEL
        language_model = Mock(name=health.LLM_MODEL)
        language_model.name = health.LLM_MODEL
        response = Mock(models=[embedding, language_model])
        list_models.return_value = response

        result = health.probe_ollama_dependency()

        self.assertEqual(result.status, "healthy")

    @patch("health.ollama.list")
    def test_ollama_probe_rejects_missing_required_model(self, list_models) -> None:
        list_models.return_value = {"models": [{"name": health.EMBEDDING_MODEL}]}

        result = health.probe_ollama_dependency()

        self.assertEqual(result.status, "unhealthy")
        self.assertEqual(result.detail, "required Ollama models unavailable")

    @patch("health.ollama.list", side_effect=RuntimeError("endpoint secret detail"))
    def test_ollama_probe_sanitizes_provider_failure(self, _) -> None:
        result = health.probe_ollama_dependency()

        self.assertEqual(result.status, "unhealthy")
        self.assertEqual(result.detail, "ollama unavailable")

    def test_schema_retriever_probe_requires_populated_catalog(self) -> None:
        retriever = Mock(catalog={})

        unavailable = health.probe_schema_retriever_dependency(None)
        empty = health.probe_schema_retriever_dependency(retriever)
        retriever.catalog = {"sales.customer": {}}
        ready = health.probe_schema_retriever_dependency(retriever)

        self.assertEqual(unavailable.status, "unhealthy")
        self.assertEqual(empty.status, "unhealthy")
        self.assertEqual(ready.status, "healthy")

    def test_async_runtime_probe_rejects_missing_and_closed_runtime(self) -> None:
        runtime = AsyncRuntime(max_concurrency=1)
        try:
            self.assertEqual(
                health.probe_async_runtime_dependency(runtime).status,
                "healthy",
            )
        finally:
            import asyncio

            asyncio.run(runtime.shutdown())

        self.assertEqual(health.probe_async_runtime_dependency(None).status, "unhealthy")
        self.assertEqual(health.probe_async_runtime_dependency(runtime).status, "unhealthy")


if __name__ == "__main__":
    unittest.main()
