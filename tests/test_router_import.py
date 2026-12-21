import unittest


class RouterImportTests(unittest.TestCase):
    def test_router_module_imports_and_classifies_intent(self):
        import router

        self.assertEqual(
            router.QueryRouterEngine.classify_intent(
                "Show me the top 10 departments by headcount."
            ),
            "ANALYTICS",
        )
        self.assertEqual(
            router.QueryRouterEngine.classify_intent("Hello, how are you?"),
            "GENERAL",
        )


if __name__ == "__main__":
    unittest.main()
