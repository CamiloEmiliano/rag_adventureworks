import unittest

from router import QueryRouterEngine


class RouterClassificationTests(unittest.TestCase):
    def test_routes_employee_hiring_question_to_analytics(self):
        self.assertEqual(
            QueryRouterEngine.classify_intent(
                "Who are the employees that were hired last year?"
            ),
            "ANALYTICS",
        )


if __name__ == "__main__":
    unittest.main()
