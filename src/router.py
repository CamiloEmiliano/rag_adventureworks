import re

from config import INTENT_ANALYTICS, INTENT_GENERAL


class QueryRouterEngine:
    """Route user prompts to the appropriate execution path."""

    @staticmethod
    def classify_intent(prompt: str) -> str:
        if not prompt or not str(prompt).strip():
            return INTENT_GENERAL

        normalized = str(prompt).strip().lower()

        general_markers = [
            r"\b(hello|hi|hey|thanks|thank you|how are you|what can you do|who are you)\b",
            r"\b(explain|describe|tell me about)\b",
        ]
        if any(re.search(pattern, normalized) for pattern in general_markers):
            return INTENT_GENERAL

        analytics_markers = [
            (
                r"\b(show|list|compare|analyze|summarize|report|top|bottom|"
                r"latest|trend|average|count|sum|total|by|per|hired|hire|year)\b"
            ),
            (
                r"\b(sales|customer|product|employee|employees|department|order|"
                r"revenue|profit|headcount|inventory|region|country|database|hiredate|hired)\b"
            ),
            r"\b(select|from|where|join|group by|order by|limit)\b",
        ]
        if any(re.search(pattern, normalized) for pattern in analytics_markers):
            return INTENT_ANALYTICS

        if normalized.endswith("?"):
            return INTENT_ANALYTICS

        return INTENT_GENERAL

    @classmethod
    def requires_analytics_pipeline(cls, prompt: str) -> bool:
        return cls.classify_intent(prompt) == INTENT_ANALYTICS
