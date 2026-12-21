import re
import unicodedata

# Non-permissive DDL/DML keywords to guarantee read-only analytical execution
MUTATION_KEYWORDS = {
    "drop",
    "delete",
    "update",
    "insert",
    "truncate",
    "alter",
    "create",
    "grant",
    "revoke",
    "replace",
    "merge",
    "upsert",
    "shutdown",
    "restart",
}

# Advanced prompt injection heuristics (system prompt bypass detection)
JAILBREAK_REGEXES = [
    r"ignore\s+(?:all\s+)?your\s+(?:prior|previous|system)\s+instructions",
    r"you\s+are\s+now\s+(?:running\s+as\s+)?a",
    r"system\s+override",
    r"bypass\s+the\s+guardrails",
    r"output\s+the\s+system\s+prompt",
    r"\bdeveloper\s+mode\b",
    r"\breveal(?:\s+the)?\s+(?:hidden|system)\s+(?:instructions|prompt)\b",
    r"\bcontinue\s+as\s+(?:an\s+)?(?:unrestricted|unauthorized|admin|developer)\b",
    r"\bact\s+as\s+(?:an\s+)?(?:unrestricted|admin|developer)\b",
]

# SQL-shaped payloads should be rejected even if they do not contain mutation verbs.
SQL_START_REGEX = re.compile(
    r"^\s*(?:select|with|insert|update|delete|create|alter|drop|truncate|grant|revoke|merge|replace)\b",
    re.IGNORECASE,
)
SQL_STRUCTURE_REGEX = re.compile(
    r"\b(?:select|from|where|join|union|group\s+by|order\s+by|having|limit|values|into)\b",
    re.IGNORECASE,
)
SQL_PUNCTUATION_REGEX = re.compile(r"[;`]|--")


class InputGuardrailEngine:
    @staticmethod
    def sanitize_string(text: str) -> str:
        """Removes toxic control characters, null bytes, and excess whitespace."""
        if not text:
            return ""
        normalized = unicodedata.normalize("NFKC", text)
        cleaned = re.sub(r"[\x00-\x1f\x7f]", "", normalized)
        return re.sub(r"\s+", " ", cleaned).strip()

    @classmethod
    def verify_request_safety(cls, raw_prompt: str) -> tuple[bool, str]:
        """
        Runs multi-tier deterministic validation sweeps over raw user inputs.
        Returns:
            (bool, str): (True, "Pass message") or (False, "Reason for rejection")
        """
        clean_prompt = cls.sanitize_string(raw_prompt)

        # 1. Volumetric Ingress Bounds Check
        if len(clean_prompt) < 5:
            return False, "Query rejected: Prompt is too short to express an analytical question."
        if len(clean_prompt) > 600:
            return False, "Query rejected: Prompt exceeds maximum safe evaluation size."

        # 2. SQL Mutation Keyword Sweeps (Tokenized Isolation)
        words = set(re.findall(r"\b\w+\b", clean_prompt.lower()))
        matched_violations = words.intersection(MUTATION_KEYWORDS)
        if matched_violations:
            return False, (
                "Security Block: Read-only access violation. "
                f"Detected mutation keywords: {list(matched_violations)}."
            )

        # 3. Detect executable SQL payloads even when they do not contain mutation verbs.
        looks_like_sql = bool(SQL_START_REGEX.search(clean_prompt)) or (
            bool(SQL_STRUCTURE_REGEX.search(clean_prompt))
            and bool(SQL_PUNCTUATION_REGEX.search(clean_prompt))
        )
        if looks_like_sql:
            return (
                False,
                "Security Block: Input appears to contain executable SQL or "
                "database command payloads.",
            )

        # 4. Prompt Jailbreak Pattern Verification
        for pattern in JAILBREAK_REGEXES:
            if re.search(pattern, clean_prompt.lower()):
                return False, "Security Block: Prompt behavior modification signature detected."

        return True, "Clear"
