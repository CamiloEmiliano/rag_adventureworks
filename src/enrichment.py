import datetime

from adapters.ollama_model import ollama_chat_model
from config import LLM_MODEL
from semantic_layer import SemanticCatalog, get_default_semantic_catalog


class ContextEnrichmentEngine:
    @staticmethod
    def normalize_business_terms(
        query_text: str,
        semantic_catalog: SemanticCatalog | None = None,
    ) -> str:
        """Normalize versioned business synonyms into canonical analytics phrasing."""
        if not query_text:
            return query_text
        catalog = semantic_catalog or get_default_semantic_catalog()
        return catalog.normalize_query_terms(query_text)

    @staticmethod
    def get_temporal_context(semantic_catalog: SemanticCatalog | None = None) -> str:
        """Generate temporal context from the versioned semantic dataset bounds."""
        now = datetime.datetime.now()
        catalog = semantic_catalog or get_default_semantic_catalog()
        return (
            f"Current Timestamp Context: {now.strftime('%Y-%m-%d %H:%M:%S')} "
            f"(Year: {now.year}, Month: {now.month}, Day: {now.day}, DayOfWeek: {now.strftime('%A')})\n"
            f"Dataset Temporal Bounds: {catalog.dataset.name} spans from "
            f"{catalog.dataset.temporal_start} through {catalog.dataset.temporal_end}. "
            "For relative date questions, use the available dataset range instead of inventing "
            "future dates."
        )

    @staticmethod
    def rewrite_conversational_query(current_prompt: str, chat_history: list) -> str:
        """Leverages the local 7B SLM to collapse conversational context, pronouns,

        and historical turns into a unified single-turn query text.
        """
        if not chat_history or len(chat_history) == 0:
            return current_prompt

        # Aggregate the last 3 conversational turns to guard the context frame window size
        history_log = ""
        for turn in chat_history[-3:]:
            role = "User" if turn.get("role") == "user" else "Assistant"
            history_log += f"{role}: {turn.get('content')}\n"
        rewrite_instruction = f"""You are a precise data engineering query pre-processor.
Review the following conversation history and the latest follow-up question from the user.
Your task is to rewrite the follow-up question into a single, fully self-contained standalone question that retains all original intent and historical context references (such as pronouns or implicit subjects).
Rules:
- If the follow-up question is already independent and standalone, output it exactly as-is.
- Do NOT output any introductory sentences, conversational filler, or explanatory text.
- Output ONLY the clean rewritten question string.
Conversation History:
{history_log}
Follow-up Question: {current_prompt}
"""
        response = ollama_chat_model.chat(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": rewrite_instruction}],
            options={"temperature": 0.0},  # Maintain structural consistency
        )
        return response["message"]["content"].strip()

    @staticmethod
    def fetch_domain_guidance_hints(
        query_text: str,
        semantic_catalog: SemanticCatalog | None = None,
    ) -> str:
        """Return versioned join-path, metric, and ambiguity guidance for a query."""
        catalog = semantic_catalog or get_default_semantic_catalog()
        return catalog.guidance_for_query(query_text)
