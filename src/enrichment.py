import datetime
import re

import ollama

from config import LLM_MODEL


class ContextEnrichmentEngine:
    @staticmethod
    def normalize_business_terms(query_text: str) -> str:
        """Normalize common business synonyms into canonical analytics phrasing."""
        if not query_text:
            return query_text

        normalized = query_text
        replacements = [
            (r"\bline\s+amount\b", "revenue"),
            (r"\bsales\s+amount\b", "revenue"),
            (r"\bnet\s+sales\b", "revenue"),
            (r"\bturnover\b", "revenue"),
            (r"\bqty\b", "quantity"),
            (r"\bunits?\b", "quantity"),
            (r"\byoy\b", "year over year"),
        ]

        for pattern, replacement in replacements:
            normalized = re.sub(pattern, replacement, normalized, flags=re.IGNORECASE)

        return normalized

    @staticmethod
    def get_temporal_context() -> str:
        """Generate a temporal context that respects the local AdventureWorks data range."""
        now = datetime.datetime.now()
        return (
            f"Current Timestamp Context: {now.strftime('%Y-%m-%d %H:%M:%S')} "
            f"(Year: {now.year}, Month: {now.month}, Day: {now.day}, DayOfWeek: {now.strftime('%A')})\n"
            "Dataset Temporal Bounds: AdventureWorks sample data in this project spans from "
            "2011-05-31 through 2014-06-30. For relative date questions, use the available "
            "dataset range instead of inventing future dates."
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
        response = ollama.chat(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": rewrite_instruction}],
            options={"temperature": 0.0},  # Maintain structural consistency
        )
        return response["message"]["content"].strip()

    @staticmethod
    def fetch_domain_guidance_hints(query_text: str) -> str:
        """Appends deterministic multi-schema relationship maps based on text keyword targets
        to guarantee correct relational join paths in AdventureWorks.
        """
        lowered_query = query_text.lower()
        structural_hints = []
        if any(w in lowered_query for w in ["employee", "hire", "job", "manager", "staff"]):
            structural_hints.append(
                "ADVENTUREWORKS RULE: Personal identities (first name, last name) live inside 'person.person'. "
                "Employment records (job titles, hire dates) reside in 'humanresources.employee'. "
                "You MUST join them using: FROM humanresources.employee e JOIN person.person p ON e.businessentityid = p.businessentityid"
            )
        if any(w in lowered_query for w in ["sales", "order", "customer", "revenue", "territory"]):
            structural_hints.append(
                "ADVENTUREWORKS RULE: Core transaction summaries live in 'sales.salesorderheader'. "
                "Itemized transaction details live in 'sales.salesorderdetail'. "
                "Always filter or join schemas on explicit structural IDs like 'salesorderid' or 'customerid'."
            )
            structural_hints.append(
                "ADVENTUREWORKS METRIC MAPPING: For sales analytics, units sold uses "
                "sales.salesorderdetail.orderqty and revenue uses "
                "sales.salesorderdetail.orderqty * sales.salesorderdetail.unitprice * "
                "(1 - sales.salesorderdetail.unitpricediscount). Order date filters come from "
                "sales.salesorderheader.orderdate after joining by salesorderid."
            )
        if any(w in lowered_query for w in ["product", "inventory", "stock", "warehouse"]):
            structural_hints.append(
                "ADVENTUREWORKS RULE: Primary product information lives in 'production.product'. "
                "Physical quantity location inventories live in 'production.productinventory'. "
                "Link these schemas using 'productid'."
            )
        return (
            "\n".join(structural_hints)
            if structural_hints
            else "No specialized domain metadata constraints matched."
        )
