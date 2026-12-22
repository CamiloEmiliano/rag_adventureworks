import hashlib
import unittest
from typing import Any

from prompts import (
    PROMPT_VERSION,
    build_analytics_query_context,
    build_execution_correction_prompt,
    build_general_chat_message,
    build_rewrite_prompt,
    build_schema_repair_message,
    build_sql_generation_messages,
    get_prompt_template,
    pack_retrieval_context,
)


class PromptTemplateTests(unittest.TestCase):
    def test_registry_exposes_stable_versioned_definitions(self) -> None:
        template = get_prompt_template("sql_generation_system")

        self.assertEqual(PROMPT_VERSION, "1.0.0")
        self.assertEqual(template.metadata["version"], PROMPT_VERSION)
        with self.assertRaisesRegex(KeyError, "Unknown prompt template"):
            get_prompt_template("missing")

    def test_rewrite_prompt_preserves_characterized_content(self) -> None:
        prompt = build_rewrite_prompt(
            current_prompt="Show it by territory",
            chat_history=[
                {"role": "user", "content": "Show revenue"},
                {"role": "assistant", "content": "I grouped sales territory."},
            ],
        )

        self.assertIn("You are a precise data engineering query pre-processor.", prompt)
        self.assertIn("User: Show revenue\nAssistant: I grouped sales territory.\n", prompt)
        self.assertTrue(prompt.endswith("Follow-up Question: Show it by territory\n"))
        self.assertEqual(
            hashlib.sha256(prompt.encode()).hexdigest(),
            "b126339167c2a4a406abc7ca7b36e817e9b78dea9fe4cc61ca1b1cda64fc9e17",
        )

    def test_sql_generation_messages_preserve_system_and_user_roles(self) -> None:
        tables: list[dict[str, Any]] = [
            {
                "schema": "sales",
                "table_name": "salesorderheader",
                "columns": ["salesorderid (integer)", "orderdate (timestamp)"],
            }
        ]

        messages = build_sql_generation_messages(
            enriched_query="Show recent orders",
            retrieved_tables=tables,
            semantic_requirements="Require order dates.",
        )

        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("Available Database Table Schemas:\n", messages[0]["content"])
        self.assertIn("Table: sales.salesorderheader", messages[0]["content"])
        self.assertIn("Require order dates.", messages[0]["content"])
        self.assertEqual(
            messages[1],
            {"role": "user", "content": "Show recent orders"},
        )
        self.assertEqual(
            hashlib.sha256(messages[0]["content"].encode()).hexdigest(),
            "1e23c210ccae3fb828a8f6c9236252bc5c582979f5bbd2b4ffeceacb3170bc90",
        )

    def test_correction_and_general_chat_templates_render_exact_payloads(self) -> None:
        correction = build_execution_correction_prompt(
            enriched_prompt="Enriched request",
            compiled_sql="SELECT broken",
        )
        repair = build_schema_repair_message(
            validation_error="Unknown column reference: missing",
            correction_guidance=" Use provided columns.",
        )
        chat = build_general_chat_message("Hello")

        self.assertEqual(
            correction,
            "Enriched request\n"
            "Previous SQL failed during PostgreSQL compilation/execution. "
            "The query violated execution constraints or failed database validation. "
            "Failed SQL:\n"
            "SELECT broken\n"
            "Regenerate a corrected SQL query that fixes the error and remains "
            "within the provided schemas.",
        )
        self.assertIn("Validation errors: Unknown column reference: missing.", repair)
        self.assertIn("Use provided columns.", repair)
        self.assertEqual(chat, {"role": "user", "content": "Hello"})

    def test_analytics_context_preserves_legacy_and_structured_shapes(self) -> None:
        legacy = build_analytics_query_context(
            temporal_context="Temporal context",
            domain_hints="Domain guidance",
            normalized_query="Show revenue",
        )
        structured = build_analytics_query_context(
            temporal_context="Temporal context",
            domain_hints="Domain guidance",
            normalized_query="Show revenue",
            structured_analysis='{"requested_metrics":["revenue"]}',
        )

        self.assertEqual(
            legacy,
            "Temporal context\nDomain guidance\nNormalized User Question: Show revenue",
        )
        self.assertEqual(
            structured,
            legacy + "\nStructured Query Analysis:\n" + '{"requested_metrics":["revenue"]}',
        )


class PromptContextPackingTests(unittest.TestCase):
    def test_deduplicates_and_prioritizes_required_relationship_context(self) -> None:
        detail = {
            "schema": "sales",
            "table_name": "salesorderdetail",
            "columns": ["productid (integer)", "salesorderid (integer)"],
            "relationships": [
                {
                    "constraint_name": "salesorderdetail_productid_fkey",
                    "target_relation": "production.product",
                }
            ],
        }
        optional = {
            "schema": "sales",
            "table_name": "customer",
            "columns": ["customerid (integer)"],
        }
        product = {
            "schema": "production",
            "table_name": "product",
            "columns": ["productid (integer)", "name (character varying)"],
        }
        example = {
            "id": "revenue_by_product",
            "page_content": "Revenue by product example",
            "metadata": {"relations": ["sales.salesorderdetail", "production.product"]},
        }

        packed = pack_retrieval_context(
            [detail, optional, detail, product],
            required_relations={"sales.salesorderdetail", "production.product"},
            required_relationships={"salesorderdetail_productid_fkey"},
            examples=[example],
            token_budget=70,
            chars_per_token=4,
        )

        relations = [f"{table['schema']}.{table['table_name']}" for table in packed.tables]
        self.assertEqual(relations, ["sales.salesorderdetail", "production.product"])
        self.assertIn("salesorderdetail_productid_fkey", packed.relationship_names)
        self.assertEqual(packed.examples, ())
        self.assertIn("sales.customer", packed.omitted_relations)
        self.assertIn("revenue_by_product", packed.omitted_examples)
        self.assertLessEqual(packed.estimated_tokens, 70)

    def test_rejects_when_required_context_exceeds_budget(self) -> None:
        with self.assertRaisesRegex(ValueError, "Required prompt context exceeds token budget"):
            pack_retrieval_context(
                [
                    {
                        "schema": "sales",
                        "table_name": "salesorderdetail",
                        "columns": ["orderqty (smallint)"],
                    }
                ],
                required_relations={"sales.salesorderdetail"},
                token_budget=1,
            )

    def test_preserves_required_relationship_chain_before_optional_context(self) -> None:
        tables: list[dict[str, Any]] = [
            {
                "schema": "sales",
                "table_name": "salesorderheader",
                "columns": ["salesorderid (integer)", "customerid (integer)"],
                "relationships": [
                    {
                        "constraint_name": "salesorderheader_customerid_fkey",
                        "target_relation": "sales.customer",
                    }
                ],
            },
            {
                "schema": "sales",
                "table_name": "customer",
                "columns": ["customerid (integer)"],
                "relationships": [
                    {
                        "constraint_name": "customer_personid_fkey",
                        "target_relation": "person.person",
                    }
                ],
            },
            {
                "schema": "person",
                "table_name": "person",
                "columns": ["businessentityid (integer)", "firstname (character varying)"],
            },
        ]

        packed = pack_retrieval_context(
            tables,
            required_relations={
                "sales.salesorderheader",
                "sales.customer",
                "person.person",
            },
            required_relationships={
                "salesorderheader_customerid_fkey",
                "customer_personid_fkey",
            },
            token_budget=1_000,
            chars_per_token=4,
        )

        self.assertEqual(packed.omitted_relations, ())
        self.assertEqual(
            packed.relationship_names,
            ("salesorderheader_customerid_fkey", "customer_personid_fkey"),
        )


if __name__ == "__main__":
    unittest.main()
