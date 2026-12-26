import unittest
from unittest.mock import Mock

from evaluation import (
    EvaluationCase,
    EvaluationCaseResult,
    EvaluationRunner,
    ExpectedOutcome,
    load_default_evaluation_dataset,
    summarize_evaluation_results,
    validate_evaluation_dataset,
)
from few_shot import (
    get_default_evaluation_holdout,
    get_default_few_shot_catalog,
    normalize_question_text,
)
from models import (
    ColumnMetadata,
    DatabaseQueryPage,
    QueryAnalysis,
    RelationKind,
    RelationMetadata,
    RelationshipMetadata,
    SchemaCatalog,
)
from semantic_layer import get_default_semantic_catalog


class EvaluationDatasetTests(unittest.TestCase):
    def test_default_dataset_is_separate_complete_and_schema_referential(self) -> None:
        dataset = load_default_evaluation_dataset()
        few_shot = get_default_few_shot_catalog()
        holdout = get_default_evaluation_holdout()

        self.assertGreaterEqual(len(dataset.cases), 30)
        self.assertLessEqual(len(dataset.cases), 50)
        self.assertEqual(
            len({case.id for case in dataset.cases}),
            len(dataset.cases),
        )
        self.assertEqual(
            len({normalize_question_text(case.question) for case in dataset.cases}),
            len(dataset.cases),
        )
        self.assertTrue(
            {normalize_question_text(question) for question in holdout.questions}.issubset(
                {normalize_question_text(case.question) for case in dataset.cases}
            )
        )

        report = validate_evaluation_dataset(
            dataset,
            semantic_catalog=get_default_semantic_catalog(),
            few_shot_catalog=few_shot,
            holdout=holdout,
        )

        self.assertEqual(report.case_count, len(dataset.cases))
        self.assertGreaterEqual(report.execution_case_count, 20)
        self.assertGreaterEqual(report.clarification_case_count, 3)
        self.assertGreaterEqual(report.abstention_case_count, 3)
        self.assertEqual(report.holdout_case_count, len(holdout.questions))


class EvaluationSummaryTests(unittest.TestCase):
    def test_summary_aggregates_rates_and_nearest_rank_percentiles(self) -> None:
        results = [
            EvaluationCaseResult(
                case_id=f"case-{index}",
                question="fixture",
                expected_outcome=ExpectedOutcome.EXECUTE,
                actual_outcome="execute",
                outcome_correct=index != 2,
                retrieval_recall_at_k=float(index) / 2,
                valid_sql=index != 1,
                execution_success=index != 2,
                correction_used=index == 1,
                result_correct=index != 2,
                latency_ms=float(latency),
            )
            for index, latency in enumerate((100, 300, 200))
        ]

        summary = summarize_evaluation_results(results)

        self.assertEqual(summary.case_count, 3)
        self.assertEqual(summary.retrieval_recall_at_k, 0.5)
        self.assertAlmostEqual(summary.valid_sql_rate, 2 / 3)
        self.assertAlmostEqual(summary.execution_success_rate, 2 / 3)
        self.assertAlmostEqual(summary.correction_rate, 1 / 3)
        self.assertAlmostEqual(summary.result_correctness_rate, 2 / 3)
        self.assertEqual(summary.latency_p50_ms, 200.0)
        self.assertEqual(summary.latency_p95_ms, 300.0)


class EvaluationRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        alpha = RelationMetadata(
            schema_name="fixture",
            table_name="alpha",
            object_type=RelationKind.TABLE,
            columns=[
                ColumnMetadata(
                    name="id",
                    ordinal_position=1,
                    data_type="integer",
                    udt_name="int4",
                    is_nullable=False,
                    is_primary_key=True,
                ),
                ColumnMetadata(
                    name="beta_id",
                    ordinal_position=2,
                    data_type="integer",
                    udt_name="int4",
                    is_nullable=False,
                ),
            ],
            primary_key=["id"],
            description="Alpha records.",
        )
        beta = RelationMetadata(
            schema_name="fixture",
            table_name="beta",
            object_type=RelationKind.TABLE,
            columns=[
                ColumnMetadata(
                    name="id",
                    ordinal_position=1,
                    data_type="integer",
                    udt_name="int4",
                    is_nullable=False,
                    is_primary_key=True,
                ),
                ColumnMetadata(
                    name="name",
                    ordinal_position=2,
                    data_type="character varying",
                    udt_name="varchar",
                    is_nullable=False,
                ),
            ],
            primary_key=["id"],
            description="Beta records.",
        )
        self.relationship = RelationshipMetadata(
            source_relation="fixture.alpha",
            target_relation="fixture.beta",
            source_columns=["beta_id"],
            target_columns=["id"],
            constraint_name="alpha_beta_id_fkey",
        )
        self.catalog = SchemaCatalog(
            relations={"fixture.alpha": alpha, "fixture.beta": beta},
            relationships=[self.relationship],
        )
        self.retriever = Mock()
        self.retriever.catalog = self.catalog.to_retriever_catalog()
        self.retriever.retrieve_top_tables.return_value = list(self.retriever.catalog.values())
        self.enricher = Mock()
        self.enricher.rewrite_conversational_query.side_effect = (
            lambda *, current_prompt, chat_history: current_prompt
        )
        self.enricher.normalize_business_terms.side_effect = lambda query: query
        self.enricher.get_temporal_context.return_value = "Temporal context"
        self.enricher.fetch_domain_guidance_hints.return_value = "Domain guidance"
        self.sql = (
            "SELECT beta.name FROM fixture.alpha AS alpha "
            "JOIN fixture.beta AS beta ON beta.id = alpha.beta_id ORDER BY beta.name"
        )
        self.generator = Mock(return_value=self.sql)
        self.executor = Mock(
            return_value=DatabaseQueryPage(
                columns=["name"],
                rows=[("one",)],
                total_records=1,
                offset=0,
                limit=25,
            )
        )

    def test_run_case_reports_required_metrics_and_result_correctness(self) -> None:
        case = EvaluationCase(
            id="joined_names",
            question="List alpha records with beta names.",
            expected_outcome=ExpectedOutcome.EXECUTE,
            required_relations=("fixture.alpha", "fixture.beta"),
            required_bridge_relations=("fixture.alpha",),
            required_relationships=("alpha_beta_id_fkey",),
            reference_sql=self.sql,
            expected_output_columns=("name",),
            ordered_result=True,
        )
        runner = EvaluationRunner(
            schema_catalog=self.catalog,
            schema_retriever=self.retriever,
            sql_generator=self.generator,
            database_executor=self.executor,
            context_enricher=self.enricher,
        )

        result = runner.run_case(case)

        self.assertTrue(result.outcome_correct)
        self.assertEqual(result.retrieval_recall_at_k, 1.0)
        self.assertEqual(result.required_table_recall, 1.0)
        self.assertEqual(result.bridge_table_recall, 1.0)
        self.assertEqual(result.join_path_correctness, 1.0)
        self.assertEqual(result.hallucinated_object_rate, 0.0)
        self.assertTrue(result.valid_sql)
        self.assertTrue(result.execution_success)
        self.assertFalse(result.correction_used)
        self.assertTrue(result.result_correct)
        self.assertGreaterEqual(result.latency_ms, 0.0)

    def test_run_case_compares_unordered_results_canonically(self) -> None:
        case = EvaluationCase(
            id="joined_names_unordered",
            question="List alpha records with beta names.",
            expected_outcome=ExpectedOutcome.EXECUTE,
            required_relations=("fixture.alpha", "fixture.beta"),
            reference_sql=self.sql,
            expected_output_columns=("name",),
            ordered_result=False,
        )
        self.executor.side_effect = [
            DatabaseQueryPage(
                columns=["name"],
                rows=[("one",), ("two",)],
                total_records=2,
                offset=0,
                limit=25,
            ),
            DatabaseQueryPage(
                columns=["name"],
                rows=[("two",), ("one",)],
                total_records=2,
                offset=0,
                limit=1_000,
            ),
            DatabaseQueryPage(
                columns=["name"],
                rows=[("one",), ("two",)],
                total_records=2,
                offset=0,
                limit=1_000,
            ),
        ]
        runner = EvaluationRunner(
            schema_catalog=self.catalog,
            schema_retriever=self.retriever,
            sql_generator=self.generator,
            database_executor=self.executor,
            context_enricher=self.enricher,
        )

        result = runner.run_case(case)

        self.assertTrue(result.execution_success)
        self.assertTrue(result.result_correct)

    def test_run_case_compares_complete_paginated_results(self) -> None:
        case = EvaluationCase(
            id="joined_names_paginated",
            question="List alpha records with beta names.",
            expected_outcome=ExpectedOutcome.EXECUTE,
            required_relations=("fixture.alpha", "fixture.beta"),
            reference_sql=self.sql,
            expected_output_columns=("name",),
            ordered_result=False,
        )
        reference_executor = Mock(
            side_effect=[
                DatabaseQueryPage(
                    columns=["name"],
                    rows=[("two",), ("one",)],
                    total_records=3,
                    offset=0,
                    limit=2,
                ),
                DatabaseQueryPage(
                    columns=["name"],
                    rows=[("three",)],
                    total_records=3,
                    offset=2,
                    limit=2,
                ),
                DatabaseQueryPage(
                    columns=["name"],
                    rows=[("one",), ("two",)],
                    total_records=3,
                    offset=0,
                    limit=2,
                ),
                DatabaseQueryPage(
                    columns=["name"],
                    rows=[("three",)],
                    total_records=3,
                    offset=2,
                    limit=2,
                ),
            ]
        )
        runner = EvaluationRunner(
            schema_catalog=self.catalog,
            schema_retriever=self.retriever,
            sql_generator=self.generator,
            database_executor=self.executor,
            reference_executor=reference_executor,
            context_enricher=self.enricher,
            reference_result_limit=2,
        )

        result = runner.run_case(case)

        self.assertTrue(result.result_correct)
        self.assertEqual(
            [call.kwargs["offset"] for call in reference_executor.call_args_list],
            [0, 2, 0, 2],
        )

    def test_run_case_records_expected_execution_failures_as_false(self) -> None:
        case = EvaluationCase(
            id="failed_joined_names",
            question="List alpha records with beta names.",
            expected_outcome=ExpectedOutcome.EXECUTE,
            required_relations=("fixture.alpha", "fixture.beta"),
            reference_sql=self.sql,
            expected_output_columns=("name",),
        )
        self.executor.return_value = (None, "database failure")
        runner = EvaluationRunner(
            schema_catalog=self.catalog,
            schema_retriever=self.retriever,
            sql_generator=self.generator,
            database_executor=self.executor,
            context_enricher=self.enricher,
        )

        result = runner.run_case(case)

        self.assertTrue(result.outcome_correct)
        self.assertTrue(result.valid_sql)
        self.assertFalse(result.execution_success)
        self.assertFalse(result.result_correct)
        self.assertEqual(result.error, "SQL execution failed.")

    def test_run_case_reports_clarification_before_retrieval(self) -> None:
        case = EvaluationCase(
            id="ambiguous_quantity",
            question="Show quantity by beta.",
            expected_outcome=ExpectedOutcome.CLARIFY,
            clarification_terms=("quantity", "inventory"),
        )
        analyzer = Mock()
        analyzer.analyze.return_value = QueryAnalysis(
            original_query=case.question,
            normalized_query=case.question,
            unresolved_ambiguities=("Specify quantity as units sold or inventory on hand."),
        )
        runner = EvaluationRunner(
            schema_catalog=self.catalog,
            schema_retriever=self.retriever,
            sql_generator=self.generator,
            database_executor=self.executor,
            context_enricher=self.enricher,
            query_analyzer=analyzer,
        )

        result = runner.run_case(case)

        self.assertTrue(result.outcome_correct)
        self.assertIsNone(result.retrieval_recall_at_k)
        self.assertTrue(result.clarification_correct)
        self.retriever.retrieve_top_tables.assert_not_called()
        self.generator.assert_not_called()


if __name__ == "__main__":
    unittest.main()
