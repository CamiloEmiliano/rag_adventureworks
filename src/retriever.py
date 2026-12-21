from typing import Any

from config import TOP_K_TABLES
from embeddings import calculate_similarity, get_embedding
from models import SchemaCatalog


class SchemaRetriever:
    def __init__(self, db_catalog: SchemaCatalog | dict[str, dict[str, Any]]):
        """Build an embedding index from a typed or legacy schema catalog."""
        if isinstance(db_catalog, SchemaCatalog):
            self.schema_catalog: SchemaCatalog | None = db_catalog
            self.catalog = db_catalog.to_retriever_catalog()
            self.relationships = list(db_catalog.relationships)
            self.routines = list(db_catalog.routines)
        else:
            self.schema_catalog = None
            self.catalog = db_catalog
            self.relationships = []
            self.routines = []
        self.cached_embeddings: dict[str, list[float]] = {}
        self._bootstrap_vector_cache()

    def _bootstrap_vector_cache(self):
        """
        Generates and caches vector embeddings for all table descriptions.
        This runs once when the service starts up.
        """
        print("Initializing schema vector index... (Generating table embeddings)")
        for table_name, details in self.catalog.items():
            # We embed the structural description created during the database harvest
            self.cached_embeddings[table_name] = get_embedding(details["description"])
        print(f"Successfully cached embeddings for {len(self.cached_embeddings)} tables.")

    def retrieve_top_tables(self, user_query: str, top_k: int = TOP_K_TABLES) -> list:
        """
        Compares the user's query vector against the cached schema embeddings
        and returns the top_k most relevant tables.
        """
        # Embed the user's single question
        query_vector = get_embedding(user_query)
        scored_tables = []
        # Perform local cosine similarity calculations
        for table_name, table_vector in self.cached_embeddings.items():
            similarity = calculate_similarity(query_vector, table_vector)
            scored_tables.append((similarity, self.catalog[table_name]))
        # Sort descending by similarity score
        scored_tables.sort(key=lambda x: x[0], reverse=True)
        # Return only the top_k matching table dictionaries
        return [table_details for score, table_details in scored_tables[:top_k]]


# Quick verification test to run retriever.py directly
if __name__ == "__main__":
    from database import harvest_database_schema

    print("Running end-to-end retrieval validation test...")
    try:
        # 1. Harvest schemas from live PG instance
        catalog = harvest_database_schema()
        # 2. Spin up retriever and build memory cache
        retriever = SchemaRetriever(catalog)
        # 3. Test a query
        test_query = "Who are our top salespeople based on total sales quota?"
        print(f"\nUser Query: '{test_query}'")
        results = retriever.retrieve_top_tables(test_query, top_k=2)
        print("\nTop Matches Isolated:")
        for table in results:
            print(f" -> {table['schema']}.{table['table_name']}")
    except Exception as e:
        print(f"Retrieval Test Failed: {e}")
