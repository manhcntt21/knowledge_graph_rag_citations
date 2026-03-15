"""
Neo4j Knowledge Graph interface.

Responsibilities:
  - Connect to and disconnect from Neo4j.
  - Write entities (nodes) and relationships (edges).
  - Query the graph via keyword search and multi-hop traversal.
"""

from typing import Dict, List

from neo4j import GraphDatabase

from knowledge_graph_rag_citations.models import Entity, Relationship


class KnowledgeGraphManager:
    """
    Thin wrapper around the Neo4j driver that encapsulates all Cypher queries.

    Usage:
        graph = KnowledgeGraphManager(uri, user, password)
        graph.add_entity(entity)
        results = graph.semantic_search("LLM")
        graph.close()
    """

    def __init__(self, uri: str, user: str, password: str) -> None:
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self) -> None:
        self.driver.close()

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def clear_graph(self) -> None:
        """Delete all nodes and relationships."""
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")

    def add_entity(self, entity: Entity) -> None:
        """Upsert an entity node (MERGE on id)."""
        with self.driver.session() as session:
            session.run(
                """
                MERGE (e:Entity {name_normalized: $name_normalized})
                SET e.name              = $name,
                    e.name_normalized   = $name_normalized,
                    e.type              = $entity_type,
                    e.description       = $description,
                    e.source_doc        = $source_doc,
                    e.source_chunk      = $source_chunk,
                    e.slide_number      = $slide_number
                """,
                id=entity.id,
                name=entity.name,
                name_normalized=entity.name_normalized,
                entity_type=entity.entity_type,
                description=entity.description,
                source_doc=entity.source_doc,
                source_chunk=entity.source_chunk,
                slide_number=entity.slide_number,
            )

    def add_relationship(self, rel: Relationship) -> None:
        """Upsert a RELATES_TO edge between two entities matched by name_normalized."""
        with self.driver.session() as session:
            session.run(
                """
                MATCH (a:Entity {name_normalized: $source})
                MATCH (b:Entity {name_normalized: $target})
                MERGE (a)-[r:RELATES_TO {type: $rel_type}]->(b)
                SET r.description  = $description,
                    r.source_doc   = $source_doc,
                    r.slide_number = $slide_number
                """,
                source=rel.source.strip().lower(),
                target=rel.target.strip().lower(),
                rel_type=rel.relation_type,
                description=rel.description,
                source_doc=rel.source_doc,
                slide_number=rel.slide_number,
            )

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def semantic_search(self, query: str, limit: int = 10) -> List[Dict]:
        """
        Keyword search on entity name and description.

        Returns a list of dicts with keys:
            name, description, source, chunk, type, slide_number
        """
        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (e:Entity)
                WHERE e.name_normalized CONTAINS toLower($search_term)
                   OR toLower(e.description) CONTAINS toLower($search_term)
                RETURN e.name        AS name,
                       e.description AS description,
                       e.source_doc  AS source,
                       e.source_chunk AS chunk,
                       e.type        AS type,
                       e.slide_number AS slide_number
                LIMIT $limit
                """,
                search_term=query.strip().lower(),
                limit=limit,
            )
            return [dict(record) for record in result]

    def find_related_entities(self, entity_name: str, hops: int = 2) -> List[Dict]:
        """
        Multi-hop graph traversal starting from entities matching *entity_name*.

        Returns a list of dicts with keys:
            name, description, source, chunk, slide_number, path_descriptions
        """
        with self.driver.session() as session:
            result = session.run(
                f"""
                MATCH path = (start:Entity)-[*1..{hops}]-(related:Entity)
                WHERE start.name_normalized CONTAINS toLower($name)
                   OR toLower(start.description) CONTAINS toLower($name)
                RETURN related.name         AS name,
                       related.description  AS description,
                       related.source_doc   AS source,
                       related.source_chunk AS chunk,
                       related.slide_number AS slide_number,
                       [r IN relationships(path) | r.description] AS path_descriptions
                LIMIT 20
                """,
                name=entity_name.strip().lower(),
            )
            return [dict(record) for record in result]

    def get_stats(self) -> Dict[str, int]:
        """Return basic graph statistics: node count, edge count, slides indexed."""
        with self.driver.session() as session:
            nodes  = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
            edges  = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
            slides = session.run(
                "MATCH (n:Entity) RETURN count(DISTINCT n.slide_number) AS c"
            ).single()["c"]

        return {"entities": nodes, "relationships": edges, "slides_indexed": slides}

    def list_source_documents(self) -> List[str]:
        """Return distinct document stems currently stored in the graph."""
        with self.driver.session() as session:
            result = session.run(
                "MATCH (n:Entity) RETURN DISTINCT n.source_doc AS doc"
            )
            return sorted(
                set(
                    r["doc"].split("::")[0]
                    for r in result
                    if r["doc"]
                )
            )

    def list_indexed_sources(self) -> List[str]:
        """Return all source_doc currently stored in the Neo4j."""
        with self.driver.session() as session:
            result = session.run(
                "MATCH (n:Entity) RETURN DISTINCT n.source_doc AS src"
            )
            return [r["src"] for r in result if r["src"]]