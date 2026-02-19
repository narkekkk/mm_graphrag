"""Hybrid-granularity retriever over paper-style MMKG entities."""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import structlog

from src.db.neo4j import get_neo4j_client, Neo4jClient
from src.db.qdrant import get_qdrant_client, QdrantClient
from src.services.embedder import get_embedding_service

logger = structlog.get_logger()

TERM_SYNONYMS: Dict[str, List[str]] = {
    "женщина": ["woman", "female", "girl", "lady"],
    "мужчина": ["man", "male", "guy", "boy"],
    "спина": ["back", "behind", "from behind", "from the back", "rear"],
    "спиной": ["back", "behind", "from behind", "from the back", "rear"],
    "камера": ["camera", "lens", "viewer"],
    "лицо": ["face", "front", "facing"],
    "телефон": ["phone", "smartphone", "mobile", "device"],
    "собака": ["dog", "pet", "puppy", "retriever"],
    "рука": ["hand", "arm", "gesture"],
    "мебель": ["furniture", "chair", "table", "desk", "sofa"],
    "интерьер": ["interior", "room", "space", "design"],
    "текст": ["text", "overlay", "caption", "title"],
    "логотип": ["logo", "brand", "watermark"],
}

GENDER_TERMS = {"женщина", "девушка", "woman", "female", "girl", "lady", "she", "her"}
MALE_TERMS = {"мужчина", "парень", "man", "male", "guy", "boy", "he", "him"}


@dataclass
class MMKGRetrievalResult:
    """Retrieved MMKG context pack."""

    question: str
    nodes: List[Dict[str, Any]] = field(default_factory=list)
    paths: List[Dict[str, Any]] = field(default_factory=list)
    creative_ids: List[str] = field(default_factory=list)
    global_entities: List[Dict[str, Any]] = field(default_factory=list)
    feature_blocks: List[Dict[str, Any]] = field(default_factory=list)
    evidence_refs: List[Dict[str, Any]] = field(default_factory=list)


class MMKGRetriever:
    """Entity/relation/global/feature-block retrieval for MMKG."""

    def __init__(
        self,
        neo4j_client: Optional[Neo4jClient] = None,
        qdrant_client: Optional[QdrantClient] = None,
    ):
        self._neo4j = neo4j_client or get_neo4j_client()
        self._qdrant = qdrant_client or get_qdrant_client()
        self._embedder = get_embedding_service()

    def _extract_search_terms(self, question: str) -> Dict[str, Any]:
        """Extract structured search terms from question without LLM."""
        q_lower = question.lower()
        tokens = set(re.findall(r"[a-zA-Zа-яА-ЯёЁ]+", q_lower))

        desc_keywords: List[str] = []
        for token in tokens:
            desc_keywords.append(token)
            if token in TERM_SYNONYMS:
                desc_keywords.extend(TERM_SYNONYMS[token])

        gender = None
        if tokens & GENDER_TERMS:
            gender = "female"
        elif tokens & MALE_TERMS:
            gender = "male"

        person_query = bool(tokens & (GENDER_TERMS | MALE_TERMS |
                                      {"человек", "person", "люди", "people", "спикер", "speaker"}))

        return {
            "keywords": list(set(desc_keywords)),
            "gender": gender,
            "person_query": person_query,
            "raw_tokens": tokens,
        }

    def _graph_native_search(
        self, search_terms: Dict[str, Any],
    ) -> Tuple[List[Dict[str, Any]], Set[str]]:
        """
        Search the graph directly via Cypher using structured attributes
        and keyword matching. Returns (matched_nodes, creative_ids).
        """
        nodes: List[Dict[str, Any]] = []
        creative_ids: Set[str] = set()
        keywords = search_terms["keywords"]

        desc_conditions = " OR ".join(
            f"toLower(n.description) CONTAINS '{kw}'"
            for kw in keywords if len(kw) >= 3
        )
        if not desc_conditions:
            return nodes, creative_ids

        # 1. Search ImageEntity by type=person + gender + description keywords
        if search_terms["person_query"]:
            gender_filter = ""
            if search_terms["gender"]:
                g = search_terms["gender"]
                gender_filter = f"AND (n.attributes CONTAINS '{g}' OR toLower(n.description) CONTAINS '{g}')"

            ie_query = f"""
            MATCH (c:Creative)-[r]-(n:ImageEntity)
            WHERE n.type = 'person'
            {gender_filter}
            AND ({desc_conditions})
            RETURN c.id as creative_id, c.file_name as file_name,
                   n.id as node_id, labels(n) as labels, type(r) as rel_type,
                   properties(n) as props, 1.0 as graph_score
            """
            for row in self._neo4j.run_query(ie_query):
                creative_ids.add(row["creative_id"])
                nodes.append(self._row_to_node(row, source="graph:image_entity"))

        # 2. Search Speaker nodes (they have gender, description)
        speaker_query = f"""
        MATCH (c:Creative)-[r]-(n:Speaker)
        WHERE ({desc_conditions}
               {f"OR n.gender = '{search_terms['gender']}'" if search_terms['gender'] else ""})
        RETURN c.id as creative_id, c.file_name as file_name,
               n.id as node_id, labels(n) as labels, type(r) as rel_type,
               properties(n) as props, 1.0 as graph_score
        """
        for row in self._neo4j.run_query(speaker_query):
            creative_ids.add(row["creative_id"])
            nodes.append(self._row_to_node(row, source="graph:speaker"))

        # 3. Search ALL entity types by description keywords (broad fallback)
        broad_query = f"""
        MATCH (c:Creative)-[r]-(n)
        WHERE any(lbl IN labels(n) WHERE lbl IN
              ['TextEntity', 'ImageEntity', 'Hook', 'Object', 'Emotion'])
        AND ({desc_conditions})
        RETURN c.id as creative_id, c.file_name as file_name,
               n.id as node_id, labels(n) as labels, type(r) as rel_type,
               properties(n) as props, 0.7 as graph_score
        LIMIT 50
        """
        for row in self._neo4j.run_query(broad_query):
            creative_ids.add(row["creative_id"])
            nodes.append(self._row_to_node(row, source="graph:broad"))

        logger.info(
            "Graph-native search: %d nodes from %d creatives (keywords: %s)",
            len(nodes), len(creative_ids), keywords[:6],
        )
        return nodes, creative_ids

    @staticmethod
    def _row_to_node(row: Dict, source: str = "graph") -> Dict[str, Any]:
        return {
            "creative_id": row.get("creative_id"),
            "file_name": row.get("file_name", ""),
            "node_id": row.get("node_id"),
            "labels": row.get("labels", []),
            "relationship": row.get("rel_type"),
            "properties": row.get("props", {}),
            "graph_score": row.get("graph_score", 0.0),
            "retrieval_source": source,
        }

    async def retrieve_hybrid_granularity(
        self,
        question: str,
        creative_id: Optional[str] = None,
        top_k_entities: int = 20,
    ) -> MMKGRetrievalResult:
        result = MMKGRetrievalResult(question=question)

        # ---- Phase A: Graph-native structured search ----
        search_terms = self._extract_search_terms(question)
        graph_nodes, graph_creative_ids = self._graph_native_search(search_terms)

        # ---- Phase B: Vector similarity search (existing) ----
        query_embedding = await self._embedder.generate_query_embedding(question)
        if creative_id:
            vector_hits = await self._qdrant.search_by_text(
                query_vector=query_embedding,
                limit=top_k_entities,
                filters={"creative_id": creative_id},
                collection_name=self._qdrant.mmkg_collection_name,
            )
        else:
            vector_hits = await self._qdrant.search(
                query_vector=query_embedding,
                limit=top_k_entities,
                collection_name=self._qdrant.mmkg_collection_name,
            )

        entity_ids: List[str] = []
        creative_ids: Set[str] = set(graph_creative_ids)
        for hit in vector_hits:
            payload = hit.get("payload", {})
            entity_id = payload.get("entity_id") or payload.get("asset_id")
            if entity_id:
                entity_ids.append(entity_id)
            cid = payload.get("creative_id")
            if cid:
                creative_ids.add(cid)

        if creative_id:
            creative_ids.add(creative_id)

        result.creative_ids = list(creative_ids)

        if not entity_ids and not result.creative_ids:
            return result

        nodes_query = """
        MATCH (c:Creative)-[r]-(n)
        WHERE (
            n.id IN $entity_ids OR c.id IN $creative_ids
        )
        AND any(lbl IN labels(n) WHERE lbl IN ['TextEntity', 'ImageEntity', 'FeatureBlock', 'ImageGlobal', 'MMEntity'])
        RETURN c.id as creative_id,
               c.file_name as file_name,
               n.id as node_id,
               labels(n) as labels,
               type(r) as rel_type,
               properties(n) as props
        LIMIT 200
        """
        node_rows = self._neo4j.run_query(nodes_query, {
            "entity_ids": entity_ids,
            "creative_ids": result.creative_ids,
        })

        # Backward-compatible recovery for MMEntity nodes in older graphs where
        # Creative -> MMEntity edges may not exist yet.
        mm_nodes_query = """
        MATCH (c:Creative)-[:HAS_IMAGE_ENTITY|HAS_TEXT_ENTITY]->(x)-[:MERGED_AS]->(m:MMEntity)
        WHERE (x:ImageEntity OR x:TextEntity)
          AND (
              m.id IN $entity_ids OR c.id IN $creative_ids
          )
        RETURN c.id as creative_id,
               m.id as node_id,
               labels(m) as labels,
               'HAS_MM_ENTITY' as rel_type,
               properties(m) as props
        LIMIT 120
        """
        mm_rows = self._neo4j.run_query(mm_nodes_query, {
            "entity_ids": entity_ids,
            "creative_ids": result.creative_ids,
        })
        node_rows.extend(mm_rows)

        dedup_nodes: List[Dict[str, Any]] = []
        seen_node_keys: Set[Tuple] = set()

        # Graph-native results first (higher precision)
        for gn in graph_nodes:
            key = (gn.get("creative_id"), gn.get("node_id"), gn.get("relationship"))
            if key in seen_node_keys:
                continue
            seen_node_keys.add(key)
            dedup_nodes.append(gn)

        # Then vector-search-sourced nodes
        for row in node_rows:
            key = (
                row.get("creative_id"),
                row.get("node_id"),
                row.get("rel_type"),
            )
            if key in seen_node_keys:
                continue
            seen_node_keys.add(key)
            dedup_nodes.append({
                "creative_id": row.get("creative_id"),
                "file_name": row.get("file_name", ""),
                "node_id": row.get("node_id"),
                "labels": row.get("labels", []),
                "relationship": row.get("rel_type"),
                "properties": row.get("props", {}),
                "retrieval_source": "vector",
            })
        result.nodes = dedup_nodes

        if entity_ids:
            paths_query = """
            MATCH p = (a)-[*1..3]-(b)
            WHERE a.id IN $entity_ids OR b.id IN $entity_ids
            RETURN [n IN nodes(p) | coalesce(n.id, '')] as node_ids,
                   [r IN relationships(p) | type(r)] as rel_types
            LIMIT 60
            """
            path_rows = self._neo4j.run_query(paths_query, {"entity_ids": entity_ids})
        else:
            paths_query = """
            MATCH path = (c:Creative)-[]-(a)-[*1..3]-(b)
            WHERE c.id IN $creative_ids
            RETURN [n IN nodes(path) | coalesce(n.id, '')] as node_ids,
                   [r IN relationships(path) | type(r)] as rel_types
            LIMIT 60
            """
            path_rows = self._neo4j.run_query(paths_query, {"creative_ids": result.creative_ids})
        result.paths = [
            {
                "node_ids": row.get("node_ids", []),
                "relationships": row.get("rel_types", []),
            }
            for row in path_rows
        ]

        global_query = """
        MATCH (g:ImageGlobal)-[:GLOBAL_OF]->(c:Creative)
        WHERE c.id IN $creative_ids
        RETURN g.id as id, properties(g) as props, c.id as creative_id
        LIMIT 50
        """
        global_rows = self._neo4j.run_query(global_query, {"creative_ids": result.creative_ids})
        result.global_entities = [
            {
                "id": row.get("id"),
                "creative_id": row.get("creative_id"),
                "properties": row.get("props", {}),
            }
            for row in global_rows
        ]

        block_query = """
        MATCH (f:FeatureBlock)-[:BLOCK_OF]->(c:Creative)
        WHERE c.id IN $creative_ids
        RETURN f.id as id, properties(f) as props, c.id as creative_id
        LIMIT 100
        """
        block_rows = self._neo4j.run_query(block_query, {"creative_ids": result.creative_ids})
        result.feature_blocks = [
            {
                "id": row.get("id"),
                "creative_id": row.get("creative_id"),
                "properties": row.get("props", {}),
            }
            for row in block_rows
        ]

        evidence_query = """
        MATCH (f:FeatureBlock)-[:BLOCK_OF]->(c:Creative)
        WHERE c.id IN $creative_ids
        OPTIONAL MATCH (f)-[r:EVIDENCE_FOR|REFERS_TO]->(t)
        RETURN c.id as creative_id,
               f.id as block_id,
               f.source_ref as source_ref,
               type(r) as rel_type,
               coalesce(t.id, '') as target_id,
               labels(t) as target_labels,
               coalesce(r.confidence, f.evidence_confidence, 0.0) as confidence,
               coalesce(r.method, '') as method,
               coalesce(r.evidence_ref, '') as evidence_ref
        LIMIT 200
        """
        evidence_rows = self._neo4j.run_query(evidence_query, {"creative_ids": result.creative_ids})
        result.evidence_refs = [
            {
                "creative_id": row.get("creative_id"),
                "block_id": row.get("block_id"),
                "source_ref": row.get("source_ref"),
                "relationship": row.get("rel_type"),
                "target_id": row.get("target_id"),
                "target_labels": row.get("target_labels", []),
                "confidence": row.get("confidence", 0.0),
                "method": row.get("method") or None,
                "evidence_ref": row.get("evidence_ref") or None,
            }
            for row in evidence_rows
            if row.get("rel_type")
        ]

        logger.info(
            "MMKG retrieval for '%s': %d nodes, %d paths, %d globals, %d evidence links",
            question[:60],
            len(result.nodes),
            len(result.paths),
            len(result.global_entities),
            len(result.evidence_refs),
        )
        return result


_mmkg_retriever: Optional[MMKGRetriever] = None


def get_mmkg_retriever() -> MMKGRetriever:
    """Get singleton MMKG retriever."""
    global _mmkg_retriever
    if _mmkg_retriever is None:
        _mmkg_retriever = MMKGRetriever()
    return _mmkg_retriever
