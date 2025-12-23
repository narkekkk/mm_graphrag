"""
Path Ranking Service for relevance-based path ordering.

Ranks paths based on relevance to user questions using
length-based scoring, semantic similarity, and edge importance.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import structlog

from src.core.config import get_settings
from src.services.embedder import get_embedding_service, EmbeddingService
from src.services.path_retriever import Path, PathNode, PathRelationship

settings = get_settings()
logger = structlog.get_logger()


# Edge importance weights for marketing analysis
EDGE_WEIGHTS = {
    # High importance - direct marketing impact
    "EVOKES": 1.0,
    "STARTS_WITH": 0.95,
    "ENDS_WITH": 0.9,
    "CROSS_MODAL_REINFORCES": 0.95,
    "CROSS_MODAL_DEMONSTRATES": 0.9,
    "CROSS_MODAL_ILLUSTRATES": 0.85,

    # Medium importance - structural relationships
    "FEATURES": 0.7,
    "SHOWS": 0.7,
    "HAS_SCENARIO": 0.65,
    "SET_IN": 0.6,
    "HAS_SCENE_ELEMENT": 0.65,
    "HAS_TEXT_ELEMENT": 0.65,

    # Supporting relationships
    "IS_TYPE": 0.5,
    "HAS_ROLE": 0.5,
    "BY_COMPETITOR": 0.6,
    "BELONGS_TO": 0.4,

    # Text knowledge relationships
    "TEXT_SUPPORTS": 0.8,
    "TEXT_LEADS_TO": 0.75,
    "TEXT_AMPLIFIES": 0.85,
    "TEXT_CONTRADICTS": 0.7,

    # Scene relationships
    "SCENE_NEAR": 0.5,
    "SCENE_INTERACTING_WITH": 0.7,
    "SCENE_USING": 0.65,
}

# Node type importance for marketing
NODE_WEIGHTS = {
    "Hook": 1.0,
    "Emotion": 0.95,
    "CTA": 0.9,
    "TextNode": 0.85,
    "SceneNode": 0.8,
    "Speaker": 0.75,
    "Object": 0.7,
    "Creative": 0.65,
    "Scenario": 0.6,
    "Context": 0.55,
}


@dataclass
class RankedPath:
    """A path with relevance score."""
    path: Path
    score: float
    length_score: float
    semantic_score: float
    edge_score: float
    node_score: float
    amplifier_bonus: float = 0.0
    explanation: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path.to_dict(),
            "score": self.score,
            "components": {
                "length": self.length_score,
                "semantic": self.semantic_score,
                "edge": self.edge_score,
                "node": self.node_score,
                "amplifier": self.amplifier_bonus,
            },
            "explanation": self.explanation,
        }


class PathRanker:
    """
    Ranks paths by relevance to user questions.

    Scoring components:
    - Length-based: Shorter paths often more direct/relevant
    - Semantic similarity: Path content similarity to question
    - Edge importance: Marketing-relevant relationships
    - Node importance: Key node types in path
    - Amplifier detection: Bonus for reinforcement patterns
    """

    def __init__(
        self,
        embedding_service: Optional[EmbeddingService] = None,
        length_weight: float = 0.15,
        semantic_weight: float = 0.35,
        edge_weight: float = 0.25,
        node_weight: float = 0.15,
        amplifier_weight: float = 0.10,
    ):
        self._embedder = embedding_service or get_embedding_service()

        # Scoring weights (should sum to 1.0)
        self._length_weight = length_weight
        self._semantic_weight = semantic_weight
        self._edge_weight = edge_weight
        self._node_weight = node_weight
        self._amplifier_weight = amplifier_weight

        self._question_embedding: Optional[np.ndarray] = None

    async def rank_paths(
        self,
        paths: List[Path],
        question: str,
        top_k: int = 20,
    ) -> List[RankedPath]:
        """
        Rank paths by relevance to question.

        Args:
            paths: List of paths to rank
            question: User's question for semantic matching
            top_k: Number of top paths to return

        Returns:
            List of RankedPath objects sorted by score
        """
        if not paths:
            return []

        logger.info(f"Ranking {len(paths)} paths for relevance")

        # Get question embedding for semantic scoring
        question_emb = await self._embedder.generate_query_embedding(question)
        self._question_embedding = np.array(question_emb)

        ranked_paths = []

        for path in paths:
            ranked = await self._score_path(path, question)
            ranked_paths.append(ranked)

        # Sort by score descending
        ranked_paths.sort(key=lambda x: x.score, reverse=True)

        logger.info(f"Top path score: {ranked_paths[0].score:.3f}" if ranked_paths else "No paths")

        return ranked_paths[:top_k]

    async def _score_path(self, path: Path, question: str) -> RankedPath:
        """Score a single path."""
        # 1. Length score (prefer shorter paths, with diminishing penalty)
        length_score = self._compute_length_score(path)

        # 2. Semantic similarity score
        semantic_score = await self._compute_semantic_score(path)

        # 3. Edge importance score
        edge_score = self._compute_edge_score(path)

        # 4. Node importance score
        node_score = self._compute_node_score(path)

        # 5. Amplifier bonus
        amplifier_bonus = self._compute_amplifier_bonus(path)

        # Combined score
        total_score = (
            self._length_weight * length_score +
            self._semantic_weight * semantic_score +
            self._edge_weight * edge_score +
            self._node_weight * node_score +
            self._amplifier_weight * amplifier_bonus
        )

        # Generate explanation
        explanation = self._generate_explanation(
            path, length_score, semantic_score, edge_score, node_score, amplifier_bonus
        )

        return RankedPath(
            path=path,
            score=total_score,
            length_score=length_score,
            semantic_score=semantic_score,
            edge_score=edge_score,
            node_score=node_score,
            amplifier_bonus=amplifier_bonus,
            explanation=explanation,
        )

    def _compute_length_score(self, path: Path) -> float:
        """
        Compute length-based score.
        Shorter paths get higher scores, with diminishing penalty.
        """
        length = path.length

        if length == 0:
            return 0.0
        elif length == 1:
            return 1.0
        elif length == 2:
            return 0.85
        elif length == 3:
            return 0.7
        elif length == 4:
            return 0.55
        else:
            return max(0.3, 1.0 - (length * 0.15))

    async def _compute_semantic_score(self, path: Path) -> float:
        """
        Compute semantic similarity between path content and question.
        """
        if self._question_embedding is None:
            return 0.5

        # Build path text representation
        path_text_parts = []

        for node in path.nodes:
            # Extract descriptive content from node
            props = node.properties
            desc = props.get("description", props.get("content", props.get("label", "")))
            if desc:
                path_text_parts.append(str(desc))
            path_text_parts.append(node.node_type)

        for rel in path.relationships:
            path_text_parts.append(rel.rel_type.replace("_", " "))

        path_text = " ".join(path_text_parts)

        if not path_text.strip():
            return 0.5

        try:
            # Get embedding for path text
            path_emb = await self._embedder.generate_embedding(path_text)
            path_emb = np.array(path_emb)

            # Compute cosine similarity
            similarity = np.dot(self._question_embedding, path_emb) / (
                np.linalg.norm(self._question_embedding) * np.linalg.norm(path_emb) + 1e-8
            )

            # Normalize to [0, 1]
            return float(max(0, min(1, (similarity + 1) / 2)))

        except Exception as e:
            logger.debug(f"Semantic scoring failed: {e}")
            return 0.5

    def _compute_edge_score(self, path: Path) -> float:
        """
        Compute score based on edge importance.
        """
        if not path.relationships:
            return 0.0

        scores = []
        for rel in path.relationships:
            rel_type = rel.rel_type.upper()

            # Check for exact match
            if rel_type in EDGE_WEIGHTS:
                scores.append(EDGE_WEIGHTS[rel_type])
            else:
                # Check for prefix match (e.g., CROSS_MODAL_*)
                matched = False
                for pattern, weight in EDGE_WEIGHTS.items():
                    if rel_type.startswith(pattern) or pattern in rel_type:
                        scores.append(weight)
                        matched = True
                        break

                if not matched:
                    scores.append(0.5)  # Default weight for unknown edges

        return sum(scores) / len(scores) if scores else 0.5

    def _compute_node_score(self, path: Path) -> float:
        """
        Compute score based on node type importance.
        """
        if not path.nodes:
            return 0.0

        scores = []
        for node in path.nodes:
            node_type = node.node_type
            weight = NODE_WEIGHTS.get(node_type, 0.5)
            scores.append(weight)

        return sum(scores) / len(scores) if scores else 0.5

    def _compute_amplifier_bonus(self, path: Path) -> float:
        """
        Compute bonus for paths with amplification patterns.
        These indicate visual-text reinforcement which is valuable for analysis.
        """
        amplifier_patterns = [
            "REINFORCES", "AMPLIFIES", "DEMONSTRATES",
            "SUPPORTS", "ILLUSTRATES", "EVOKES"
        ]

        bonus = 0.0
        for rel in path.relationships:
            rel_type = rel.rel_type.upper()
            for pattern in amplifier_patterns:
                if pattern in rel_type:
                    bonus += 0.2
                    break

        # Cap bonus at 1.0
        return min(1.0, bonus)

    def _generate_explanation(
        self,
        path: Path,
        length_score: float,
        semantic_score: float,
        edge_score: float,
        node_score: float,
        amplifier_bonus: float,
    ) -> str:
        """Generate human-readable explanation of the score."""
        reasons = []

        if length_score > 0.8:
            reasons.append("direct connection")
        elif length_score < 0.5:
            reasons.append("longer path")

        if semantic_score > 0.7:
            reasons.append("highly relevant content")
        elif semantic_score < 0.4:
            reasons.append("low content relevance")

        if edge_score > 0.8:
            reasons.append("important relationships")

        if amplifier_bonus > 0.3:
            reasons.append("reinforcement pattern")

        # Identify key nodes
        key_nodes = [n.node_type for n in path.nodes if n.node_type in ["Hook", "Emotion", "CTA"]]
        if key_nodes:
            reasons.append(f"involves {', '.join(set(key_nodes))}")

        return "; ".join(reasons) if reasons else "general relevance"

    def compute_path_score(
        self,
        path: Path,
        question_emb: Optional[np.ndarray] = None,
    ) -> float:
        """
        Compute relevance score for a single path (sync version).
        Used when embedding is already available.

        Args:
            path: Path to score
            question_emb: Pre-computed question embedding

        Returns:
            Score between 0 and 1
        """
        length_score = self._compute_length_score(path)
        edge_score = self._compute_edge_score(path)
        node_score = self._compute_node_score(path)
        amplifier_bonus = self._compute_amplifier_bonus(path)

        # Simplified scoring without semantic (no async)
        return (
            self._length_weight * length_score +
            (self._semantic_weight + self._edge_weight) * edge_score +
            self._node_weight * node_score +
            self._amplifier_weight * amplifier_bonus
        )


# Singleton instance
_path_ranker: Optional[PathRanker] = None


def get_path_ranker() -> PathRanker:
    """Get the path ranker singleton."""
    global _path_ranker
    if _path_ranker is None:
        _path_ranker = PathRanker()
    return _path_ranker
