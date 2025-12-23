"""Clustering service for discovering patterns and generating insights."""

import json
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.preprocessing import StandardScaler
import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential
import structlog

from src.core.config import get_settings
from src.db.qdrant import get_qdrant_client
from src.models.asset import AssetType

settings = get_settings()
logger = structlog.get_logger()

# Configure Gemini
genai.configure(api_key=settings.google_api_key)


@dataclass
class Cluster:
    """Represents a cluster of similar assets."""
    cluster_id: int
    size: int
    asset_ids: List[str]
    creative_ids: List[str]
    common_tags: List[str]
    centroid: Optional[List[float]] = None
    representative_descriptions: List[str] = None
    generated_insight: Optional[str] = None


@dataclass
class ClusteringResult:
    """Result of clustering operation."""
    clusters: List[Cluster]
    noise_count: int
    total_assets: int
    asset_type: Optional[str]


@dataclass
class Insight:
    """An insight generated from cluster analysis."""
    insight_id: str
    title: str
    description: str
    evidence: List[str]
    cluster_ids: List[int]
    confidence: float
    insight_type: str  # "pattern", "trend", "anomaly", "opportunity"


class ClusteringService:
    """Service for clustering assets and generating insights."""
    
    def __init__(self):
        self._qdrant = get_qdrant_client()
        self._model = genai.GenerativeModel(settings.normalizer_model)  # Use Flash for summaries
    
    async def cluster_assets(
        self,
        asset_type: Optional[str] = None,
        min_cluster_size: int = 3,
        min_samples: int = 2,
        cluster_selection_epsilon: float = 0.0,
    ) -> ClusteringResult:
        """
        Cluster assets using HDBSCAN algorithm.
        
        Args:
            asset_type: Filter by asset type (optional)
            min_cluster_size: Minimum cluster size
            min_samples: Minimum samples for core points
            cluster_selection_epsilon: Distance threshold for cluster selection
            
        Returns:
            ClusteringResult with discovered clusters
        """
        logger.info(f"Starting clustering for asset_type={asset_type}")
        
        # Get all vectors from Qdrant
        vectors_data = await self._qdrant.get_all_vectors(asset_type=asset_type)
        
        if len(vectors_data) < min_cluster_size:
            logger.warning(f"Not enough vectors for clustering: {len(vectors_data)}")
            return ClusteringResult(
                clusters=[],
                noise_count=len(vectors_data),
                total_assets=len(vectors_data),
                asset_type=asset_type,
            )
        
        # Extract vectors and metadata
        vectors = np.array([v["vector"] for v in vectors_data])
        
        # Normalize vectors
        scaler = StandardScaler()
        vectors_normalized = scaler.fit_transform(vectors)
        
        # Run HDBSCAN
        clusterer = HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            cluster_selection_epsilon=cluster_selection_epsilon,
            metric='euclidean',
        )
        
        labels = clusterer.fit_predict(vectors_normalized)
        
        # Process clusters
        clusters = []
        unique_labels = set(labels)
        
        for label in unique_labels:
            if label == -1:  # Skip noise
                continue
            
            # Get indices for this cluster
            indices = np.where(labels == label)[0]
            
            # Gather cluster data
            cluster_vectors = vectors[indices]
            cluster_data = [vectors_data[i] for i in indices]
            
            # Extract metadata
            asset_ids = [d["payload"]["asset_id"] for d in cluster_data]
            creative_ids = list(set(d["payload"]["creative_id"] for d in cluster_data))
            descriptions = [d["payload"]["description"] for d in cluster_data]
            
            # Find common tags
            all_tags = []
            for d in cluster_data:
                all_tags.extend(d["payload"].get("normalized_tags", []))
            tag_counts = Counter(all_tags)
            common_tags = [tag for tag, count in tag_counts.most_common(5) if count >= 2]
            
            # Calculate centroid
            centroid = np.mean(cluster_vectors, axis=0).tolist()
            
            # Sample representative descriptions
            sample_size = min(5, len(descriptions))
            representative = descriptions[:sample_size]
            
            clusters.append(Cluster(
                cluster_id=int(label),
                size=len(indices),
                asset_ids=asset_ids,
                creative_ids=creative_ids,
                common_tags=common_tags,
                centroid=centroid,
                representative_descriptions=representative,
            ))
        
        # Sort by size
        clusters.sort(key=lambda c: c.size, reverse=True)
        
        noise_count = int(np.sum(labels == -1))
        
        logger.info(f"Clustering complete: {len(clusters)} clusters, {noise_count} noise points")
        
        return ClusteringResult(
            clusters=clusters,
            noise_count=noise_count,
            total_assets=len(vectors_data),
            asset_type=asset_type,
        )
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
    )
    async def generate_cluster_insight(
        self,
        cluster: Cluster,
        asset_type: str,
    ) -> str:
        """
        Generate a human-readable insight for a cluster.
        
        Args:
            cluster: The cluster to analyze
            asset_type: Type of assets in the cluster
            
        Returns:
            Generated insight text
        """
        prompt = f"""Analyze this cluster of similar {asset_type}s from advertising creatives and generate a concise marketing insight.

CLUSTER DATA:
- Size: {cluster.size} similar assets across {len(cluster.creative_ids)} creatives
- Common tags: {', '.join(cluster.common_tags) if cluster.common_tags else 'None identified'}
- Representative examples:
{chr(10).join(f'  - "{desc}"' for desc in cluster.representative_descriptions[:5])}

Generate a brief insight (2-3 sentences) that:
1. Identifies the pattern or theme
2. Explains why this might be effective in advertising
3. Suggests how this insight could be applied

Return ONLY the insight text, no formatting or labels."""

        try:
            response = self._model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.3,
                    max_output_tokens=200,
                ),
            )
            return response.text.strip()
        except Exception as e:
            logger.error(f"Failed to generate cluster insight: {e}")
            return f"Cluster of {cluster.size} similar {asset_type}s with common themes: {', '.join(cluster.common_tags[:3])}"
    
    async def generate_insights_report(
        self,
        clustering_result: ClusteringResult,
        top_n: int = 5,
    ) -> List[Insight]:
        """
        Generate insights from clustering results.
        
        Args:
            clustering_result: Result from cluster_assets()
            top_n: Number of top clusters to analyze
            
        Returns:
            List of generated insights
        """
        insights = []
        
        # Analyze top clusters
        for i, cluster in enumerate(clustering_result.clusters[:top_n]):
            # Generate insight for this cluster
            insight_text = await self.generate_cluster_insight(
                cluster,
                clustering_result.asset_type or "asset",
            )
            
            insights.append(Insight(
                insight_id=f"insight_{clustering_result.asset_type}_{i}",
                title=f"Pattern #{i+1}: {cluster.common_tags[0] if cluster.common_tags else 'Unnamed'}",
                description=insight_text,
                evidence=cluster.representative_descriptions[:3],
                cluster_ids=[cluster.cluster_id],
                confidence=min(1.0, cluster.size / 10),  # Higher confidence for larger clusters
                insight_type="pattern",
            ))
        
        return insights
    
    async def find_emerging_patterns(
        self,
        asset_type: Optional[str] = None,
        time_window_days: int = 7,
    ) -> List[Dict]:
        """
        Find patterns that are emerging (increasing in frequency).
        
        This compares recent clusters to historical data.
        """
        # This would require temporal data - placeholder for now
        logger.info("Emerging patterns analysis not yet implemented")
        return []
    
    async def detect_anomalies(
        self,
        asset_type: Optional[str] = None,
    ) -> List[Dict]:
        """
        Detect anomalous assets that don't fit common patterns.
        
        These could represent innovative approaches or mistakes.
        """
        # Get clustering result
        result = await self.cluster_assets(asset_type=asset_type)
        
        # Noise points are potential anomalies
        vectors_data = await self._qdrant.get_all_vectors(asset_type=asset_type)
        
        # This is a simplified version - in production, you'd want more sophisticated detection
        anomalies = []
        
        # For now, return info about noise points
        return {
            "total_anomalies": result.noise_count,
            "percentage": round(result.noise_count / result.total_assets * 100, 2) if result.total_assets > 0 else 0,
            "message": f"{result.noise_count} assets don't fit into any clear pattern cluster",
        }
    
    async def compare_competitors(
        self,
        competitor_ids: List[str],
        asset_type: Optional[str] = None,
    ) -> Dict:
        """
        Compare creative patterns between competitors.
        
        Args:
            competitor_ids: List of competitor UUIDs to compare
            asset_type: Filter by asset type
            
        Returns:
            Comparison analysis
        """
        # This would require joining with PostgreSQL data
        # Placeholder for future implementation
        logger.info("Competitor comparison not yet implemented")
        return {
            "message": "Competitor comparison requires additional implementation",
            "competitor_ids": competitor_ids,
        }


# Singleton instance
_clustering_service: Optional[ClusteringService] = None


def get_clustering_service() -> ClusteringService:
    """Get the clustering service singleton."""
    global _clustering_service
    if _clustering_service is None:
        _clustering_service = ClusteringService()
    return _clustering_service

