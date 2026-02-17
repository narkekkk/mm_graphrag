import { HDBSCAN } from 'hdbscan-ts';

import { AdEmbedding, Cluster, ClusterResult, ClusterMember } from '../types/Embedding';
import { AppLogger, buildLogger } from '../utils/logger';

export interface ClusteringOptions {
  minClusterSize: number;
  minSamples: number;
}

export class ClusteringService {
  private logger: AppLogger;

  constructor() {
    this.logger = buildLogger('clustering-service');
  }

  /**
   * Cluster embeddings using HDBSCAN
   */
  cluster(embeddings: AdEmbedding[], options: ClusteringOptions): ClusterResult {
    const { minClusterSize, minSamples } = options;

    this.logger.info({
      totalEmbeddings: embeddings.length,
      minClusterSize,
      minSamples,
    }, 'Starting HDBSCAN clustering');

    if (embeddings.length < minClusterSize) {
      this.logger.warn({ embeddings: embeddings.length, minClusterSize }, 'Not enough embeddings for clustering');
      return this.createEmptyResult(embeddings);
    }

    // Extract embedding vectors
    const vectors = embeddings.map(e => e.embedding);

    // Run HDBSCAN
    const hdbscan = new HDBSCAN({
      minClusterSize,
      minSamples,
    });

    const labels = hdbscan.fit(vectors);

    // Group by cluster
    const clusterMap = new Map<number, AdEmbedding[]>();
    const noiseEmbeddings: AdEmbedding[] = [];

    for (let i = 0; i < labels.length; i++) {
      const label = labels[i];
      const embedding = embeddings[i];

      if (label === -1) {
        // Noise point
        noiseEmbeddings.push(embedding);
      } else {
        if (!clusterMap.has(label)) {
          clusterMap.set(label, []);
        }
        clusterMap.get(label)!.push(embedding);
      }
    }

    // Build cluster objects
    const clusters: Cluster[] = [];
    let clusterId = 0;

    for (const [, clusterEmbeddings] of clusterMap) {
      const members: ClusterMember[] = clusterEmbeddings.map(e => ({
        adHash: e.adHash,
        adId: e.adId,
        description: e.description,
      }));

      // Generate cluster label from common themes in descriptions
      const label = this.generateClusterLabel(clusterEmbeddings);

      // Calculate centroid
      const centroid = this.calculateCentroid(clusterEmbeddings.map(e => e.embedding));

      clusters.push({
        clusterId,
        label,
        adCount: members.length,
        ads: members,
        centroid,
      });

      clusterId++;
    }

    // Sort clusters by size (largest first)
    clusters.sort((a, b) => b.adCount - a.adCount);

    // Reassign cluster IDs after sorting
    clusters.forEach((c, idx) => {
      c.clusterId = idx;
    });

    // Build embeddings map
    const embeddingsMap: ClusterResult['embeddings'] = {};
    
    for (let i = 0; i < embeddings.length; i++) {
      const label = labels[i];
      const embedding = embeddings[i];
      
      // Find the new cluster ID after sorting
      let finalClusterId = -1;
      if (label !== -1) {
        const originalCluster = clusterMap.get(label);
        if (originalCluster) {
          const cluster = clusters.find(c => 
            c.ads.some(a => a.adHash === embedding.adHash)
          );
          finalClusterId = cluster?.clusterId ?? -1;
        }
      }

      embeddingsMap[embedding.adHash] = {
        adId: embedding.adId,
        description: embedding.description,
        clusterId: finalClusterId,
      };
    }

    const result: ClusterResult = {
      processedAt: new Date().toISOString(),
      totalAds: embeddings.length,
      clusteredAds: embeddings.length - noiseEmbeddings.length,
      noiseAds: noiseEmbeddings.length,
      clusterCount: clusters.length,
      clusters,
      embeddings: embeddingsMap,
    };

    this.logger.info({
      totalAds: result.totalAds,
      clusteredAds: result.clusteredAds,
      noiseAds: result.noiseAds,
      clusterCount: result.clusterCount,
    }, 'Clustering complete');

    return result;
  }

  /**
   * Generate a descriptive label for a cluster based on its members
   */
  private generateClusterLabel(embeddings: AdEmbedding[]): string {
    // Take first few descriptions and extract common themes
    const sampleDescriptions = embeddings.slice(0, 5).map(e => e.description);
    
    // Simple approach: use first description's key phrases
    // In production, you might use LLM to generate better labels
    const firstDesc = sampleDescriptions[0] || 'Unknown cluster';
    
    // Truncate to reasonable length
    if (firstDesc.length > 100) {
      return firstDesc.substring(0, 97) + '...';
    }
    
    return firstDesc;
  }

  /**
   * Calculate centroid of embedding vectors
   */
  private calculateCentroid(vectors: number[][]): number[] {
    if (vectors.length === 0) return [];

    const dimensions = vectors[0].length;
    const centroid = new Array(dimensions).fill(0);

    for (const vec of vectors) {
      for (let i = 0; i < dimensions; i++) {
        centroid[i] += vec[i];
      }
    }

    for (let i = 0; i < dimensions; i++) {
      centroid[i] /= vectors.length;
    }

    return centroid;
  }

  /**
   * Create empty result when clustering is not possible
   */
  private createEmptyResult(embeddings: AdEmbedding[]): ClusterResult {
    const embeddingsMap: ClusterResult['embeddings'] = {};
    
    for (const embedding of embeddings) {
      embeddingsMap[embedding.adHash] = {
        adId: embedding.adId,
        description: embedding.description,
        clusterId: -1,
      };
    }

    return {
      processedAt: new Date().toISOString(),
      totalAds: embeddings.length,
      clusteredAds: 0,
      noiseAds: embeddings.length,
      clusterCount: 0,
      clusters: [],
      embeddings: embeddingsMap,
    };
  }

  /**
   * Find similar ads to a given embedding
   */
  findSimilar(
    targetEmbedding: number[],
    embeddings: AdEmbedding[],
    topK: number = 10
  ): Array<{ adHash: string; adId: string; similarity: number }> {
    const similarities = embeddings.map(e => ({
      adHash: e.adHash,
      adId: e.adId,
      similarity: this.cosineSimilarity(targetEmbedding, e.embedding),
    }));

    similarities.sort((a, b) => b.similarity - a.similarity);

    return similarities.slice(0, topK);
  }

  /**
   * Calculate cosine similarity between two vectors
   */
  private cosineSimilarity(a: number[], b: number[]): number {
    if (a.length !== b.length) return 0;

    let dotProduct = 0;
    let normA = 0;
    let normB = 0;

    for (let i = 0; i < a.length; i++) {
      dotProduct += a[i] * b[i];
      normA += a[i] * a[i];
      normB += b[i] * b[i];
    }

    if (normA === 0 || normB === 0) return 0;

    return dotProduct / (Math.sqrt(normA) * Math.sqrt(normB));
  }
}

