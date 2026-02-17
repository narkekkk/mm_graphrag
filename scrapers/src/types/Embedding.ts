/**
 * Types for the embedding and clustering pipeline
 */

export interface EmbeddingConfig {
  /** Input JSON file(s) from scraper */
  inputFiles: string[];
  /** Output file for cluster results */
  outputFile: string;
  /** Directory for downloaded creatives */
  creativesDir: string;
  /** Path to embeddings cache file */
  cacheFile: string;
  /** Number of parallel requests (default: 5) */
  concurrency: number;
  /** HDBSCAN min_cluster_size parameter (default: 5) */
  minClusterSize: number;
  /** HDBSCAN min_samples parameter (default: 3) */
  minSamples: number;
  /** Skip download step if creatives already exist */
  skipDownload: boolean;
  /** Reprocess all (ignore embedding cache) */
  force: boolean;
  /** Gemini API key */
  geminiApiKey: string;
}

export interface CreativeFile {
  adId: string;
  adHash: string;
  type: 'video' | 'image';
  localPath: string;
  originalUrl: string;
}

export interface AdDescription {
  adId: string;
  adHash: string;
  description: string;
  creativeType: 'video' | 'image';
  processedAt: string;
}

export interface AdEmbedding {
  adId: string;
  adHash: string;
  description: string;
  embedding: number[];
  creativeType: 'video' | 'image';
  processedAt: string;
}

export interface ClusterMember {
  adHash: string;
  adId: string;
  description: string;
  confidence?: number;
}

export interface Cluster {
  clusterId: number;
  label: string;
  adCount: number;
  ads: ClusterMember[];
  centroid?: number[];
}

export interface ClusterResult {
  processedAt: string;
  totalAds: number;
  clusteredAds: number;
  noiseAds: number;
  clusterCount: number;
  clusters: Cluster[];
  embeddings: Record<string, {
    adId: string;
    description: string;
    clusterId: number;
    confidence?: number;
  }>;
}

export interface EmbeddingCache {
  version: string;
  createdAt: string;
  updatedAt: string;
  embeddings: Record<string, AdEmbedding>;
}

export interface DownloadProgress {
  total: number;
  completed: number;
  failed: number;
  skipped: number;
}

export interface AnalysisProgress {
  total: number;
  completed: number;
  failed: number;
  cached: number;
}

export interface PipelineStats {
  downloadStats: DownloadProgress;
  analysisStats: AnalysisProgress;
  embeddingStats: {
    total: number;
    generated: number;
    cached: number;
  };
  clusteringStats: {
    totalEmbeddings: number;
    clustersFound: number;
    noisePoints: number;
  };
  duration: {
    download: number;
    analysis: number;
    embedding: number;
    clustering: number;
    total: number;
  };
}




