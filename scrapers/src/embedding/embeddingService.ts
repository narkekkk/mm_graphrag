import fs from 'fs';

import { GoogleGenerativeAI } from '@google/generative-ai';
import pLimit from 'p-limit';

import { AdDescription, AdEmbedding, EmbeddingCache } from '../types/Embedding';
import { AppLogger, buildLogger } from '../utils/logger';

const EMBEDDING_MODEL = 'gemini-embedding-001';
const CACHE_VERSION = '1.0';

export interface EmbeddingOptions {
  concurrency: number;
  apiKey: string;
  cacheFile: string;
  force: boolean;
}

export class EmbeddingService {
  private logger: AppLogger;
  private genAI: GoogleGenerativeAI;
  private cache: EmbeddingCache | null = null;
  private cacheFile: string = '';

  constructor(apiKey: string) {
    this.logger = buildLogger('embedding-service');
    this.genAI = new GoogleGenerativeAI(apiKey);
  }

  /**
   * Generate embeddings for all descriptions
   */
  async generateEmbeddings(
    descriptions: AdDescription[],
    options: EmbeddingOptions
  ): Promise<AdEmbedding[]> {
    const { concurrency, cacheFile, force } = options;
    this.cacheFile = cacheFile;

    // Load cache
    if (!force) {
      this.loadCache(cacheFile);
    }

    const embeddings: AdEmbedding[] = [];
    const toProcess: AdDescription[] = [];

    // Check cache for each description
    for (const desc of descriptions) {
      if (!force && this.cache?.embeddings[desc.adHash]) {
        const cached = this.cache.embeddings[desc.adHash];
        // Update description if it changed
        if (cached.description === desc.description) {
          embeddings.push(cached);
          continue;
        }
      }
      toProcess.push(desc);
    }

    this.logger.info({
      total: descriptions.length,
      cached: embeddings.length,
      toProcess: toProcess.length,
      concurrency,
    }, 'Starting embedding generation with gemini-embedding-001');

    if (toProcess.length === 0) {
      this.logger.info('All embeddings cached, skipping generation');
      return embeddings;
    }

    // Process in batches with concurrency
    const limit = pLimit(concurrency);
    let completed = 0;

    const results = await Promise.allSettled(
      toProcess.map(desc =>
        limit(async () => {
          try {
            const embedding = await this.generateEmbedding(desc);
            completed++;
            
            if (completed % 10 === 0 || completed === toProcess.length) {
              this.logger.info({ progress: `${completed}/${toProcess.length}` }, 'Embedding progress');
            }
            
            return embedding;
          } catch (error) {
            const err = error as Error;
            this.logger.warn({ adId: desc.adId, error: err.message }, 'Embedding failed');
            return null;
          }
        })
      )
    );

    // Collect successful embeddings
    for (const result of results) {
      if (result.status === 'fulfilled' && result.value) {
        embeddings.push(result.value);
        // Update cache
        if (!this.cache) {
          this.cache = {
            version: CACHE_VERSION,
            createdAt: new Date().toISOString(),
            updatedAt: new Date().toISOString(),
            embeddings: {},
          };
        }
        this.cache.embeddings[result.value.adHash] = result.value;
      }
    }

    // Save cache
    this.saveCache();

    this.logger.info({
      total: descriptions.length,
      generated: embeddings.length,
      failed: toProcess.length - (embeddings.length - (descriptions.length - toProcess.length)),
    }, 'Embedding generation complete');

    return embeddings;
  }

  /**
   * Generate embedding for a single description
   */
  private async generateEmbedding(desc: AdDescription): Promise<AdEmbedding> {
    const model = this.genAI.getGenerativeModel({ model: EMBEDDING_MODEL });

    const result = await model.embedContent(desc.description);
    const embedding = result.embedding.values;

    if (!embedding || embedding.length === 0) {
      throw new Error('Empty embedding response');
    }

    this.logger.debug({ adId: desc.adId, dimensions: embedding.length }, 'Embedding generated');

    return {
      adId: desc.adId,
      adHash: desc.adHash,
      description: desc.description,
      embedding,
      creativeType: desc.creativeType,
      processedAt: new Date().toISOString(),
    };
  }

  /**
   * Load cache from file
   */
  private loadCache(cacheFile: string): void {
    try {
      if (fs.existsSync(cacheFile)) {
        const data = fs.readFileSync(cacheFile, 'utf8');
        this.cache = JSON.parse(data);
        this.logger.info({ entries: Object.keys(this.cache?.embeddings || {}).length }, 'Loaded embedding cache');
      }
    } catch (error) {
      const err = error as Error;
      this.logger.warn({ error: err.message }, 'Failed to load cache, starting fresh');
      this.cache = null;
    }
  }

  /**
   * Save cache to file
   */
  private saveCache(): void {
    if (!this.cache || !this.cacheFile) return;

    try {
      this.cache.updatedAt = new Date().toISOString();
      fs.writeFileSync(this.cacheFile, JSON.stringify(this.cache, null, 2), 'utf8');
      this.logger.info({ entries: Object.keys(this.cache.embeddings).length }, 'Saved embedding cache');
    } catch (error) {
      const err = error as Error;
      this.logger.warn({ error: err.message }, 'Failed to save cache');
    }
  }

  /**
   * Get cache statistics
   */
  getCacheStats(): { entries: number; version: string } {
    return {
      entries: Object.keys(this.cache?.embeddings || {}).length,
      version: this.cache?.version || CACHE_VERSION,
    };
  }
}




