import fs from 'fs';
import path from 'path';
import { glob } from 'glob';

import { Command } from 'commander';
import dotenv from 'dotenv';

import { CreativeDownloader } from '../embedding/creativeDownloader';
import { CreativeAnalyzer } from '../embedding/creativeAnalyzer';
import { EmbeddingService } from '../embedding/embeddingService';
import { ClusteringService } from '../embedding/clusteringService';
import { EmbeddingConfig, AdDescription, PipelineStats } from '../types/Embedding';
import { BaseAd } from '../types/Ad';
import { AppLogger, buildLogger } from '../utils/logger';

dotenv.config();

const logger: AppLogger = buildLogger('embedding-pipeline');

interface CliOptions {
  input: string;
  output: string;
  creativesDir: string;
  cacheFile: string;
  concurrency: string;
  minClusterSize: string;
  minSamples: string;
  skipDownload: boolean;
  force: boolean;
}

async function loadAds(inputPattern: string): Promise<BaseAd[]> {
  // Expand glob pattern
  const files = await glob(inputPattern, { absolute: true });
  
  if (files.length === 0) {
    throw new Error(`No files found matching pattern: ${inputPattern}`);
  }

  logger.info({ files: files.length, pattern: inputPattern }, 'Found input files');

  const allAds: BaseAd[] = [];

  for (const file of files) {
    try {
      const content = fs.readFileSync(file, 'utf8');
      const ads = JSON.parse(content) as BaseAd[];
      
      if (Array.isArray(ads)) {
        allAds.push(...ads);
        logger.info({ file: path.basename(file), ads: ads.length }, 'Loaded ads from file');
      }
    } catch (error) {
      const err = error as Error;
      logger.warn({ file, error: err.message }, 'Failed to load file');
    }
  }

  // Deduplicate by hash
  const uniqueAds = new Map<string, BaseAd>();
  for (const ad of allAds) {
    const key = ad.hash || ad.adId;
    if (!uniqueAds.has(key)) {
      uniqueAds.set(key, ad);
    }
  }

  logger.info({ total: allAds.length, unique: uniqueAds.size }, 'Loaded all ads');

  return Array.from(uniqueAds.values());
}

async function runPipeline(config: EmbeddingConfig): Promise<void> {
  const startTime = Date.now();
  const stats: PipelineStats = {
    downloadStats: { total: 0, completed: 0, failed: 0, skipped: 0 },
    analysisStats: { total: 0, completed: 0, failed: 0, cached: 0 },
    embeddingStats: { total: 0, generated: 0, cached: 0 },
    clusteringStats: { totalEmbeddings: 0, clustersFound: 0, noisePoints: 0 },
    duration: { download: 0, analysis: 0, embedding: 0, clustering: 0, total: 0 },
  };

  logger.info('='.repeat(60));
  logger.info('Starting Video Embedding & Clustering Pipeline');
  logger.info('='.repeat(60));

  // Step 1: Load ads
  logger.info('\n📁 Step 1: Loading ads from input files...');
  const ads = await loadAds(config.inputFiles[0]);

  // Filter ads with creatives
  const adsWithCreatives = ads.filter(ad => 
    ad.assets?.videoUrl || ad.assets?.imageUrl || ad.assets?.thumbnailUrl
  );

  logger.info({ 
    totalAds: ads.length, 
    withCreatives: adsWithCreatives.length 
  }, 'Ads loaded');

  if (adsWithCreatives.length === 0) {
    logger.error('No ads with creatives found');
    return;
  }

  // Step 2: Download creatives
  let downloadStart = Date.now();
  logger.info('\n📥 Step 2: Downloading creatives...');

  const downloader = new CreativeDownloader();
  const creativeFiles = await downloader.downloadAll(adsWithCreatives, {
    creativesDir: config.creativesDir,
    concurrency: config.concurrency,
    skipExisting: !config.force,
  });

  stats.downloadStats = downloader.getProgress();
  stats.duration.download = Date.now() - downloadStart;

  logger.info({ 
    downloaded: creativeFiles.length,
    duration: `${(stats.duration.download / 1000).toFixed(1)}s` 
  }, 'Download complete');

  if (creativeFiles.length === 0) {
    logger.error('No creatives downloaded successfully');
    return;
  }

  // Step 3: Analyze creatives with Gemini
  let analysisStart = Date.now();
  logger.info('\n🤖 Step 3: Analyzing creatives with Gemini 2.5 Flash...');

  const analyzer = new CreativeAnalyzer(config.geminiApiKey);
  
  // Load existing descriptions from cache if available
  let existingDescriptions: Map<string, AdDescription> | undefined;
  if (!config.force && fs.existsSync(config.cacheFile)) {
    try {
      const cache = JSON.parse(fs.readFileSync(config.cacheFile, 'utf8'));
      existingDescriptions = new Map(
        Object.entries(cache.embeddings || {}).map(([hash, data]: [string, any]) => [
          hash,
          {
            adId: data.adId,
            adHash: hash,
            description: data.description,
            creativeType: data.creativeType || 'video',
            processedAt: data.processedAt || new Date().toISOString(),
          },
        ])
      );
      logger.info({ cached: existingDescriptions.size }, 'Loaded cached descriptions');
    } catch {
      // Ignore cache errors
    }
  }

  const descriptions = await analyzer.analyzeAll(creativeFiles, {
    concurrency: config.concurrency,
    apiKey: config.geminiApiKey,
  }, existingDescriptions);

  stats.analysisStats = analyzer.getProgress();
  stats.duration.analysis = Date.now() - analysisStart;

  logger.info({ 
    analyzed: descriptions.length,
    duration: `${(stats.duration.analysis / 1000).toFixed(1)}s` 
  }, 'Analysis complete');

  if (descriptions.length === 0) {
    logger.error('No descriptions generated');
    return;
  }

  // Step 4: Generate embeddings
  let embeddingStart = Date.now();
  logger.info('\n🔢 Step 4: Generating embeddings with gemini-embedding-001...');

  const embeddingService = new EmbeddingService(config.geminiApiKey);
  const embeddings = await embeddingService.generateEmbeddings(descriptions, {
    concurrency: config.concurrency,
    apiKey: config.geminiApiKey,
    cacheFile: config.cacheFile,
    force: config.force,
  });

  const cacheStats = embeddingService.getCacheStats();
  stats.embeddingStats = {
    total: descriptions.length,
    generated: embeddings.length,
    cached: cacheStats.entries,
  };
  stats.duration.embedding = Date.now() - embeddingStart;

  logger.info({ 
    embeddings: embeddings.length,
    duration: `${(stats.duration.embedding / 1000).toFixed(1)}s` 
  }, 'Embedding generation complete');

  if (embeddings.length === 0) {
    logger.error('No embeddings generated');
    return;
  }

  // Step 5: Cluster embeddings
  let clusteringStart = Date.now();
  logger.info('\n🎯 Step 5: Clustering with HDBSCAN...');

  const clusteringService = new ClusteringService();
  const clusterResult = clusteringService.cluster(embeddings, {
    minClusterSize: config.minClusterSize,
    minSamples: config.minSamples,
  });

  stats.clusteringStats = {
    totalEmbeddings: embeddings.length,
    clustersFound: clusterResult.clusterCount,
    noisePoints: clusterResult.noiseAds,
  };
  stats.duration.clustering = Date.now() - clusteringStart;

  logger.info({ 
    clusters: clusterResult.clusterCount,
    noise: clusterResult.noiseAds,
    duration: `${(stats.duration.clustering / 1000).toFixed(1)}s` 
  }, 'Clustering complete');

  // Step 6: Save results
  logger.info('\n💾 Step 6: Saving results...');

  // Ensure output directory exists
  const outputDir = path.dirname(config.outputFile);
  fs.mkdirSync(outputDir, { recursive: true });

  // Save cluster results
  fs.writeFileSync(config.outputFile, JSON.stringify(clusterResult, null, 2), 'utf8');
  logger.info({ file: config.outputFile }, 'Saved cluster results');

  // Calculate total duration
  stats.duration.total = Date.now() - startTime;

  // Print summary
  logger.info('\n' + '='.repeat(60));
  logger.info('Pipeline Complete - Summary');
  logger.info('='.repeat(60));
  logger.info(`Total ads processed: ${ads.length}`);
  logger.info(`Creatives downloaded: ${creativeFiles.length} (${stats.downloadStats.skipped} cached)`);
  logger.info(`Descriptions generated: ${descriptions.length} (${stats.analysisStats.cached} cached)`);
  logger.info(`Embeddings generated: ${embeddings.length}`);
  logger.info(`Clusters found: ${clusterResult.clusterCount}`);
  logger.info(`Noise points: ${clusterResult.noiseAds}`);
  logger.info(`Total duration: ${(stats.duration.total / 1000).toFixed(1)}s`);
  logger.info('='.repeat(60));

  // Print cluster summary
  if (clusterResult.clusters.length > 0) {
    logger.info('\nTop clusters:');
    for (const cluster of clusterResult.clusters.slice(0, 5)) {
      logger.info(`  Cluster ${cluster.clusterId}: ${cluster.adCount} ads - "${cluster.label.substring(0, 60)}..."`);
    }
  }
}

// CLI setup
const program = new Command();

program
  .name('embed')
  .description('Process ad creatives through Gemini and cluster using HDBSCAN')
  .requiredOption('-i, --input <pattern>', 'Input JSON file(s) glob pattern', 'output/ads-*.json')
  .option('-o, --output <file>', 'Output file for cluster results', 'output/clusters.json')
  .option('-d, --creatives-dir <dir>', 'Directory for downloaded creatives', 'output/creatives')
  .option('-c, --cache-file <file>', 'Embeddings cache file', 'output/embeddings-cache.json')
  .option('--concurrency <n>', 'Number of parallel requests', '5')
  .option('--min-cluster-size <n>', 'HDBSCAN min_cluster_size parameter', '5')
  .option('--min-samples <n>', 'HDBSCAN min_samples parameter', '3')
  .option('--skip-download', 'Skip download step if creatives exist', false)
  .option('--force', 'Reprocess all (ignore cache)', false)
  .action(async (options: CliOptions) => {
    // Check for API key
    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
      logger.error('GEMINI_API_KEY environment variable is required');
      process.exit(1);
    }

    const config: EmbeddingConfig = {
      inputFiles: [options.input],
      outputFile: options.output,
      creativesDir: options.creativesDir,
      cacheFile: options.cacheFile,
      concurrency: parseInt(options.concurrency, 10),
      minClusterSize: parseInt(options.minClusterSize, 10),
      minSamples: parseInt(options.minSamples, 10),
      skipDownload: options.skipDownload,
      force: options.force,
      geminiApiKey: apiKey,
    };

    logger.info({ config: { ...config, geminiApiKey: '***' } }, 'Starting with config');

    try {
      await runPipeline(config);
    } catch (error) {
      const err = error as Error;
      logger.error({ error: err.message, stack: err.stack }, 'Pipeline failed');
      process.exit(1);
    }
  });

program.parse();




