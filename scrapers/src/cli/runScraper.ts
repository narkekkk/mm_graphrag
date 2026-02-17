import dotenv from 'dotenv';

import { buildRuntimeConfig, RuntimeConfig } from '../config/runtimeConfig';
import { AdRepository } from '../db/adRepository';
import { Scraper } from '../scraper/baseScraper';
import { FacebookAdsScraper } from '../scraper/facebookAdsScraper';
import { GoogleAdsScraper } from '../scraper/googleAdsScraper';
import { TikTokAdsScraper } from '../scraper/tiktokAdsScraper';
import { exportResults } from '../services/exportService';
import { BaseAd } from '../types/Ad';
import { buildLogger } from '../utils/logger';

dotenv.config();

const logger = buildLogger('cli');

// State for graceful shutdown
let isShuttingDown = false;
let currentAds: BaseAd[] = [];
let repository: AdRepository | null = null;
let config: RuntimeConfig | null = null;

/**
 * Graceful shutdown handler - saves partial results and closes connections
 */
const shutdown = async (signal: string) => {
  if (isShuttingDown) return;
  isShuttingDown = true;

  logger.info({ signal }, 'Graceful shutdown initiated');

  try {
    // Export partial results if any
    if (currentAds.length > 0 && config) {
      logger.info({ count: currentAds.length }, 'Exporting partial results...');
      await exportResults(currentAds, {
        outputDir: config.outputDir,
        formats: config.outputFormats as Array<'json' | 'csv'>,
      });
      logger.info({ count: currentAds.length }, 'Partial results exported');
    }

    // Close database connection
    if (repository) {
      await repository.close();
      logger.info('Database connection closed');
    }
  } catch (error) {
    logger.error({ error }, 'Error during shutdown');
  }

  logger.info('Shutdown complete');
  process.exit(0);
};

// Register shutdown handlers
process.on('SIGINT', () => shutdown('SIGINT'));
process.on('SIGTERM', () => shutdown('SIGTERM'));

const main = async () => {
  config = buildRuntimeConfig(process.argv);
  logger.info(
    {
      query: config.query,
      advertiserName: config.advertiserName,
      adIds: config.adIds,
      quickSearch: config.quickSearch,
      maxPages: config.maxPages,
      concurrency: config.concurrency,
      proxyUrls: config.proxyUrls.length,
      platform: config.platform,
    },
    'Runtime configuration loaded',
  );

  let scraper: Scraper;
  if (config.platform === 'facebook') {
    scraper = new FacebookAdsScraper(config);
  } else if (config.platform === 'google') {
    scraper = new GoogleAdsScraper(config);
  } else {
    scraper = new TikTokAdsScraper(config);
  }

  // Run scraper and capture results for potential partial export
  const ads = await scraper.run();
  currentAds = ads;
  logger.info({ count: ads.length }, 'Scrape completed');

  // Check if shutdown was requested during scraping
  if (isShuttingDown) {
    return;
  }

  if (config.persist) {
    try {
      repository = new AdRepository();
      const { created, updated } = await repository.upsertAds(ads);
      logger.info({ created, updated }, 'Persistence finished');
      await repository.close();
      repository = null;
    } catch (error) {
      logger.error({ error }, 'Failed to persist to database, continuing with export');
    }
  }

  // Check if shutdown was requested during persistence
  if (isShuttingDown) {
    return;
  }

  await exportResults(ads, {
    outputDir: config.outputDir,
    formats: config.outputFormats as Array<'json' | 'csv'>,
  });

  logger.info('Export finished');
};

main().catch((error) => {
  logger.error({ error }, 'Scraper run failed');
  process.exit(1);
});
