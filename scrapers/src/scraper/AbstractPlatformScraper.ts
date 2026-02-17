import { BrowserContext, Page } from 'playwright';

import { RuntimeConfig } from '../config/runtimeConfig';
import { BaseAd } from '../types/Ad';
import { computeAdHash } from '../utils/hash';
import { AppLogger, buildLogger } from '../utils/logger';

import { Scraper } from './baseScraper';

/**
 * Abstract base class for platform-specific ad scrapers.
 * Provides common functionality for rate limiting, scrolling, and result management.
 */
export abstract class AbstractPlatformScraper<T extends BaseAd> implements Scraper {
  protected results = new Map<string, T>();
  protected logger: AppLogger;
  protected lastRequestTime = 0;

  constructor(protected config: RuntimeConfig) {
    this.logger = buildLogger(this.getPlatformName());
  }

  /**
   * Platform identifier used for logging
   */
  abstract getPlatformName(): string;

  /**
   * Main entry point for the scraper
   */
  abstract run(): Promise<T[]>;

  /**
   * Build the initial search URL for the platform
   */
  abstract buildSearchUrl(): string;

  /**
   * Rate limiting with jitter to avoid detection
   */
  protected async rateLimit(): Promise<void> {
    if (!this.config.randomizeDelays) return;

    const minInterval = 60_000 / this.config.requestsPerMinute;
    const elapsed = Date.now() - this.lastRequestTime;

    if (elapsed < minInterval) {
      const jitter = this.config.randomizeDelays
        ? minInterval * 0.3 * (Math.random() - 0.5)
        : 0;
      const delay = minInterval - elapsed + jitter;

      if (delay > 0) {
        await new Promise((resolve) => setTimeout(resolve, delay));
      }
    }

    this.lastRequestTime = Date.now();
  }

  /**
   * Apply stealth settings to browser context
   */
  protected async decorateContext(context: BrowserContext): Promise<void> {
    const userAgent =
      this.config.userAgent ||
      'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36';

    await context.setExtraHTTPHeaders({
      'User-Agent': userAgent,
      'Accept-Language': 'en-US,en;q=0.9',
    });

    // Add stealth overrides
    await context.addInitScript(() => {
      Object.defineProperty(navigator, 'webdriver', {
        get: () => undefined,
      });

      Object.defineProperty(navigator, 'languages', {
        get: () => ['en-US', 'en'],
      });

      // Mock chrome object
      if (!(window as any).chrome) {
        (window as any).chrome = {
          runtime: {},
          loadTimes: function () {},
          csi: function () {},
          app: {},
        };
      }
    });
  }

  /**
   * Adaptive scrolling that waits for new content
   */
  protected async adaptiveScroll(page: Page): Promise<void> {
    this.logger.info('Starting adaptive scroll...');

    let previousCount = this.results.size;
    let noNewAdsCount = 0;
    let scrollCount = 0;
    const maxScrolls = this.config.maxPages || 50;

    while (scrollCount < maxScrolls && noNewAdsCount < this.config.maxConsecutiveNoAds) {
      scrollCount++;

      // Perform scroll
      await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));

      // Dynamic wait based on content loading
      const startWait = Date.now();
      const maxWait = this.config.maxScrollDelay;

      while (Date.now() - startWait < maxWait) {
        await page.waitForTimeout(100);

        const currentCount = this.results.size;
        if (currentCount > previousCount) {
          // New content loaded, brief settle time then continue
          await page.waitForTimeout(200);
          break;
        }

        // Check for loading indicators
        const isLoading = await page.evaluate(() => {
          const spinner = document.querySelector(
            '[data-visualcompletion="loading-state"], [role="progressbar"], .loading, [class*="spinner"]',
          );
          return spinner !== null;
        });

        if (!isLoading && Date.now() - startWait > this.config.minScrollDelay) {
          break;
        }
      }

      const currentCount = this.results.size;
      const added = currentCount - previousCount;

      this.logger.debug({ scroll: scrollCount, added, total: currentCount }, 'Scroll completed');

      if (added === 0) {
        noNewAdsCount++;

        // Try micro-scroll to trigger lazy loading
        await page.evaluate(() => window.scrollBy(0, -100));
        await page.waitForTimeout(100);
        await page.evaluate(() => window.scrollBy(0, 150));
      } else {
        noNewAdsCount = 0;
        previousCount = currentCount;
      }

      // Check for end of results
      const endReached = await page.evaluate(() => {
        const text = document.body.innerText.toLowerCase();
        return (
          text.includes('no more results') ||
          text.includes('no results') ||
          text.includes("that's all") ||
          text.includes('end of') ||
          text.includes('end of results')
        );
      });

      if (endReached) {
        this.logger.info('End of results detected');
        break;
      }
    }

    // Final wait for pending responses
    await page.waitForTimeout(1000);
    this.logger.info({ totalScrolls: scrollCount, totalAds: this.results.size }, 'Adaptive scroll complete');
  }

  /**
   * Fixed interval scrolling
   */
  protected async fixedScroll(page: Page, maxScrolls?: number): Promise<void> {
    this.logger.info('Starting fixed scroll...');

    const scrollLimit = Math.min(maxScrolls ?? this.config.maxPages ?? 25, 50);

    for (let i = 0; i < scrollLimit; i++) {
      await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));

      const delay =
        this.config.minScrollDelay + Math.random() * (this.config.maxScrollDelay - this.config.minScrollDelay);
      await page.waitForTimeout(delay);

      // Log progress periodically
      if ((i + 1) % 5 === 0) {
        this.logger.info({ scroll: i + 1, total: this.results.size }, 'Scroll progress');
      }

      // Check for end of scrollable content
      const hasMoreContent = await page.evaluate(() => {
        const scrollHeight = document.body.scrollHeight;
        const scrollTop = window.scrollY;
        const clientHeight = window.innerHeight;
        return scrollTop + clientHeight < scrollHeight - 100;
      });

      if (!hasMoreContent) {
        this.logger.info({ scroll: i + 1 }, 'Reached end of scrollable content');
        break;
      }
    }

    await page.waitForTimeout(2000);
    this.logger.info({ totalAds: this.results.size }, 'Fixed scroll complete');
  }

  /**
   * Validate that an ad has minimum required data
   */
  protected isValidAd(ad: Partial<T>): boolean {
    return !!(
      ad.adId &&
      ad.adId.length > 0 &&
      (ad.advertiserName || ad.headline || ad.assets?.videoUrl || ad.assets?.imageUrl)
    );
  }

  /**
   * Add an ad to results with deduplication
   */
  protected pushResult(ad: T): void {
    if (!this.isValidAd(ad)) {
      this.logger.debug({ adId: ad.adId }, 'Skipping invalid ad');
      return;
    }

    const hash = ad.hash ?? computeAdHash(ad.adId, ad.startDate);
    const adWithHash = { ...ad, hash };

    if (!this.results.has(hash)) {
      this.results.set(hash, adWithHash);
    } else {
      // Merge: prefer new data, keep existing data as fallback
      const existing = this.results.get(hash)!;
      this.results.set(hash, {
        ...existing,
        ...adWithHash,
        assets: {
          ...existing.assets,
          ...adWithHash.assets,
        },
      });
    }
  }

  /**
   * Get all collected results
   */
  protected getResults(): T[] {
    return Array.from(this.results.values());
  }

  /**
   * Pick a random viewport size for browser fingerprinting
   */
  protected pickViewportSize(): { width: number; height: number } {
    const presets = [
      { width: 1280, height: 720 },
      { width: 1366, height: 768 },
      { width: 1440, height: 900 },
      { width: 1920, height: 1080 },
    ];

    return presets[Math.floor(Math.random() * presets.length)];
  }

  /**
   * Apply humanization to page (viewport, mouse movements, etc.)
   */
  protected async humanizePage(page: Page): Promise<void> {
    const viewport = this.pickViewportSize();
    await page.setViewportSize(viewport).catch(() => undefined);
  }
}
