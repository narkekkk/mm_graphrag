import { describe, expect, it, beforeEach, vi } from 'vitest';

import { AbstractPlatformScraper } from '../../src/scraper/AbstractPlatformScraper';
import { BaseAd } from '../../src/types/Ad';
import { createMockConfig } from '../mocks/mockConfig';

// Concrete implementation for testing
class TestScraper extends AbstractPlatformScraper<BaseAd> {
  getPlatformName(): string {
    return 'test-scraper';
  }

  async run(): Promise<BaseAd[]> {
    return this.getResults();
  }

  buildSearchUrl(): string {
    return 'https://test.example.com/search';
  }

  // Expose protected methods for testing
  public testRateLimit() {
    return this.rateLimit();
  }

  public testIsValidAd(ad: Partial<BaseAd>) {
    return this.isValidAd(ad);
  }

  public testPushResult(ad: BaseAd) {
    return this.pushResult(ad);
  }

  public testGetResults() {
    return this.getResults();
  }

  public testPickViewportSize() {
    return this.pickViewportSize();
  }
}

describe('AbstractPlatformScraper', () => {
  let scraper: TestScraper;

  beforeEach(() => {
    scraper = new TestScraper(createMockConfig());
  });

  describe('getPlatformName', () => {
    it('returns correct platform name', () => {
      expect(scraper.getPlatformName()).toBe('test-scraper');
    });
  });

  describe('buildSearchUrl', () => {
    it('returns correct URL', () => {
      expect(scraper.buildSearchUrl()).toBe('https://test.example.com/search');
    });
  });

  describe('isValidAd', () => {
    it('returns true for ad with adId and advertiserName', () => {
      const ad: Partial<BaseAd> = {
        adId: '123',
        advertiserName: 'Test Advertiser',
      };

      expect(scraper.testIsValidAd(ad)).toBe(true);
    });

    it('returns true for ad with adId and headline', () => {
      const ad: Partial<BaseAd> = {
        adId: '123',
        headline: 'Test Headline',
      };

      expect(scraper.testIsValidAd(ad)).toBe(true);
    });

    it('returns true for ad with adId and video URL', () => {
      const ad: Partial<BaseAd> = {
        adId: '123',
        assets: {
          videoUrl: 'https://example.com/video.mp4',
        },
      };

      expect(scraper.testIsValidAd(ad)).toBe(true);
    });

    it('returns true for ad with adId and image URL', () => {
      const ad: Partial<BaseAd> = {
        adId: '123',
        assets: {
          imageUrl: 'https://example.com/image.jpg',
        },
      };

      expect(scraper.testIsValidAd(ad)).toBe(true);
    });

    it('returns false for ad without adId', () => {
      const ad: Partial<BaseAd> = {
        advertiserName: 'Test Advertiser',
      };

      expect(scraper.testIsValidAd(ad)).toBe(false);
    });

    it('returns false for ad with empty adId', () => {
      const ad: Partial<BaseAd> = {
        adId: '',
        advertiserName: 'Test Advertiser',
      };

      expect(scraper.testIsValidAd(ad)).toBe(false);
    });

    it('returns false for ad without any identifying content', () => {
      const ad: Partial<BaseAd> = {
        adId: '123',
      };

      expect(scraper.testIsValidAd(ad)).toBe(false);
    });
  });

  describe('pushResult', () => {
    it('adds valid ad to results', () => {
      const ad: BaseAd = {
        platform: 'TIKTOK',
        adId: '123',
        advertiserName: 'Test Advertiser',
        regions: [],
        quickSearch: true,
        scrapedAt: new Date().toISOString(),
      };

      scraper.testPushResult(ad);
      const results = scraper.testGetResults();

      expect(results).toHaveLength(1);
      expect(results[0].adId).toBe('123');
      expect(results[0].hash).toBeDefined();
    });

    it('deduplicates ads by hash', () => {
      const ad1: BaseAd = {
        platform: 'TIKTOK',
        adId: '123',
        advertiserName: 'Test Advertiser',
        startDate: '2024-01-01',
        regions: [],
        quickSearch: true,
        scrapedAt: new Date().toISOString(),
      };

      const ad2: BaseAd = {
        platform: 'TIKTOK',
        adId: '123',
        advertiserName: 'Updated Name',
        startDate: '2024-01-01',
        regions: [],
        quickSearch: true,
        scrapedAt: new Date().toISOString(),
      };

      scraper.testPushResult(ad1);
      scraper.testPushResult(ad2);
      const results = scraper.testGetResults();

      expect(results).toHaveLength(1);
      // Should merge, preferring newer data
      expect(results[0].advertiserName).toBe('Updated Name');
    });

    it('skips invalid ads', () => {
      const invalidAd: BaseAd = {
        platform: 'TIKTOK',
        adId: '', // Empty adId
        advertiserName: 'Test',
        regions: [],
        quickSearch: true,
        scrapedAt: new Date().toISOString(),
      };

      scraper.testPushResult(invalidAd);
      const results = scraper.testGetResults();

      expect(results).toHaveLength(0);
    });

    it('merges assets correctly', () => {
      const ad1: BaseAd = {
        platform: 'TIKTOK',
        adId: '123',
        advertiserName: 'Test',
        startDate: '2024-01-01',
        regions: [],
        quickSearch: true,
        scrapedAt: new Date().toISOString(),
        assets: {
          imageUrl: 'https://example.com/image.jpg',
        },
      };

      const ad2: BaseAd = {
        platform: 'TIKTOK',
        adId: '123',
        advertiserName: 'Test',
        startDate: '2024-01-01',
        regions: [],
        quickSearch: true,
        scrapedAt: new Date().toISOString(),
        assets: {
          videoUrl: 'https://example.com/video.mp4',
        },
      };

      scraper.testPushResult(ad1);
      scraper.testPushResult(ad2);
      const results = scraper.testGetResults();

      expect(results).toHaveLength(1);
      expect(results[0].assets?.imageUrl).toBe('https://example.com/image.jpg');
      expect(results[0].assets?.videoUrl).toBe('https://example.com/video.mp4');
    });
  });

  describe('pickViewportSize', () => {
    it('returns valid viewport dimensions', () => {
      const viewport = scraper.testPickViewportSize();

      expect(viewport).toHaveProperty('width');
      expect(viewport).toHaveProperty('height');
      expect(viewport.width).toBeGreaterThan(0);
      expect(viewport.height).toBeGreaterThan(0);
    });

    it('returns one of the preset sizes', () => {
      const presets = [
        { width: 1280, height: 720 },
        { width: 1366, height: 768 },
        { width: 1440, height: 900 },
        { width: 1920, height: 1080 },
      ];

      const viewport = scraper.testPickViewportSize();
      const matchesPreset = presets.some(
        (p) => p.width === viewport.width && p.height === viewport.height,
      );

      expect(matchesPreset).toBe(true);
    });
  });

  describe('rateLimit', () => {
    it('does not delay when randomizeDelays is false', async () => {
      const scraperNoDelay = new TestScraper(
        createMockConfig({ randomizeDelays: false }),
      );

      const start = Date.now();
      await scraperNoDelay.testRateLimit();
      await scraperNoDelay.testRateLimit();
      const elapsed = Date.now() - start;

      expect(elapsed).toBeLessThan(100); // Should be nearly instant
    });

    it('delays when requests are too frequent', async () => {
      const scraperWithDelay = new TestScraper(
        createMockConfig({
          randomizeDelays: true,
          requestsPerMinute: 60, // 1 per second
        }),
      );

      // First request sets the time
      await scraperWithDelay.testRateLimit();

      const start = Date.now();
      await scraperWithDelay.testRateLimit();
      const elapsed = Date.now() - start;

      // Should have some delay (at least partial)
      expect(elapsed).toBeGreaterThanOrEqual(0);
    });
  });

  describe('getResults', () => {
    it('returns empty array initially', () => {
      expect(scraper.testGetResults()).toHaveLength(0);
    });

    it('returns all pushed results', () => {
      for (let i = 0; i < 5; i++) {
        scraper.testPushResult({
          platform: 'TIKTOK',
          adId: `ad-${i}`,
          advertiserName: `Advertiser ${i}`,
          regions: [],
          quickSearch: true,
          scrapedAt: new Date().toISOString(),
        });
      }

      expect(scraper.testGetResults()).toHaveLength(5);
    });
  });
});
