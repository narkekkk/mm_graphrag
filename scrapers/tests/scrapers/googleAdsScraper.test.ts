import { describe, expect, it, beforeEach } from 'vitest';

import { GoogleAdsScraper } from '../../src/scraper/googleAdsScraper';
import { createMockConfig } from '../mocks/mockConfig';

describe('GoogleAdsScraper', () => {
  let scraper: GoogleAdsScraper;

  beforeEach(() => {
    scraper = new GoogleAdsScraper(createMockConfig({ platform: 'google' }));
  });

  describe('getPlatformName', () => {
    it('returns correct platform name', () => {
      expect(scraper.getPlatformName()).toBe('google-scraper');
    });
  });

  describe('buildSearchUrl', () => {
    it('builds search URL with region', () => {
      const scraperWithRegion = new GoogleAdsScraper(
        createMockConfig({ country: 'US', platform: 'google' }),
      );
      const url = scraperWithRegion.buildSearchUrl();

      expect(url).toContain('adstransparency.google.com');
      expect(url).toContain('region=US');
    });

    it('builds advertiser page URL', () => {
      const scraperWithAdvertiser = new GoogleAdsScraper(
        createMockConfig({
          googleAdvertiserId: 'AR12345678901234567',
          platform: 'google',
        }),
      );
      const url = scraperWithAdvertiser.buildSearchUrl();

      expect(url).toContain('/advertiser/AR12345678901234567');
    });

    it('uses custom URL when query is a URL', () => {
      const customUrl = 'https://adstransparency.google.com/advertiser/AR123?custom=params';
      const scraperWithUrl = new GoogleAdsScraper(
        createMockConfig({ query: customUrl, platform: 'google' }),
      );

      expect(scraperWithUrl.buildSearchUrl()).toBe(customUrl);
    });

    it('uses "anywhere" for "all" country', () => {
      const scraperAllCountries = new GoogleAdsScraper(
        createMockConfig({ country: 'all', platform: 'google' }),
      );
      const url = scraperAllCountries.buildSearchUrl();

      expect(url).toContain('region=anywhere');
    });

    it('uses "anywhere" when country is undefined', () => {
      const scraperNoCountry = new GoogleAdsScraper(
        createMockConfig({ country: undefined, platform: 'google' }),
      );
      const url = scraperNoCountry.buildSearchUrl();

      expect(url).toContain('region=anywhere');
    });
  });

  describe('mapNodeToAd', () => {
    const getMapNodeToAd = (s: GoogleAdsScraper) =>
      (s as any).mapNodeToAd.bind(s);

    it('maps basic Google ad node correctly', () => {
      const map = getMapNodeToAd(scraper);
      const node = {
        id: 'CR123456789',
        advertiser_id: 'AR987654321',
        advertiser_name: 'Test Advertiser',
        advertiser_verified: true,
        advertiser_location: 'US',
        headline: 'Amazing Product',
        description: 'Buy now!',
        landing_page_url: 'https://example.com',
        first_shown: '2024-01-01',
        last_shown: '2024-01-15',
      };

      const result = map(node);

      expect(result).not.toBeNull();
      expect(result?.adId).toBe('CR123456789');
      expect(result?.advertiserId).toBe('AR987654321');
      expect(result?.advertiserName).toBe('Test Advertiser');
      expect(result?.advertiserVerified).toBe(true);
      expect(result?.advertiserLocation).toBe('US');
      expect(result?.headline).toBe('Amazing Product');
      expect(result?.description).toBe('Buy now!');
      expect(result?.landingPageUrl).toBe('https://example.com');
      expect(result?.platform).toBe('GOOGLE');
    });

    it('maps assets correctly', () => {
      const map = getMapNodeToAd(scraper);
      const node = {
        id: '123',
        advertiser_name: 'Test',
        image_url: 'https://example.com/image.jpg',
        video_url: 'https://example.com/video.mp4',
        thumbnail_url: 'https://example.com/thumb.jpg',
      };

      const result = map(node);

      expect(result?.assets?.imageUrl).toBe('https://example.com/image.jpg');
      expect(result?.assets?.videoUrl).toBe('https://example.com/video.mp4');
      expect(result?.assets?.thumbnailUrl).toBe('https://example.com/thumb.jpg');
    });

    it('uses image_url as thumbnail fallback', () => {
      const map = getMapNodeToAd(scraper);
      const node = {
        id: '123',
        advertiser_name: 'Test',
        image_url: 'https://example.com/image.jpg',
      };

      const result = map(node);

      expect(result?.assets?.thumbnailUrl).toBe('https://example.com/image.jpg');
    });

    it('maps ad format and type', () => {
      const map = getMapNodeToAd(scraper);
      const node = {
        id: '123',
        advertiser_name: 'Test',
        ad_format: 'video',
        ad_type: 'display',
      };

      const result = map(node);

      expect(result?.adFormat).toBe('video');
      expect(result?.adType).toBe('display');
    });

    it('maps regions correctly', () => {
      const map = getMapNodeToAd(scraper);

      // With regions array
      const nodeWithRegions = {
        id: '123',
        advertiser_name: 'Test',
        regions: ['US', 'CA', 'UK'],
      };
      expect(map(nodeWithRegions)?.regions).toEqual(['US', 'CA', 'UK']);

      // With single region
      const nodeWithRegion = {
        id: '456',
        advertiser_name: 'Test',
        region: 'DE',
      };
      expect(map(nodeWithRegion)?.regions).toEqual(['DE']);
    });

    it('returns null for node without ID', () => {
      const map = getMapNodeToAd(scraper);
      const node = {
        advertiser_name: 'Test',
      };

      expect(map(node)).toBeNull();
    });

    it('handles alternative ID field names', () => {
      const map = getMapNodeToAd(scraper);

      expect(map({ creative_id: 'CR111', advertiser_name: 'Test' })?.adId).toBe('CR111');
      expect(map({ advertiser_id: 'AR222', advertiser_name: 'Test' })?.adId).toBe('AR222');
    });

    it('generates correct page URL', () => {
      const map = getMapNodeToAd(scraper);
      const node = {
        id: '123',
        advertiser_id: 'AR456',
        advertiser_name: 'Test',
      };

      const result = map(node);

      expect(result?.pageUrl).toContain('adstransparency.google.com/advertiser/AR456');
    });
  });

  describe('extractAdsFromResponse', () => {
    const getExtractAdsFromResponse = (s: GoogleAdsScraper) =>
      (s as any).extractAdsFromResponse.bind(s);

    it('extracts ads from array response', () => {
      const extract = getExtractAdsFromResponse(scraper);
      const data = [
        { id: '1', advertiser_name: 'Test 1' },
        { id: '2', advertiser_name: 'Test 2' },
      ];

      const result = extract(data);

      expect(result).toHaveLength(2);
    });

    it('extracts ads from nested structure', () => {
      const extract = getExtractAdsFromResponse(scraper);
      const data = {
        ads: [
          { id: '1', advertiser_name: 'Test 1' },
          { id: '2', advertiser_name: 'Test 2' },
        ],
      };

      const result = extract(data);

      // extractAdsFromResponse also traverses into nested objects,
      // so it may find more results due to recursive search
      expect(result.length).toBeGreaterThanOrEqual(2);
      expect(result.some((ad: any) => ad.adId === '1')).toBe(true);
      expect(result.some((ad: any) => ad.adId === '2')).toBe(true);
    });

    it('handles deeply nested data', () => {
      const extract = getExtractAdsFromResponse(scraper);
      const data = {
        data: {
          results: [
            { id: '1', advertiser_name: 'Test 1' },
          ],
        },
      };

      const result = extract(data);

      expect(result.length).toBeGreaterThanOrEqual(1);
    });

    it('returns empty array for null/undefined', () => {
      const extract = getExtractAdsFromResponse(scraper);

      expect(extract(null)).toHaveLength(0);
      expect(extract(undefined)).toHaveLength(0);
    });
  });

  describe('processApiResponse', () => {
    const getProcessApiResponse = (s: GoogleAdsScraper) =>
      (s as any).processApiResponse.bind(s);

    it('handles Google special response format', () => {
      const process = getProcessApiResponse(scraper);
      // Google often prefixes responses with )]}' 
      const text = `)]}'\n[{"id": "123", "advertiser_name": "Test"}]`;

      // This modifies internal state
      process(text, 'https://example.com/api');

      // Test mainly ensures no errors are thrown
    });

    it('handles standard JSON response', () => {
      const process = getProcessApiResponse(scraper);
      const text = JSON.stringify({
        ads: [{ id: '123', advertiser_name: 'Test' }],
      });

      process(text, 'https://example.com/api');
    });

    it('handles malformed JSON gracefully', () => {
      const process = getProcessApiResponse(scraper);
      const text = 'not valid json';

      // Should not throw
      process(text, 'https://example.com/api');
    });
  });
});
