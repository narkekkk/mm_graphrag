import { describe, expect, it, beforeEach } from 'vitest';

import { FacebookAdsScraper } from '../../src/scraper/facebookAdsScraper';
import { createMockConfig } from '../mocks/mockConfig';

describe('FacebookAdsScraper', () => {
  let scraper: FacebookAdsScraper;

  beforeEach(() => {
    scraper = new FacebookAdsScraper(createMockConfig({ platform: 'facebook' }));
  });

  describe('getPlatformName', () => {
    it('returns correct platform name', () => {
      expect(scraper.getPlatformName()).toBe('facebook-scraper');
    });
  });

  describe('buildSearchUrl', () => {
    it('builds search URL with query', () => {
      const scraperWithQuery = new FacebookAdsScraper(
        createMockConfig({ query: 'shoes', country: 'US', platform: 'facebook' }),
      );
      const url = scraperWithQuery.buildSearchUrl();

      expect(url).toContain('facebook.com/ads/library');
      expect(url).toContain('q=shoes');
      expect(url).toContain('country=US');
    });

    it('builds search URL with Facebook Page ID', () => {
      const scraperWithPageId = new FacebookAdsScraper(
        createMockConfig({
          facebookPageId: '123456789',
          platform: 'facebook',
        }),
      );
      const url = scraperWithPageId.buildSearchUrl();

      expect(url).toContain('view_all_page_id=123456789');
      expect(url).toContain('search_type=page');
    });

    it('uses custom URL when query is a URL', () => {
      const customUrl = 'https://www.facebook.com/ads/library/?custom=params';
      const scraperWithUrl = new FacebookAdsScraper(
        createMockConfig({ query: customUrl, platform: 'facebook' }),
      );

      expect(scraperWithUrl.buildSearchUrl()).toBe(customUrl);
    });

    it('sets active_status to active', () => {
      const url = scraper.buildSearchUrl();

      expect(url).toContain('active_status=active');
    });

    it('handles "all" country correctly', () => {
      const scraperAllCountries = new FacebookAdsScraper(
        createMockConfig({ country: 'all', platform: 'facebook' }),
      );
      const url = scraperAllCountries.buildSearchUrl();

      expect(url).toContain('country=ALL');
    });
  });

  describe('mapNodeToAd', () => {
    const getMapNodeToAd = (s: FacebookAdsScraper) =>
      (s as any).mapNodeToAd.bind(s);

    it('maps basic Facebook ad node correctly', () => {
      const map = getMapNodeToAd(scraper);
      const node = {
        ad_archive_id: '123456789',
        page_name: 'Test Page',
        start_date: 1704067200, // Unix seconds
        end_date: 1704153600,
        snapshot: {
          title: 'Amazing Product',
          body: { text: 'Buy now!' },
          cta_text: 'Shop Now',
          link_url: 'https://example.com',
        },
        is_active: true,
      };

      const result = map(node);

      expect(result).not.toBeNull();
      expect(result?.adId).toBe('123456789');
      expect(result?.advertiserName).toBe('Test Page');
      expect(result?.headline).toBe('Amazing Product');
      expect(result?.description).toBe('Buy now!');
      expect(result?.callToAction).toBe('Shop Now');
      expect(result?.landingPageUrl).toBe('https://example.com');
      expect(result?.isActive).toBe(true);
      expect(result?.platform).toBe('FACEBOOK');
    });

    it('maps video assets correctly', () => {
      const map = getMapNodeToAd(scraper);
      const node = {
        ad_archive_id: '123',
        page_name: 'Test',
        snapshot: {
          videos: [
            {
              video_hd_url: 'https://example.com/video-hd.mp4',
              video_sd_url: 'https://example.com/video-sd.mp4',
              video_preview_image_url: 'https://example.com/preview.jpg',
            },
          ],
        },
      };

      const result = map(node);

      expect(result?.assets?.videoUrl).toBe('https://example.com/video-hd.mp4');
      expect(result?.assets?.thumbnailUrl).toBe('https://example.com/preview.jpg');
    });

    it('maps image assets correctly', () => {
      const map = getMapNodeToAd(scraper);
      const node = {
        ad_archive_id: '123',
        page_name: 'Test',
        snapshot: {
          images: [
            {
              original_image_url: 'https://example.com/original.jpg',
              resized_image_url: 'https://example.com/resized.jpg',
            },
          ],
        },
      };

      const result = map(node);

      expect(result?.assets?.imageUrl).toBe('https://example.com/original.jpg');
      expect(result?.assets?.thumbnailUrl).toBe('https://example.com/resized.jpg');
    });

    it('maps carousel cards correctly', () => {
      const map = getMapNodeToAd(scraper);
      const node = {
        ad_archive_id: '123',
        page_name: 'Test',
        snapshot: {
          cards: [
            {
              title: 'Card 1',
              video_hd_url: 'https://example.com/card-video.mp4',
              image_url: 'https://example.com/card-image.jpg',
            },
          ],
        },
      };

      const result = map(node);

      expect(result?.assets?.videoUrl).toBe('https://example.com/card-video.mp4');
      expect(result?.assets?.imageUrl).toBe('https://example.com/card-image.jpg');
    });

    it('maps impression bounds correctly', () => {
      const map = getMapNodeToAd(scraper);
      const node = {
        ad_archive_id: '123',
        page_name: 'Test',
        snapshot: {},
        impressions_lower_bound: 1000,
        impressions_upper_bound: 5000,
        spend_lower_bound: 100,
        spend_upper_bound: 500,
      };

      const result = map(node);

      expect(result?.impressionsLowerBound).toBe(1000);
      expect(result?.impressionsUpperBound).toBe(5000);
      expect(result?.spendLowerBound).toBe(100);
      expect(result?.spendUpperBound).toBe(500);
    });

    it('returns null for node without ad_archive_id', () => {
      const map = getMapNodeToAd(scraper);
      const node = {
        page_name: 'Test',
        snapshot: {},
      };

      expect(map(node)).toBeNull();
    });

    it('converts Unix timestamps to ISO dates', () => {
      const map = getMapNodeToAd(scraper);
      const node = {
        ad_archive_id: '123',
        page_name: 'Test',
        start_date: 1704067200, // Jan 1, 2024 00:00:00 UTC
        end_date: 1704153600, // Jan 2, 2024 00:00:00 UTC
        snapshot: {},
      };

      const result = map(node);

      expect(result?.startDate).toContain('2024-01-01');
      expect(result?.endDate).toContain('2024-01-02');
    });
  });

  describe('processGraphQLResponse', () => {
    const getProcessGraphQLResponse = (s: FacebookAdsScraper) =>
      (s as any).processGraphQLResponse.bind(s);

    it('processes ad_library_main response', () => {
      const process = getProcessGraphQLResponse(scraper);
      const response = {
        data: {
          ad_library_main: {
            search_results_connection: {
              edges: [
                {
                  node: {
                    collated_results: [
                      {
                        ad_archive_id: '111',
                        page_name: 'Test Page 1',
                        snapshot: {},
                      },
                      {
                        ad_archive_id: '222',
                        page_name: 'Test Page 2',
                        snapshot: {},
                      },
                    ],
                  },
                },
              ],
            },
          },
        },
      };

      // This modifies internal state
      process(response);

      // We can't easily check results without exposing more methods
      // This test mainly ensures no errors are thrown
    });

    it('handles empty response gracefully', () => {
      const process = getProcessGraphQLResponse(scraper);

      // These should not throw
      process({});
      process({ data: {} });
      process({ data: { ad_library_main: {} } });
      process({
        data: {
          ad_library_main: {
            search_results_connection: {
              edges: [],
            },
          },
        },
      });
    });
  });
});
