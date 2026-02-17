import { describe, expect, it } from 'vitest';

import {
  normalizeCardData,
  normalizeImpressions,
} from '../src/scraper/normalizers';

describe('normalizers', () => {
  it('parses impression labels into numeric ranges', () => {
    const range = normalizeImpressions('1,000-2,500');
    expect(range?.min).toBe(1000);
    expect(range?.max).toBe(2500);
    expect(range?.label).toBe('1,000-2,500');
  });

  it('normalizes raw card data into TikTokAd', () => {
    const ad = normalizeCardData(
      {
        adId: 'abc',
        advertiserName: 'Acme',
        impressionsLabel: '100-200',
        regions: ['US', 'CA'],
        description: 'Sneakers',
        landingPageUrl: 'https://example.com',
      },
      { quickSearch: true, timezone: 'UTC' },
    );

    expect(ad.adId).toBe('abc');
    expect(ad.regions).toEqual(['US', 'CA']);
    expect(ad.impressions?.min).toBe(100);
    expect(ad.quickSearch).toBe(true);
    expect(ad.scrapedAt).toBeTruthy();
  });
});
