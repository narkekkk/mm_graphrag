import fs from 'fs';
import path from 'path';

import { describe, expect, it } from 'vitest';

import { normalizeCardData, RawCardData } from '../src/scraper/normalizers';

const fixturePath = path.join(__dirname, 'fixtures', 'search-card.html');
const htmlFixture = fs.readFileSync(fixturePath, 'utf8');

const parseFixtureCard = (html: string): RawCardData => {
  const attr = (name: string) =>
    html.match(new RegExp(`${name}="([^"]+)"`, 'i'))?.[1];
  const textFromClass = (className: string) =>
    html.match(new RegExp(`<[^>]*class="${className}"[^>]*>([^<]+)<`, 'i'))?.[1];

  return {
    adId: attr('data-creative-id') || '',
    advertiserName: attr('data-advertiser') || undefined,
    regions: (attr('data-region') || '')
      .split(',')
      .map((r) => r.trim())
      .filter(Boolean),
    headline: textFromClass('headline') || undefined,
    impressionsLabel: textFromClass('impressions') || undefined,
    landingPageUrl:
      html.match(/href="([^"]+)"/)?.[1] || undefined,
    assets: { thumbnailUrl: html.match(/src="([^"]+)"/)?.[1] },
  };
};

describe('fixture parsing', () => {
  it('converts search card fixture into normalized ad', () => {
    const raw = parseFixtureCard(htmlFixture);
    const ad = normalizeCardData(raw, { quickSearch: true, timezone: 'UTC' });

    expect(ad.adId).toBe('999');
    expect(ad.advertiserName).toBe('Acme Corp');
    expect(ad.impressions?.min).toBe(1000);
    expect(ad.regions).toEqual(['US', 'CA']);
    expect(ad.assets?.thumbnailUrl).toContain('thumb.jpg');
  });
});
