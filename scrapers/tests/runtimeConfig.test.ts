import { afterEach, beforeEach, describe, expect, it } from 'vitest';

import { buildRuntimeConfig } from '../src/config/runtimeConfig';

const originalEnv = { ...process.env };

describe('buildRuntimeConfig', () => {
  beforeEach(() => {
    Object.assign(process.env, originalEnv);
  });

  afterEach(() => {
    Object.keys(process.env).forEach((key) => {
      if (!(key in originalEnv)) {
        delete (process.env as Record<string, string | undefined>)[key];
      }
    });
  });

  it('parses cli arguments and toggles quick/full detail', () => {
    const config = buildRuntimeConfig([
      'node',
      'test',
      '--query',
      'shoes',
      '--max-pages',
      '2',
      '--ad-ids',
      '123',
      '456',
      '--full-details',
      '--output',
      'csv',
    ]);

    expect(config.query).toBe('shoes');
    expect(config.maxPages).toBe(2);
    expect(config.adIds).toEqual(['123', '456']);
    expect(config.quickSearch).toBe(false);
    expect(config.outputFormats).toEqual(['csv']);
  });

  it('falls back to environment defaults', () => {
    process.env.AD_IDS = 'abc,def';
    process.env.SCRAPER_HEADLESS = 'false';
    process.env.SCRAPER_QUICK_SEARCH = 'false';

    const config = buildRuntimeConfig(['node', 'test']);

    expect(config.adIds).toEqual(['abc', 'def']);
    expect(config.headless).toBe(false);
    expect(config.quickSearch).toBe(false);
  });
});
