import { RuntimeConfig } from '../../src/config/runtimeConfig';

/**
 * Creates a mock RuntimeConfig for testing
 */
export function createMockConfig(overrides: Partial<RuntimeConfig> = {}): RuntimeConfig {
  return {
    query: 'test query',
    advertiserName: undefined,
    adIds: [],
    country: 'US',
    startDate: undefined,
    endDate: undefined,
    timezone: 'UTC',
    quickSearch: true,
    maxPages: 5,
    headless: true,
    concurrency: 1,
    throttleMs: 100,
    proxyUrls: [],
    cookieFiles: [],
    userDataDir: undefined,
    outputFormats: ['json'],
    outputDir: 'output',
    persist: false,
    userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
    authCookies: {
      sessionId: undefined,
      msToken: undefined,
    },
    platform: 'tiktok',
    facebookPageId: undefined,
    googleAdvertiserId: undefined,
    minScrollDelay: 300,
    maxScrollDelay: 800,
    requestsPerMinute: 30,
    randomizeDelays: false,
    maxRetries: 3,
    adaptiveScrolling: true,
    maxConsecutiveNoAds: 5,
    requestTimeoutSecs: 300,
    enableVideoInterception: true,
    maxPagesPerBrowser: 10,
    ...overrides,
  };
}
