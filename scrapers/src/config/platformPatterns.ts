/**
 * Platform-specific URL patterns and selectors configuration.
 * Centralized location for patterns that may change with platform updates.
 */

/**
 * TikTok Ads Library patterns
 */
export const TIKTOK_PATTERNS = {
  /** Base URL for TikTok Ads Library */
  baseUrl: 'https://library.tiktok.com/ads',

  /** URL patterns for API response interception */
  apiPatterns: [
    /\/api\/v\d+\/search/,
    /\/api\/v\d+\/creative/,
    /\/api\/v\d+\/ads/,
    /\/commercial\/.*\/query/,
    /\/creative_radar_api\//,
    /\/tiktok_ads_library\//,
    /\/ad_library\//,
  ] as RegExp[],

  /** Patterns for detecting CAPTCHA/verification challenges */
  captchaPatterns: [
    'text=Captcha',
    'text=verify you are human',
    'text=Verify your identity',
    'iframe[src*="captcha"]',
    '#captcha-container',
    '[class*="captcha"]',
    '[class*="Captcha"]',
  ] as string[],

  /** Selectors for ad card containers (in priority order) */
  cardSelectors: [
    '.ad_card_container',
    '[data-testid="ad-card"]',
    '[class*="AdCard"]',
    '.creative-item',
    '.ad-item',
    'article[role="article"]',
  ] as string[],

  /** Selectors for close/dismiss buttons */
  closeSelectors: [
    'button[aria-label="Close"]',
    '.close-icon',
    '[data-testid="modal-close"]',
    '.modal-close',
    '[class*="close-btn"]',
  ] as string[],

  /** Build detail page URL */
  detailUrl: (adId: string) =>
    `https://library.tiktok.com/ads/detail/?ad_id=${encodeURIComponent(adId)}`,
};

/**
 * Facebook Ads Library patterns
 */
export const FACEBOOK_PATTERNS = {
  /** Base URL for Facebook Ads Library */
  baseUrl: 'https://www.facebook.com/ads/library/',

  /** URL patterns for GraphQL API interception */
  graphqlPatterns: [
    '/api/graphql/',
    '/ajax/graphql/',
    '/ads/library/async/',
    '/ads_library/',
  ] as string[],

  /** GraphQL operation names to intercept */
  graphqlOperations: [
    'AdLibrarySearch',
    'AdLibraryMain',
    'AdLibraryPageAds',
    'AdLibraryAdDetails',
    'AdLibrarySearchAds',
  ] as string[],

  /** Cookie consent button selectors */
  consentSelectors: [
    'button:text-matches("Allow all cookies", "i")',
    'button:text-matches("Accept cookies", "i")',
    'button:text-matches("Accept all", "i")',
    '[data-cookiebanner="accept_button"]',
    '[data-testid="cookie-policy-manage-dialog-accept-button"]',
  ] as string[],

  /** Build detail page URL */
  detailUrl: (adId: string) => `https://www.facebook.com/ads/library/?id=${adId}`,
};

/**
 * Google Ads Transparency Center patterns
 */
export const GOOGLE_PATTERNS = {
  /** Base URL for Google Ads Transparency Center */
  baseUrl: 'https://adstransparency.google.com',

  /** URL patterns for API interception */
  apiPatterns: [
    '/v1/advertiser/',
    '/v1/creative/',
    '/v1/search/',
    '/_/AdsTransparencyService/',
    '/batchexecute',
  ] as string[],

  /** Selectors for search input */
  searchSelectors: [
    'input[type="text"]',
    'input[type="search"]',
    '[role="searchbox"]',
    '[role="combobox"]',
    '[aria-label*="Search"]',
    '[aria-label*="search"]',
    '[aria-label*="Find"]',
    '[placeholder*="Search"]',
    '[placeholder*="search"]',
    'input[aria-label*="advertiser"]',
    'input[aria-label*="Advertiser"]',
  ] as string[],

  /** Selectors for ad elements */
  adSelectors: [
    'a[href*="/creative/"]',
    'a[role="link"]',
    '[role="link"] a',
  ] as string[],

  /** Selectors for region/cancel dialog buttons */
  dialogSelectors: [
    'button:has-text("Cancel")',
    'button[aria-label*="Cancel"]',
    'button[aria-label*="Close"]',
    '[role="button"]:has-text("Cancel")',
  ] as string[],

  /** Build advertiser page URL */
  advertiserUrl: (advertiserId: string) =>
    `${GOOGLE_PATTERNS.baseUrl}/advertiser/${advertiserId}`,
};

/**
 * Check if a URL matches any of the provided patterns
 */
export function matchesPattern(url: string, patterns: (string | RegExp)[]): boolean {
  return patterns.some((pattern) => {
    if (pattern instanceof RegExp) {
      return pattern.test(url);
    }
    return url.includes(pattern);
  });
}
