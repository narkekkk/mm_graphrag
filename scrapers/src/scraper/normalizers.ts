import { TikTokAd, ImpressionRange, TargetingBreakdown, AdAssets } from '../types/Ad';
import { nowIso, parseImpressionRange, toISO } from '../utils/time';

export interface RawCardData {
  adId: string;
  advertiserName?: string;
  advertiserId?: string;
  headline?: string;
  description?: string;
  callToAction?: string;
  profileImageUrl?: string;
  landingPageUrl?: string;
  pageUrl?: string;
  regions?: string[];
  countries?: string[];
  impressionsLabel?: string;
  startDate?: string;
  endDate?: string;
  lastSeen?: string;
  targeting?: TargetingBreakdown;
  stats?: Record<string, number>;
  assets?: {
    videoUrl?: string;
    imageUrl?: string;
    thumbnailUrl?: string;
  };
  raw?: Record<string, unknown>;
}

export const normalizeImpressions = (
  label?: string,
): ImpressionRange | undefined => {
  if (!label) return undefined;
  return parseImpressionRange(label);
};

/**
 * Validates and sanitizes a URL string
 */
export const sanitizeUrl = (url?: string): string | undefined => {
  if (!url || typeof url !== 'string') return undefined;
  
  const trimmed = url.trim();
  if (!trimmed) return undefined;
  
  // Must start with http:// or https://
  if (!trimmed.startsWith('http://') && !trimmed.startsWith('https://')) {
    return undefined;
  }
  
  // Filter out placeholder/invalid URLs
  const invalidPatterns = [
    'data:image',
    'placeholder',
    'blank.gif',
    'spacer.gif',
    'transparent.png',
    'undefined',
    'null',
  ];
  
  if (invalidPatterns.some(pattern => trimmed.toLowerCase().includes(pattern))) {
    return undefined;
  }
  
  return trimmed;
};

/**
 * Sanitizes and validates ad assets
 */
export const sanitizeAssets = (assets?: RawCardData['assets']): AdAssets | undefined => {
  if (!assets) return undefined;

  const sanitized: AdAssets = {};
  
  const videoUrl = sanitizeUrl(assets.videoUrl);
  const imageUrl = sanitizeUrl(assets.imageUrl);
  const thumbnailUrl = sanitizeUrl(assets.thumbnailUrl);
  
  if (videoUrl) sanitized.videoUrl = videoUrl;
  if (imageUrl) sanitized.imageUrl = imageUrl;
  if (thumbnailUrl) sanitized.thumbnailUrl = thumbnailUrl;
  
  // Return undefined if no valid assets
  return Object.keys(sanitized).length > 0 ? sanitized : undefined;
};

/**
 * Validates if a raw card has minimum required data
 */
export const isValidRawCard = (raw: Partial<RawCardData>): boolean => {
  // Must have adId
  if (!raw.adId || typeof raw.adId !== 'string' || raw.adId.trim().length === 0) {
    return false;
  }
  
  // Must have at least one of: advertiser, headline, or assets
  const hasAdvertiser = raw.advertiserName && raw.advertiserName.trim().length > 0;
  const hasHeadline = raw.headline && raw.headline.trim().length > 0;
  const hasDescription = raw.description && raw.description.trim().length > 0;
  const hasVideo = raw.assets?.videoUrl && sanitizeUrl(raw.assets.videoUrl);
  const hasImage = raw.assets?.imageUrl && sanitizeUrl(raw.assets.imageUrl);
  
  return !!(hasAdvertiser || hasHeadline || hasDescription || hasVideo || hasImage);
};

/**
 * Sanitizes string fields, removing empty strings and normalizing whitespace
 */
export const sanitizeString = (value?: string): string | undefined => {
  if (!value || typeof value !== 'string') return undefined;
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : undefined;
};

/**
 * Sanitizes an array of strings, filtering out empty values
 */
export const sanitizeStringArray = (arr?: string[]): string[] => {
  if (!arr || !Array.isArray(arr)) return [];
  return arr
    .filter(item => typeof item === 'string')
    .map(item => item.trim())
    .filter(item => item.length > 0);
};

/**
 * Normalizes raw card data into a TikTokAd
 */
export const normalizeCardData = (
  raw: RawCardData,
  opts: { quickSearch: boolean; timezone: string },
): TikTokAd => {
  const regions = sanitizeStringArray(raw.regions?.length ? raw.regions : raw.countries);
  const impressions = normalizeImpressions(raw.impressionsLabel);
  const assets = sanitizeAssets(raw.assets);

  return {
    platform: 'TIKTOK',
    adId: raw.adId.trim(),
    advertiserName: sanitizeString(raw.advertiserName) || 'Unknown advertiser',
    advertiserId: sanitizeString(raw.advertiserId),
    headline: sanitizeString(raw.headline) || sanitizeString(raw.description),
    description: sanitizeString(raw.description),
    callToAction: sanitizeString(raw.callToAction),
    profileImageUrl: sanitizeUrl(raw.profileImageUrl),
    landingPageUrl: sanitizeUrl(raw.landingPageUrl),
    pageUrl: sanitizeUrl(raw.pageUrl),
    regions,
    countries: sanitizeStringArray(raw.countries),
    impressions,
    startDate: toISO(raw.startDate, opts.timezone),
    endDate: toISO(raw.endDate, opts.timezone),
    lastSeen: toISO(raw.lastSeen, opts.timezone),
    targeting: raw.targeting,
    stats: raw.stats,
    assets,
    quickSearch: opts.quickSearch,
    scrapedAt: nowIso(),
    raw: raw.raw,
  };
};

/**
 * Merges two ad records, preferring non-null values from the newer record
 */
export const mergeAds = <T extends TikTokAd>(existing: T, update: Partial<T>): T => {
  const merged = { ...existing };
  
  // Merge simple fields (prefer update if truthy)
  const simpleFields: (keyof TikTokAd)[] = [
    'advertiserName', 'advertiserId', 'headline', 'description',
    'callToAction', 'profileImageUrl', 'landingPageUrl', 'pageUrl',
    'startDate', 'endDate', 'lastSeen',
  ];
  
  for (const field of simpleFields) {
    if (update[field] !== undefined && update[field] !== null && update[field] !== '') {
      (merged as any)[field] = update[field];
    }
  }
  
  // Merge arrays (combine unique values)
  if (update.regions && update.regions.length > 0) {
    merged.regions = [...new Set([...existing.regions, ...update.regions])];
  }
  if (update.countries && update.countries.length > 0) {
    merged.countries = [...new Set([...(existing.countries || []), ...update.countries])];
  }
  
  // Merge assets (prefer new videoUrl if present)
  if (update.assets) {
    merged.assets = {
      ...existing.assets,
      ...update.assets,
    };
    // Ensure we don't lose existing video URL if update doesn't have one
    if (existing.assets?.videoUrl && !update.assets.videoUrl) {
      merged.assets.videoUrl = existing.assets.videoUrl;
    }
  }
  
  // Merge targeting (combine arrays)
  if (update.targeting) {
    merged.targeting = {
      ...existing.targeting,
      ...update.targeting,
    };
  }
  
  // Merge stats (prefer newer values)
  if (update.stats) {
    merged.stats = {
      ...existing.stats,
      ...update.stats,
    };
  }
  
  // Keep quickSearch as false if detail page was visited
  if (existing.quickSearch === false || update.quickSearch === false) {
    merged.quickSearch = false;
  }
  
  // Update scrapedAt to latest
  merged.scrapedAt = nowIso();
  
  return merged;
};
