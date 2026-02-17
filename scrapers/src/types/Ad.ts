export type Platform = 'TIKTOK' | 'FACEBOOK' | 'GOOGLE';

export interface ImpressionRange {
  label: string;
  min?: number;
  max?: number;
}

export interface TargetingBreakdown {
  ages?: string[];
  genders?: string[];
  locations?: string[];
  interests?: string[];
  languages?: string[];
  devices?: string[];
}

export interface AdStats {
  likes?: number;
  shares?: number;
  comments?: number;
  views?: number;
}

export interface AdAssets {
  videoUrl?: string;
  videoHdUrl?: string;
  videoSdUrl?: string;
  imageUrl?: string;
  thumbnailUrl?: string;
}

export interface BaseAd {
  platform: Platform;
  adId: string;
  advertiserName: string;
  advertiserId?: string;
  headline?: string;
  description?: string;
  callToAction?: string;
  profileImageUrl?: string;
  landingPageUrl?: string;
  pageUrl?: string;
  regions: string[];
  countries?: string[];
  impressions?: ImpressionRange;
  startDate?: string;
  endDate?: string;
  lastSeen?: string;
  targeting?: TargetingBreakdown;
  stats?: AdStats;
  assets?: AdAssets;
  quickSearch: boolean;
  scrapedAt: string;
  hash?: string;
  raw?: Record<string, unknown>;
}

export interface TikTokAd extends BaseAd {
  platform: 'TIKTOK';
}

export interface FacebookAd extends BaseAd {
  platform: 'FACEBOOK';
  facebookPageId?: string;
  facebookPageName?: string;
  isActive?: boolean;
  impressionsLowerBound?: number;
  impressionsUpperBound?: number;
  spendLowerBound?: number;
  spendUpperBound?: number;
  publisherPlatforms?: string[];
  categories?: string[];
  displayFormat?: string;
  ctaType?: string;
}

export interface GoogleAd extends BaseAd {
  platform: 'GOOGLE';
  advertiserVerified?: boolean;
  advertiserLocation?: string;
  adFormat?: string; // text, image, video
  adType?: string; // search, display, video, shopping
  lastModified?: string;
  creativeId?: string;
}
