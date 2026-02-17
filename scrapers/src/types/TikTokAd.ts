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

export interface TikTokAdStats {
  likes?: number;
  shares?: number;
  comments?: number;
  views?: number;
}

export interface TikTokAdAssets {
  videoUrl?: string;
  imageUrl?: string;
  thumbnailUrl?: string;
}

export interface TikTokAd {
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
  stats?: TikTokAdStats;
  assets?: TikTokAdAssets;
  quickSearch: boolean;
  scrapedAt: string;
  hash?: string;
  raw?: Record<string, unknown>;
}
