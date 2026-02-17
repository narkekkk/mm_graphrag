import { Command } from 'commander';
import dotenv from 'dotenv';
import { z } from 'zod';

import { inputSchema, InputParams } from './inputSchema';

dotenv.config();

const authCookiesSchema = z.object({
  sessionId: z.string().optional(),
  msToken: z.string().optional(),
});

const runtimeSchema = inputSchema.extend({
  headless: z.boolean().default(true),
  concurrency: z.number().int().min(1).max(20).default(5),
  throttleMs: z.number().int().min(0).max(5000).default(200),
  proxyUrls: z.array(z.string()).default([]),
  cookieFiles: z.array(z.string()).default([]),
  userDataDir: z.string().optional(),
  outputFormats: z.array(z.enum(['json', 'csv'])).default(['json']),
  outputDir: z.string().default('output'),
  persist: z.boolean().default(true),
  userAgent: z.string().optional(),
  authCookies: authCookiesSchema,
  platform: z.enum(['tiktok', 'facebook', 'google']).default('tiktok'),
  facebookPageId: z.string().optional(),
  googleAdvertiserId: z.string().optional(),
  minScrollDelay: z.number().int().min(0).default(300),
  maxScrollDelay: z.number().int().min(0).default(800),
  // New performance & reliability options
  requestsPerMinute: z.number().int().min(1).max(120).default(30),
  randomizeDelays: z.boolean().default(true),
  maxRetries: z.number().int().min(0).max(10).default(3),
  adaptiveScrolling: z.boolean().default(true),
  maxConsecutiveNoAds: z.number().int().min(1).max(50).default(10),
  requestTimeoutSecs: z.number().int().min(30).max(600).default(300),
  enableVideoInterception: z.boolean().default(true),
  maxPagesPerBrowser: z.number().int().min(1).max(50).default(10),
});

export type RuntimeConfig = z.infer<typeof runtimeSchema>;

const parseBoolean = (value: unknown, fallback: boolean) => {
  if (value === undefined) return fallback;
  if (typeof value === 'boolean') return value;

  const normalized = String(value).toLowerCase();
  return normalized === 'true' || normalized === '1' || normalized === 'yes';
};

const parseList = (value?: string | string[]) => {
  if (!value) return [];
  const raw = Array.isArray(value) ? value : [value];
  return raw
    .flatMap((v) => v.split(','))
    .map((v) => v.trim())
    .filter(Boolean);
};

const program = new Command()
  .name('ads-scraper')
  .description('Scrape ads from TikTok, Facebook, and Google Ads Transparency Center with Playwright + Crawlee')
  .option('-q, --query <query>', 'Search query for ads')
  .option('-a, --advertiser <name>', 'Filter by advertiser name')
  .option('--ad-ids <ids...>', 'Specific ad ids to fetch directly')
  .option('-c, --country <iso>', 'ISO country code filter')
  .option('--start-date <iso>', 'Start date filter (ISO)')
  .option('--end-date <iso>', 'End date filter (ISO)')
  .option('--timezone <tz>', 'Timezone for date parsing')
  .option('--max-pages <n>', 'Max result pages to crawl', Number)
  .option('--full-details', 'Disable quick search and open each ad card')
  .option('--quick-search', 'Enable search-only mode (default)')
  .option('--concurrency <n>', 'Concurrent pages for Crawlee', Number)
  .option('--proxy <url...>', 'Proxy URL(s) to rotate')
  .option('--throttle <ms>', 'Delay between pagination steps', Number)
  .option('--headless', 'Force headless mode')
  .option('--headed', 'Run browser headed for debugging')
  .option('--output <formats>', 'Comma separated output formats: json,csv')
  .option('--cookie-file <paths...>', 'Path(s) to JSON cookies for TikTok (Playwright export format)')
  .option('--user-data-dir <path>', 'Chrome/Chromium user data dir to reuse a profile')
  .option('--output-dir <path>', 'Directory for JSON/CSV exports')
  .option('--no-persist', 'Skip database persistence')
  .option('--user-agent <ua>', 'Override default user agent')
  .option('--platform <platform>', 'Platform to scrape: tiktok, facebook, or google', 'tiktok')
  .option('--facebook-page-id <id>', 'Facebook Page ID to scrape ads from')
  .option('--google-advertiser-id <id>', 'Google Advertiser ID to scrape ads from')
  .option('--requests-per-minute <n>', 'Max requests per minute for rate limiting', Number)
  .option('--no-randomize-delays', 'Disable randomized delays between requests')
  .option('--max-retries <n>', 'Maximum retries for failed requests', Number)
  .option('--no-adaptive-scrolling', 'Disable adaptive scrolling (use fixed delays)')
  .option('--request-timeout <secs>', 'Request handler timeout in seconds', Number)
  .option('--enable-video-interception', 'Enable network interception for video URLs');

export const buildRuntimeConfig = (argv = process.argv): RuntimeConfig => {
  const opts = program.parse(argv).opts<{
    query?: string;
    advertiser?: string;
    adIds?: string[];
    country?: string;
    startDate?: string;
    endDate?: string;
    timezone?: string;
    maxPages?: number;
    fullDetails?: boolean;
    quickSearch?: boolean;
    concurrency?: number;
    proxy?: string[];
    throttle?: number;
    headless?: boolean;
    headed?: boolean;
    output?: string;
    outputDir?: string;
    persist?: boolean;
    userAgent?: string;
    platform?: string;
    facebookPageId?: string;
    googleAdvertiserId?: string;
    cookieFile?: string[];
    userDataDir?: string;
    requestsPerMinute?: number;
    randomizeDelays?: boolean;
    maxRetries?: number;
    adaptiveScrolling?: boolean;
    requestTimeout?: number;
    enableVideoInterception?: boolean;
  }>();

  const envInput: Partial<InputParams> = {
    query: process.env.QUERY,
    advertiserName: process.env.ADVERTISER_NAME,
    adIds: parseList(process.env.AD_IDS),
    country: process.env.COUNTRY,
    startDate: process.env.START_DATE,
    endDate: process.env.END_DATE,
    timezone: process.env.TZ || process.env.TIMEZONE,
    quickSearch: parseBoolean(process.env.SCRAPER_QUICK_SEARCH, true),
    maxPages: process.env.SCRAPER_MAX_PAGES
      ? Number(process.env.SCRAPER_MAX_PAGES)
      : undefined,
  };

  const mergedInput: InputParams = inputSchema.parse({
    ...envInput,
    query: opts.query ?? envInput.query,
    advertiserName: opts.advertiser ?? envInput.advertiserName,
    adIds: opts.adIds ? parseList(opts.adIds) : envInput.adIds,
    country: opts.country ?? envInput.country,
    startDate: opts.startDate ?? envInput.startDate,
    endDate: opts.endDate ?? envInput.endDate,
    timezone: opts.timezone ?? envInput.timezone,
    quickSearch:
      opts.fullDetails === true
        ? false
        : opts.quickSearch ?? envInput.quickSearch,
    maxPages: opts.maxPages ?? envInput.maxPages,
  });

  const envHeadless = parseBoolean(process.env.SCRAPER_HEADLESS, true);
  const headless =
    typeof opts.headless === 'boolean'
      ? opts.headless
      : opts.headed === true
        ? false
        : envHeadless;

  const proxyUrls = opts.proxy
    ? parseList(opts.proxy)
    : parseList(process.env.TIKTOK_PROXY_URL || process.env.SCRAPER_PROXIES);

  const cookieFiles = opts.cookieFile
    ? parseList(opts.cookieFile)
    : parseList(process.env.TIKTOK_COOKIE_FILES);

  const parsedOutputs = opts.output
    ? parseList(opts.output.toLowerCase())
    : parseList(process.env.SCRAPER_OUTPUTS || 'json');
  const outputFormats =
    parsedOutputs.length > 0 ? parsedOutputs : ['json'];

  const runtime = runtimeSchema.parse({
    ...mergedInput,
    headless,
    concurrency:
      opts.concurrency ??
      (process.env.SCRAPER_CONCURRENCY
        ? Number(process.env.SCRAPER_CONCURRENCY)
        : undefined),
    throttleMs:
      opts.throttle ??
      (process.env.SCRAPER_THROTTLE_MS
        ? Number(process.env.SCRAPER_THROTTLE_MS)
        : undefined),
    proxyUrls,
    cookieFiles,
    userDataDir: opts.userDataDir ?? process.env.TIKTOK_USER_DATA_DIR,
    outputFormats,
    outputDir: opts.outputDir ?? process.env.OUTPUT_DIR ?? 'output',
    persist: opts.persist ?? parseBoolean(process.env.SCRAPER_PERSIST, true),
    userAgent: opts.userAgent ?? process.env.SCRAPER_USER_AGENT,
    authCookies: {
      sessionId: process.env.TIKTOK_SESSION_ID,
      msToken: process.env.TIKTOK_MS_TOKEN,
    },
    platform: (opts.platform || process.env.PLATFORM || 'tiktok') as 'tiktok' | 'facebook' | 'google',
    facebookPageId: opts.facebookPageId ?? process.env.FACEBOOK_PAGE_ID,
    googleAdvertiserId: opts.googleAdvertiserId ?? process.env.GOOGLE_ADVERTISER_ID,
    minScrollDelay: process.env.SCRAPER_MIN_SCROLL_DELAY
      ? Number(process.env.SCRAPER_MIN_SCROLL_DELAY)
      : 300,
    maxScrollDelay: process.env.SCRAPER_MAX_SCROLL_DELAY
      ? Number(process.env.SCRAPER_MAX_SCROLL_DELAY)
      : 800,
    // New performance options
    requestsPerMinute:
      opts.requestsPerMinute ??
      (process.env.SCRAPER_REQUESTS_PER_MINUTE
        ? Number(process.env.SCRAPER_REQUESTS_PER_MINUTE)
        : 30),
    randomizeDelays: opts.randomizeDelays ?? parseBoolean(process.env.SCRAPER_RANDOMIZE_DELAYS, true),
    maxRetries:
      opts.maxRetries ??
      (process.env.SCRAPER_MAX_RETRIES
        ? Number(process.env.SCRAPER_MAX_RETRIES)
        : 3),
    adaptiveScrolling: opts.adaptiveScrolling ?? parseBoolean(process.env.SCRAPER_ADAPTIVE_SCROLLING, true),
    maxConsecutiveNoAds: process.env.SCRAPER_MAX_CONSECUTIVE_NO_ADS
      ? Number(process.env.SCRAPER_MAX_CONSECUTIVE_NO_ADS)
      : 5,
    requestTimeoutSecs:
      opts.requestTimeout ??
      (process.env.SCRAPER_REQUEST_TIMEOUT_SECS
        ? Number(process.env.SCRAPER_REQUEST_TIMEOUT_SECS)
        : 300),
    enableVideoInterception: opts.enableVideoInterception ?? parseBoolean(process.env.SCRAPER_ENABLE_VIDEO_INTERCEPTION, true),
    maxPagesPerBrowser: process.env.SCRAPER_MAX_PAGES_PER_BROWSER
      ? Number(process.env.SCRAPER_MAX_PAGES_PER_BROWSER)
      : 10,
  });

  return runtime;
};
