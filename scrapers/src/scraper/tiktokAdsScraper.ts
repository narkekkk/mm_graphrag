import fs from 'fs';
import fsPromises from 'fs/promises';
import path from 'path';

import { PlaywrightCrawler, ProxyConfiguration, RequestQueue } from 'crawlee';
import { BrowserContext, Cookie, Page, Response } from 'playwright';
import { chromium as stealthChromium } from 'playwright-extra';
import StealthPlugin from 'puppeteer-extra-plugin-stealth';

import { matchesPattern, TIKTOK_PATTERNS } from '../config/platformPatterns';
import { RuntimeConfig } from '../config/runtimeConfig';
import { TikTokAd } from '../types/Ad';
import { applyStealthScripts } from '../utils/stealth';

import { AbstractPlatformScraper } from './AbstractPlatformScraper';
import { normalizeCardData, RawCardData } from './normalizers';

const chromium = stealthChromium;
chromium.use(StealthPlugin());

const EXTRACT_DETAIL_SCRIPT = `
(() => {
  function getText(selector) {
    const el = document.querySelector(selector);
    return el && el.innerText ? el.innerText.trim() : undefined;
  }
  
  function getAllText(selector) {
    const elements = document.querySelectorAll(selector);
    const results = [];
    for (let i = 0; i < elements.length; i++) {
      const text = elements[i].innerText;
      if (text) {
        results.push(text.trim());
      }
    }
    return results;
  }
  
  function parseNumber(selector) {
    const el = document.querySelector(selector);
    if (!el || !el.innerText) return undefined;
    const text = el.innerText.replace(/[, ]/g, '');
    const num = parseInt(text, 10);
    return isFinite(num) ? num : undefined;
  }

  const urlParams = new URLSearchParams(window.location.search);

  const regionText =
    getText('[data-region]') ||
    getText('.region') ||
    getText('[data-testid="region"]') ||
    '';
  const regions = [];
  if (regionText) {
    const parts = regionText.split(/[,·]/);
    for (let i = 0; i < parts.length; i++) {
      const trimmed = parts[i].trim();
      if (trimmed) {
        regions.push(trimmed);
      }
    }
  }

  return {
    adId:
      urlParams.get('ad_id') ||
      urlParams.get('creativeId') ||
      document.querySelector('[data-creative-id]')?.getAttribute('data-creative-id') ||
      undefined,
    advertiserName:
      getText('[data-advertiser]') ||
      getText('.advertiser') ||
      getText('[data-testid="advertiser-name"]') ||
      getText('.ad_info_text') ||
      undefined,
    headline:
      getText('[data-headline]') ||
      getText('.headline') ||
      getText('[data-testid="card-caption"]') ||
      undefined,
    description:
      getText('[data-description]') ||
      getText('.description') ||
      undefined,
    callToAction:
      getText('[data-cta]') || getText('.cta') || undefined,
    landingPageUrl:
      document.querySelector('a[target="_blank"]')?.href?.trim() || undefined,
    regions,
    countries: regions,
    impressionsLabel:
      getText('[data-stat-type="impressions"]') ||
      getText('[data-impressions]') ||
      undefined,
    startDate:
      getText('[data-testid="start-date"]') ||
      getText('[data-start-date]') ||
      undefined,
    endDate:
      getText('[data-testid="end-date"]') ||
      getText('[data-end-date]') ||
      undefined,
    targeting: {
      locations: getAllText('[data-targeting-region]'),
      genders: getAllText('[data-targeting-gender]'),
      ages: getAllText('[data-targeting-age]'),
      interests: getAllText('[data-targeting-interest]'),
      languages: getAllText('[data-targeting-language]'),
    },
    stats: {
      likes: parseNumber('[data-stat-type="like"]'),
      shares: parseNumber('[data-stat-type="share"]'),
      comments: parseNumber('[data-stat-type="comment"]'),
      views: parseNumber('[data-stat-type="view"]'),
    },
    assets: {
      videoUrl: (() => {
        // Method 1: Video element with src attribute
        const video = document.querySelector('video');
        if (video && video.src && video.src.startsWith('http')) {
          return video.src;
        }
        
        // Method 2: Source element inside video
        const source = document.querySelector('video source');
        if (source && source.src && source.src.startsWith('http')) {
          return source.src;
        }
        
        // Method 3: Multiple source elements
        const sources = document.querySelectorAll('video source');
        for (let i = 0; i < sources.length; i++) {
          const src = sources[i].src;
          if (src && src.startsWith('http')) {
            return src;
          }
        }
        
        // Method 4: Data attribute
        const videoData = document.querySelector('[data-video-url]');
        if (videoData) {
          const url = videoData.getAttribute('data-video-url');
          if (url && url.startsWith('http')) return url;
        }
        
        // Method 5: Background video style
        const bgVideo = document.querySelector('[style*="video"]');
        if (bgVideo) {
          const style = bgVideo.getAttribute('style') || '';
          const urlMatch = style.match(/url\\(['"]?(https?[^'"\\)]+)['"]?\\)/);
          if (urlMatch) return urlMatch[1];
        }
        
        return undefined;
      })(),
      imageUrl: (() => {
        const imgs = document.querySelectorAll('img');
        for (let i = 0; i < imgs.length; i++) {
          const img = imgs[i];
          const src = img.src || '';
          if (src.startsWith('http') && !src.includes('data:image/svg') && !src.includes('placeholder')) {
            return src.trim();
          }
        }
        return undefined;
      })(),
      thumbnailUrl: (() => {
        // Try video poster first
        const video = document.querySelector('video');
        if (video && video.poster && video.poster.startsWith('http')) {
          return video.poster;
        }
        
        const imgs = document.querySelectorAll('img');
        for (let i = 0; i < imgs.length; i++) {
          const img = imgs[i];
          const src = img.src || '';
          if (src.startsWith('http') && !src.includes('data:image/svg')) {
            return src.trim();
          }
        }
        return undefined;
      })(),
    },
    pageUrl: window.location.href,
    raw: {},
  };
})()`;

interface SearchRequestMeta {
  label: 'SEARCH';
  page: number;
}

interface DetailRequestMeta {
  label: 'DETAIL';
  adId: string;
  fallback?: RawCardData;
}

type RequestMeta = SearchRequestMeta | DetailRequestMeta;

export class TikTokAdsScraper extends AbstractPlatformScraper<TikTokAd> {
  private collectedAdIds = new Set<string>();
  private preparedContexts = new WeakSet<BrowserContext>();
  private cookiePool: Cookie[][] = [];
  private cookiePoolLoaded = false;
  private currentCookieIndex = 0;
  private warmupComplete = false;
  private interceptedVideoUrls = new Map<string, string>();
  private downloadedVideos = new Map<string, string>(); // adId -> local file path

  constructor(config: RuntimeConfig) {
    super(config);
  }

  getPlatformName(): string {
    return 'tiktok-scraper';
  }

  /**
   * Download a video from URL and save to local file
   * Returns the local file path if successful, undefined otherwise
   */
  async downloadVideo(videoUrl: string, adId: string, outputDir: string): Promise<string | undefined> {
    if (!videoUrl) return undefined;

    const videosDir = path.join(outputDir, 'videos');
    await fsPromises.mkdir(videosDir, { recursive: true });

    const filename = `${adId}.mp4`;
    const filepath = path.join(videosDir, filename);

    // Skip if already downloaded
    try {
      await fsPromises.access(filepath);
      this.logger.debug({ adId, filepath }, 'Video already downloaded');
      return filepath;
    } catch {
      // File doesn't exist, continue
    }

    try {
      const response = await fetch(videoUrl, {
        headers: {
          'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
          'Referer': 'https://library.tiktok.com/',
          'Accept': 'video/webm,video/ogg,video/*;q=0.9,application/ogg;q=0.7,audio/*;q=0.6,*/*;q=0.5',
        },
        signal: AbortSignal.timeout(30000),
        redirect: 'follow',
      });

      if (!response.ok) {
        this.logger.warn({ adId, status: response.status }, 'Video download failed');
        return undefined;
      }

      const contentType = response.headers.get('content-type') || '';
      if (!contentType.includes('video') && !contentType.includes('octet-stream')) {
        this.logger.warn({ adId, contentType }, 'Unexpected content type');
        return undefined;
      }

      const buffer = Buffer.from(await response.arrayBuffer());

      if (buffer.length < 1000) {
        this.logger.warn({ adId, size: buffer.length }, 'Downloaded file too small');
        return undefined;
      }

      await fsPromises.writeFile(filepath, buffer);
      this.downloadedVideos.set(adId, filepath);

      this.logger.info(
        { adId, filepath, size: `${(buffer.length / 1024 / 1024).toFixed(2)}MB` },
        'Video downloaded',
      );

      return filepath;
    } catch (error) {
      const err = error as Error;
      this.logger.error({ adId, error: err.message }, 'Video download error');
      return undefined;
    }
  }

  /**
   * Get downloaded videos map (adId -> filepath)
   */
  getDownloadedVideos(): Map<string, string> {
    return this.downloadedVideos;
  }

  async run(): Promise<TikTokAd[]> {
    await this.loadCookieFiles();

    const queue = await RequestQueue.open();

    if (this.config.adIds.length > 0) {
      for (const adId of this.config.adIds) {
        await queue.addRequest({
          url: TIKTOK_PATTERNS.detailUrl(adId),
          userData: { label: 'DETAIL', adId } satisfies DetailRequestMeta,
        });
      }
    } else {
      await queue.addRequest({
        url: this.buildSearchUrl(),
        userData: { label: 'SEARCH', page: 1 } satisfies SearchRequestMeta,
      });
    }

    const proxyConfiguration =
      this.config.proxyUrls.length > 0
        ? new ProxyConfiguration({ proxyUrls: this.config.proxyUrls })
        : undefined;

    // Higher concurrency for detail-only scraping
    const concurrency = this.config.adIds.length > 0
      ? Math.min(this.config.concurrency * 2, 10)
      : this.config.concurrency;

    const crawler = new PlaywrightCrawler({
      requestQueue: queue,
      maxConcurrency: concurrency,
      maxRequestRetries: this.config.maxRetries,
      proxyConfiguration,
      browserPoolOptions: {
        useFingerprints: true,
        maxOpenPagesPerBrowser: this.config.maxPagesPerBrowser,
        retireBrowserAfterPageCount: this.config.maxPagesPerBrowser * 2,
      },
      preNavigationHooks: [
        async ({ page }) => {
          await applyStealthScripts(page, this.buildStealthOptions());
          await this.prepareTikTokContext(page.context(), page);
        },
      ],
      launchContext: {
        launcher: chromium,
        useIncognitoPages: !this.config.userDataDir,
        userDataDir: this.config.userDataDir,
        launchOptions: {
          headless: this.config.headless,
          args: [
            '--disable-blink-features=AutomationControlled',
            '--disable-features=IsolateOrigins,site-per-process',
          ],
        },
      },
      requestHandler: async ({ request, page, log }) => {
        const meta = request.userData as RequestMeta;

        // Apply rate limiting
        await this.rateLimit();

        if (meta.label === 'SEARCH') {
          await this.handleSearchPage(page, queue);
        } else {
          await this.handleDetailPage(page, meta);
        }

        await page.waitForTimeout(this.config.throttleMs);
        log.debug(`Finished ${request.url}`);
      },
      failedRequestHandler: async ({ request, log, crawler: c }) => {
        const meta = request.userData as RequestMeta;
        
        this.logger.error(
          { 
            url: request.url, 
            attempts: request.retryCount,
            label: meta.label,
            error: request.errorMessages?.slice(-1)[0],
          },
          'Request failed after retries',
        );

        // For SEARCH pages, try with different identity
        if (meta.label === 'SEARCH' && request.retryCount < this.config.maxRetries) {
          this.rotateIdentity();
          
          // Exponential backoff
          const backoffMs = Math.pow(2, request.retryCount) * 1000;
          this.logger.info({ backoffMs }, 'Retrying with backoff');
          
          await new Promise(resolve => setTimeout(resolve, backoffMs));
          
          await c.addRequests([{
            url: request.url,
            userData: meta,
            uniqueKey: `${request.url}-retry-${Date.now()}`,
          }]);
        }
      },
      requestHandlerTimeoutSecs: this.config.requestTimeoutSecs,
    });

    await crawler.run();
    return this.getResults();
  }


  buildSearchUrl(): string {
    if (this.config.query && (this.config.query.startsWith('http://') || this.config.query.startsWith('https://'))) {
      this.logger.info({ customUrl: this.config.query }, 'Using custom search URL');
      return this.config.query;
    }

    const params = new URLSearchParams();

    const region = this.config.country || 'all';
    params.set('region', region);

    const now = Date.now();
    const thirtyDaysAgo = now - (30 * 24 * 60 * 60 * 1000);

    const startTime = this.config.startDate
      ? new Date(this.config.startDate).getTime()
      : thirtyDaysAgo;
    const endTime = this.config.endDate
      ? new Date(this.config.endDate).getTime()
      : now;

    params.set('start_time', String(startTime));
    params.set('end_time', String(endTime));

    if (this.config.advertiserName) {
      params.set('adv_name', this.config.advertiserName);
      params.set('query_type', '2');

      if (this.config.query && this.config.query.includes('adv_biz_ids:')) {
        const match = this.config.query.match(/adv_biz_ids:(\d+)/);
        if (match) {
          params.set('adv_biz_ids', match[1]);
        }
      }
    } else if (this.config.query) {
      params.set('keyword', this.config.query);
      params.set('query_type', '1');
    } else {
      params.set('query_type', '1');
    }

    params.set('sort_type', 'last_shown_date,desc');

    return `${TIKTOK_PATTERNS.baseUrl}?${params.toString()}`;
  }

  private buildStealthOptions() {
    return {
      userAgent: this.config.userAgent,
      platform: this.config.userAgent?.includes('Mac') ? 'MacIntel' : 'Win32',
      hardwareConcurrency: 8,
      deviceMemory: 8,
      maxTouchPoints: 0,
    } as const;
  }

  private async loadCookieFiles() {
    if (this.cookiePoolLoaded) return;

    for (const file of this.config.cookieFiles) {
      const resolved = path.resolve(file);
      if (!fs.existsSync(resolved)) {
        this.logger.warn({ file: resolved }, 'Cookie file not found, skipping');
        continue;
      }

      try {
        const raw = JSON.parse(fs.readFileSync(resolved, 'utf8'));
        const cookies: Cookie[] = Array.isArray(raw)
          ? raw
          : Array.isArray(raw.cookies)
            ? raw.cookies
            : [];

        const normalized = cookies
          .filter((c) => c.domain?.includes('tiktok'))
          .map((c) => ({
            ...c,
            path: c.path || '/',
            secure: typeof c.secure === 'boolean' ? c.secure : true,
            httpOnly: typeof c.httpOnly === 'boolean' ? c.httpOnly : false,
          }));

        if (normalized.length > 0) {
          this.cookiePool.push(normalized);
          this.logger.info(
            { file: resolved, count: normalized.length },
            'Loaded TikTok cookies from file',
          );
        }
      } catch (error) {
        const err = error as Error;
        this.logger.warn({ file: resolved, error: err.message }, 'Failed to parse cookie file');
      }
    }

    this.cookiePoolLoaded = true;
  }

  private getCurrentCookieSet(): Cookie[] {
    if (this.cookiePool.length === 0) return [];
    return this.cookiePool[this.currentCookieIndex % this.cookiePool.length];
  }

  private rotateIdentity() {
    if (this.cookiePool.length === 0) {
      this.logger.info('No cookie pool to rotate, keeping current identity');
      return;
    }
    this.currentCookieIndex = (this.currentCookieIndex + 1) % this.cookiePool.length;
    this.logger.info({ index: this.currentCookieIndex }, 'Rotated to next cookie identity');
  }

  private async prepareTikTokContext(
    context: BrowserContext,
    page: Page,
    opts: { force?: boolean } = {},
  ) {
    if (this.preparedContexts.has(context) && !opts.force) {
      return;
    }

    if (opts.force) {
      this.preparedContexts.delete(context);
    }

    await this.ensureAuthCookies(context);
    await this.warmUpCookies(context, page);
    await this.humanizePage(page);

    this.preparedContexts.add(context);
  }

  private async ensureAuthCookies(context: BrowserContext) {
    const userAgent = this.config.userAgent || 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36';
    await context.setExtraHTTPHeaders({
      'User-Agent': userAgent,
    });

    const existing = await context.cookies('https://www.tiktok.com');
    const existingNames = new Set(existing.map((cookie) => cookie.name.toLowerCase()));
    const cookies: Cookie[] = [];

    for (const cookie of this.getCurrentCookieSet()) {
      if (!existingNames.has(cookie.name.toLowerCase())) {
        cookies.push(cookie);
      }
    }

    if (this.config.authCookies.sessionId && !existingNames.has('sessionid')) {
      cookies.push({
        name: 'sessionid',
        value: this.config.authCookies.sessionId,
        domain: '.tiktok.com',
        path: '/',
        expires: -1,
        httpOnly: true,
        secure: true,
        sameSite: 'Lax',
      });
    }

    if (this.config.authCookies.msToken && !existingNames.has('mstoken')) {
      cookies.push({
        name: 'msToken',
        value: this.config.authCookies.msToken,
        domain: '.tiktok.com',
        path: '/',
        expires: -1,
        httpOnly: true,
        secure: true,
        sameSite: 'Lax',
      });
    }

    if (cookies.length > 0) {
      this.logger.info({ added: cookies.length }, 'Applying TikTok cookies');
      await context.addCookies(cookies);
    }

    // Extra stealth overrides
    await context.addInitScript(() => {
      const originalQuery = window.navigator.permissions.query;
      window.navigator.permissions.query = (parameters) =>
        parameters.name === 'notifications'
          ? Promise.resolve({ state: 'denied', onchange: null } as PermissionStatus)
          : originalQuery(parameters);

      Object.defineProperty(Object.getPrototypeOf(navigator), 'languages', {
        get: () => ['en-US', 'en'],
      });

      Object.defineProperty(Object.getPrototypeOf(navigator), 'plugins', {
        get: () => [1, 2, 3, 4, 5],
      });
    });
  }

  private async warmUpCookies(context: BrowserContext, page: Page) {
    // Skip if already warmed up globally
    if (this.warmupComplete) return;

    const cookies = await context.cookies('https://www.tiktok.com');
    const hasMsToken = cookies.some((cookie) => cookie.name === 'msToken');
    const hasWebId = cookies.some((cookie) => cookie.name === 'tt_webid_v2');

    if (hasMsToken && hasWebId) {
      this.warmupComplete = true;
      return;
    }

    this.logger.info({ hasMsToken, hasWebId }, 'Warming up TikTok cookies');

    try {
      await page.goto('https://www.tiktok.com/', {
        waitUntil: 'domcontentloaded',
        timeout: 10_000,
      });
      await page.waitForTimeout(200);
      this.warmupComplete = true;
    } catch (error) {
      const err = error as Error;
      this.logger.warn({ error: err.message }, 'Warmup navigation failed, continuing');
    }
  }


  private async refreshSession(page: Page) {
    this.logger.info('Refreshing session and cookies after stalled scrolling');
    try {
      this.rotateIdentity();
      await page.context().clearCookies();
      this.preparedContexts.delete(page.context());
      this.warmupComplete = false;
      await this.prepareTikTokContext(page.context(), page, { force: true });
      await page.reload({ waitUntil: 'domcontentloaded', timeout: 30_000 });
      await this.dismissPopups(page);
      await page.waitForTimeout(1_000);
    } catch (error) {
      const err = error as Error;
      this.logger.warn({ error: err.message }, 'Session refresh failed');
    }
  }

  private setupApiInterception(page: Page): { getStats: () => { count: number; intercepted: boolean } } {
    let apiAdsCount = 0;
    let apiIntercepted = false;

    // Use page.on('response') to capture API responses after page load
    page.on('response', async (response: Response) => {
      const url = response.url();
      
      // Check if URL matches any API pattern
      const isApiCall = matchesPattern(url, TIKTOK_PATTERNS.apiPatterns);
      if (!isApiCall) return;

      // Only process POST requests which are actual search queries
      if (response.request().method() !== 'POST') return;

      try {
        const text = await response.text();
          const json = JSON.parse(text);
        const parsed = this.parseApiResponse(json);

        if (parsed && parsed.ads.length > 0) {
            apiIntercepted = true;
          const newAdsCount = parsed.ads.length;
          apiAdsCount += newAdsCount;

          this.logger.info({ 
            count: newAdsCount, 
            hasMore: parsed.hasMore,
            total: this.results.size,
            cursor: parsed.cursor?.substring(0, 20),
          }, 'Intercepted TikTok API response');

          for (const ad of parsed.ads) {
            const rawCard = this.mapApiAdToRawCard(ad);
            if (rawCard) {
              const normalized = normalizeCardData(rawCard, {
                quickSearch: this.config.quickSearch,
                timezone: this.config.timezone,
              });
              this.pushResult({ ...normalized, platform: 'TIKTOK' });
            }
            }
          }
        } catch (e) {
        // Ignore JSON parse errors or non-relevant responses
      }
    });

    // Setup video URL interception if enabled
    if (this.config.enableVideoInterception) {
      page.on('response', async (response: Response) => {
        const url = response.url();
        const contentType = response.headers()['content-type'] || '';
        
        if (url.includes('.mp4') || 
            url.includes('/video/') || 
            contentType.includes('video')) {
          // Extract ad ID from referrer or URL
          const referer = response.request().headers()['referer'] || '';
          const adIdMatch = referer.match(/ad_id=(\d+)/) || url.match(/(\d{15,})/);
          if (adIdMatch) {
            this.interceptedVideoUrls.set(adIdMatch[1], url);
            this.logger.debug({ adId: adIdMatch[1] }, 'Intercepted video URL');
          }
        }
      });
    }

    return {
      getStats: () => ({ count: apiAdsCount, intercepted: apiIntercepted }),
    };
  }

  private parseApiResponse(json: any): { ads: any[]; hasMore: boolean; cursor?: string } | null {
    // Format 1: Standard response with search_result
    if (json.data?.search_result && Array.isArray(json.data.search_result)) {
      return { 
        ads: json.data.search_result, 
        hasMore: json.data.has_more ?? false,
        cursor: json.data.cursor || json.data.search_id,
      };
    }

    // Format 2: Standard response with ads array
    if (json.data?.ads && Array.isArray(json.data.ads)) {
      return { 
        ads: json.data.ads, 
        hasMore: json.data.has_more ?? false,
        cursor: json.data.cursor,
      };
    }

    // Format 3: Paginated response with creative_list
    if (json.data?.creative_list && Array.isArray(json.data.creative_list)) {
      return { 
        ads: json.data.creative_list, 
        hasMore: !!json.data.next_cursor,
        cursor: json.data.next_cursor,
      };
    }

    // Format 4: Search results with list
    if (json.code === 0 && json.data?.list) {
      return { 
        ads: json.data.list, 
        hasMore: json.data.has_more ?? false,
        cursor: json.data.cursor,
      };
    }

    // Format 5: Nested ads array
    if (json.data?.data?.ads && Array.isArray(json.data.data.ads)) {
      return { 
        ads: json.data.data.ads, 
        hasMore: json.data.data.has_more ?? false,
        cursor: json.data.data.cursor,
      };
    }

    // Format 6: Direct array at root level
    if (Array.isArray(json.data) && json.data.length > 0) {
      return { 
        ads: json.data, 
        hasMore: false,
      };
    }

    return null;
  }

  private mapApiAdToRawCard(ad: any): RawCardData | null {
    const adId = ad.id || ad.ad_id || ad.creative_id;
    if (!adId) return null;

    // Extract video URL - TikTok uses videos[].video_url
    const rawVideoUrl = ad.videos?.[0]?.video_url || 
                        ad.videos?.[0]?.url || 
                        ad.video_url || 
                        ad.media_url;
    
    // Decode the actual CDN URL from TikTok's proxy URL
    // Format: https://library.tiktok.com/api/v1/cdn/{timestamp}/video/{base64_url}/{uuid}?...
    const videoUrl = this.decodeVideoUrl(rawVideoUrl);
    
    // Extract image URL - TikTok uses image_urls[] as direct strings
    const imageUrl = (Array.isArray(ad.image_urls) && ad.image_urls[0]) ||
                     ad.images?.[0]?.url ||
                     ad.image_url || 
                     ad.cover_url;
    
    // Extract thumbnail - TikTok uses videos[].cover_img
    const thumbnailUrl = ad.videos?.[0]?.cover_img ||
                         ad.videos?.[0]?.cover_image_url ||
                         ad.thumbnail_url ||
                         imageUrl;

    // Parse dates - TikTok returns timestamps in milliseconds
    let startDate: string | undefined;
    if (ad.first_shown_date) {
      const ts = typeof ad.first_shown_date === 'number' ? ad.first_shown_date : parseInt(ad.first_shown_date);
      startDate = new Date(ts).toLocaleDateString('en-US');
    } else if (ad.create_time) {
      const ts = typeof ad.create_time === 'number' 
        ? (ad.create_time > 10000000000 ? ad.create_time : ad.create_time * 1000)
        : parseInt(ad.create_time);
      startDate = new Date(ts).toLocaleDateString('en-US');
    }

    let lastSeen: string | undefined;
    if (ad.last_shown_date) {
      const ts = typeof ad.last_shown_date === 'number' ? ad.last_shown_date : parseInt(ad.last_shown_date);
      lastSeen = new Date(ts).toLocaleDateString('en-US');
    } else if (ad.last_shown_time) {
      const ts = typeof ad.last_shown_time === 'number'
        ? (ad.last_shown_time > 10000000000 ? ad.last_shown_time : ad.last_shown_time * 1000)
        : parseInt(ad.last_shown_time);
      lastSeen = new Date(ts).toLocaleDateString('en-US');
    }

    return {
      adId,
      advertiserName: ad.name || ad.advertiser_name || ad.page_name || ad.adv_name,
      headline: ad.ad_text || ad.caption || ad.title,
      description: ad.description,
      callToAction: ad.call_to_action || ad.cta_text,
      landingPageUrl: ad.landing_page_url || ad.click_url || ad.destination_url,
      impressionsLabel: ad.estimated_audience || (ad.reach ? `${ad.reach}+` : (ad.impressions ? String(ad.impressions) : undefined)),
      startDate,
      lastSeen,
      regions: ad.regions || ad.target_regions || [],
      countries: ad.countries || ad.target_countries || [],
      assets: {
        videoUrl,
        imageUrl,
        thumbnailUrl,
      },
      pageUrl: `https://library.tiktok.com/ads/detail/?ad_id=${adId}`,
      raw: ad,
    };
  }

  private async handleSearchPage(page: Page, queue: RequestQueue) {
    this.logger.info({ url: page.url() }, 'Processing search page with infinite scroll');

    // Setup API interception (must be done before any navigation/scrolling)
    const apiStats = this.setupApiInterception(page);

    await page.waitForLoadState('domcontentloaded', { timeout: 15_000 });
    
    // Handle popups
    const popupsOk = await this.dismissPopups(page);
    if (!popupsOk) {
      this.logger.warn('Captcha detected, attempting recovery');
      await this.refreshSession(page);
    }

    // Initial wait for content
    this.logger.info('Waiting for initial ads to load...');
    await page.waitForTimeout(800);

    // Infinite scroll loop with adaptive scrolling
    let consecutiveNoNewAds = 0;
    const maxScrolls = this.config.maxPages || 50;
    let scrollCount = 0;

    this.logger.info({ maxScrolls, adaptiveScrolling: this.config.adaptiveScrolling }, 'Starting infinite scroll loop');

    while (scrollCount < maxScrolls) {
      scrollCount++;
      const preScrollCount = this.results.size;

      // Scroll to trigger loading
      await this.performScroll(page);

      // Adaptive or fixed waiting
      if (this.config.adaptiveScrolling) {
        await this.waitForNewContent(page, preScrollCount);
      } else {
        const delay = this.config.minScrollDelay + 
          Math.random() * (this.config.maxScrollDelay - this.config.minScrollDelay);
      await page.waitForTimeout(delay);
      }

      // Check for "View More" button at bottom
      await this.handleViewMoreButton(page);

      // Fallback to DOM extraction if API interception not working
      const stats = apiStats.getStats();
      if (!stats.intercepted) {
        const cards = await this.extractCardSummaries(page);
        this.logger.info({ found: cards.length, total: this.results.size }, 'DOM extraction');

        for (const card of cards) {
          if (this.isValidAd(card)) {
          const normalized = normalizeCardData(card, {
            quickSearch: this.config.quickSearch,
            timezone: this.config.timezone,
          });
          this.pushResult({ ...normalized, platform: 'TIKTOK' });
          }
        }
      }

      const newTotal = this.results.size;
      const added = newTotal - preScrollCount;

      this.logger.info(
        { scroll: scrollCount, added, total: newTotal, apiIntercepted: stats.intercepted },
        'Scroll completed'
      );

      if (added === 0) {
        consecutiveNoNewAds++;
        
        // Try micro-scroll to trigger lazy loading
        await page.mouse.wheel(0, -100);
        await page.waitForTimeout(200);
        await page.mouse.wheel(0, 150);

        if (consecutiveNoNewAds === 3 && !stats.intercepted) {
          await this.refreshSession(page);
          continue;
        }

        if (consecutiveNoNewAds >= this.config.maxConsecutiveNoAds) {
          this.logger.info({ consecutiveNoNewAds }, 'No new ads found, stopping');
          break;
        }
      } else {
        consecutiveNoNewAds = 0;
      }

      // Check for end of results
      const endOfResults = await page.evaluate(() => {
        const text = document.body.innerText;
        return text.includes('No more results') || 
               text.includes('End of content') ||
               text.includes('No ads found');
      });

      if (endOfResults) {
        this.logger.info('End of results detected');
        break;
      }
    }

    // Queue detail pages if not quick search and no API data
    const stats = apiStats.getStats();
    if (!this.config.quickSearch && !stats.intercepted) {
      this.logger.info('Queuing detail pages for found ads');
      for (const ad of this.results.values()) {
        if (!ad.assets?.videoUrl) {
          await queue.addRequest({
            url: TIKTOK_PATTERNS.detailUrl(ad.adId),
            userData: { label: 'DETAIL', adId: ad.adId },
          });
        }
      }
    }
  }

  private async performScroll(page: Page) {
    const viewport = page.viewportSize();
    if (viewport) {
      await page.mouse.move(viewport.width / 2, viewport.height / 2);
    }

    // Try to find scrollable container
    const scrollableContainer = await page.$('.scroll_field');
    if (scrollableContainer) {
      await scrollableContainer.hover();
    } else {
      // Fallback to finding cards and hovering last one
      const cards = await page.$$('[data-testid="ad-card-skeleton"], .ad_card_container, div[class*="AdCard"]');
      if (cards.length > 0) {
        await cards[cards.length - 1].hover().catch(() => {});
      }
    }

    try {
      // Fast scroll with minimal steps
      const scrollSteps = 3;
      for (let i = 0; i < scrollSteps; i++) {
        await page.mouse.wheel(0, 500);
        await page.waitForTimeout(20);
      }
    } catch (e) {
      this.logger.debug('Scroll interaction failed, trying fallback JS scroll');
      await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
    }
  }

  private async waitForNewContent(page: Page, previousCount: number) {
    const startTime = Date.now();
    const maxWait = this.config.maxScrollDelay;
    const checkInterval = 100;

    while (Date.now() - startTime < maxWait) {
      // Check if new ads appeared
      if (this.results.size > previousCount) {
        await page.waitForTimeout(100); // Brief settle time
        return;
      }

      // Check for loading indicators
      const isLoading = await page.evaluate(() => {
        const loader = document.querySelector('.loading, [class*="Loading"], [class*="spinner"]');
        return loader !== null;
      });

      if (!isLoading && Date.now() - startTime > this.config.minScrollDelay) {
        return;
      }

      await page.waitForTimeout(checkInterval);
    }
  }

  private async handleViewMoreButton(page: Page) {
    const atBottom = await page.evaluate(() => 
      (window.innerHeight + window.scrollY) >= document.body.offsetHeight - 100
    );

    if (!atBottom) return;

    try {
      const viewMoreBtn = await page.waitForSelector(
        '.loading_more_text, .loading_more, button:text-matches("View [Mm]ore", "i"), div[role="button"]:text-matches("View [Mm]ore", "i"), button:text-matches("Load [Mm]ore", "i")',
        { timeout: 2000, state: 'visible' }
      );

      if (viewMoreBtn) {
        this.logger.info('Found "View More" button, clicking...');
        await viewMoreBtn.click();
        await page.waitForTimeout(1500);
      }
    } catch (e) {
      // Try keyboard navigation as fallback
      await page.keyboard.press('End');
      await page.waitForTimeout(300);
    }
  }

  private async handleDetailPage(page: Page, meta: DetailRequestMeta): Promise<void> {
    this.logger.debug({ url: page.url(), adId: meta.adId }, 'Loading detail');
    
    let interceptedVideoUrl: string | undefined;

    // Setup video interception for this detail page
    if (this.config.enableVideoInterception) {
      page.on('response', async (response: Response) => {
        const url = response.url();
        const contentType = response.headers()['content-type'] || '';
        
        if (url.includes('.mp4') || contentType.includes('video')) {
          interceptedVideoUrl = url;
        }
      });
    }

    await page.waitForLoadState('domcontentloaded', { timeout: 20_000 });
    await this.dismissPopups(page);

    // Wait for video player to load
    try {
      await page.waitForSelector('video', { timeout: 3_000, state: 'attached' });
      this.logger.info('✅ Video element found, waiting for source...');
      
      // Try to trigger video load
      const video = await page.$('video');
      if (video) {
        await video.click().catch(() => {});
        await page.waitForTimeout(500);
      }
    } catch (e) {
      this.logger.debug('No video element found, might be image ad');
    }

    const raw = await this.extractDetail(page, meta.adId);
    
    // Merge intercepted video URL if DOM extraction failed
    if (raw && !raw.assets?.videoUrl && interceptedVideoUrl) {
      raw.assets = { ...raw.assets, videoUrl: interceptedVideoUrl };
      this.logger.info({ adId: meta.adId }, 'Used intercepted video URL');
    }

    // Also check our global video URL cache
    if (raw && !raw.assets?.videoUrl && this.interceptedVideoUrls.has(meta.adId)) {
      raw.assets = { ...raw.assets, videoUrl: this.interceptedVideoUrls.get(meta.adId) };
      this.logger.info({ adId: meta.adId }, 'Used cached intercepted video URL');
    }

    const normalized = raw
      ? normalizeCardData(raw, {
        quickSearch: false,
        timezone: this.config.timezone,
      })
      : undefined;

    if (normalized && this.isValidAd(normalized)) {
      this.pushResult({ ...normalized, platform: 'TIKTOK' });
      return;
    }

    if (meta.fallback) {
      this.logger.warn({ adId: meta.adId }, 'Falling back to quick card data');
      this.pushResult({
        ...normalizeCardData(meta.fallback, {
          quickSearch: true,
          timezone: this.config.timezone,
        }),
        platform: 'TIKTOK',
      });
    }
  }


  /**
   * Decode TikTok's proxy video URL to get the actual CDN URL
   * TikTok wraps video URLs in a proxy format:
   * https://library.tiktok.com/api/v1/cdn/{timestamp}/video/{base64_encoded_url}/{uuid}?...
   * 
   * The base64 part contains the actual TikTok CDN URL like:
   * https://v77.tiktokcdn.com/...
   */
  private decodeVideoUrl(proxyUrl: string | undefined): string | undefined {
    if (!proxyUrl) return undefined;

    // If it's already a direct CDN URL, return as-is
    if (proxyUrl.includes('tiktokcdn.com') || 
        proxyUrl.includes('byteoversea.com') ||
        proxyUrl.includes('tiktokcdn-')) {
      return proxyUrl;
    }

    // Check if it's a TikTok library proxy URL
    // Format: https://library.tiktok.com/api/v1/cdn/{timestamp}/video/{base64}/{uuid}
    const proxyMatch = proxyUrl.match(/library\.tiktok\.com\/api\/v\d+\/cdn\/\d+\/video\/([A-Za-z0-9+/=]+)/);
    
    if (proxyMatch && proxyMatch[1]) {
      try {
        // Decode the base64 part
        const base64Part = proxyMatch[1];
        const decoded = Buffer.from(base64Part, 'base64').toString('utf-8');
        
        // Check if decoded URL is valid
        if (decoded.startsWith('http')) {
          this.logger.debug({ original: proxyUrl.substring(0, 60), decoded: decoded.substring(0, 60) }, 'Decoded video URL');
          return decoded;
        }
      } catch (e) {
        this.logger.debug({ url: proxyUrl.substring(0, 60) }, 'Failed to decode video URL, using original');
      }
    }

    // Return original if decoding failed
    return proxyUrl;
  }

  protected override pushResult(ad: TikTokAd): void {
    // Track collected ad IDs for deduplication
    if (ad.adId && !this.collectedAdIds.has(ad.adId)) {
      this.collectedAdIds.add(ad.adId);
    }
    // Use parent's pushResult for the actual storage
    super.pushResult(ad);
  }

  private async extractCardSummaries(page: Page): Promise<RawCardData[]> {
    return page.evaluate((selectors: string[]) => {
      let cardElements: Element[] = [];

      // Try prioritized selectors first
      for (const selector of selectors) {
        const found = document.querySelectorAll(selector);
        if (found.length > 0) {
          cardElements = Array.from(found);
          break;
        }
      }

      // Fallback to text-based search if no containers found
      if (cardElements.length === 0) {
        const containers = document.querySelectorAll('div, article, section');
        cardElements = Array.from(containers).filter(el => {
        const text = el.textContent || '';
        return text.includes('First shown:') &&
          text.includes('Last shown:') &&
          text.includes('Unique users seen:') &&
                 text.length < 1000;
        }).slice(0, 100);
      }

      return cardElements.map((card) => {
        const link = card.querySelector('a[href]');
        let adId = '';

        if (link) {
          const href = link.getAttribute('href') || '';
          const idMatch = href.match(/\/(\d+)/) || href.match(/id=(\d+)/);
          adId = idMatch ? idMatch[1] : '';
        }

        if (!adId) {
          const clickable = card.querySelector('[onclick], [data-id], [data-ad-id]');
          adId = clickable?.getAttribute('data-id') ||
            clickable?.getAttribute('data-ad-id') || '';
        }

        const cardText = card.textContent || '';

        let advertiserName = undefined;
        const adInfoText = card.querySelector('.ad_info_text');
        if (adInfoText) {
          advertiserName = adInfoText.textContent?.trim();
        } else {
          const advertiserMatch = cardText.match(/Ad\s+([^\n]+?)\s+First shown:/);
          advertiserName = advertiserMatch ? advertiserMatch[1].trim() : undefined;
        }

        const firstShownMatch = cardText.match(/First shown:\s*(\d{2}\/\d{2}\/\d{4})/);
        const lastShownMatch = cardText.match(/Last shown:\s*(\d{2}\/\d{2}\/\d{4})/);
        const startDate = firstShownMatch ? firstShownMatch[1] : undefined;
        const lastSeen = lastShownMatch ? lastShownMatch[1] : undefined;

        const impressionsMatch = cardText.match(/Unique users seen:\s*([^\n]+)/);
        const impressionsLabel = impressionsMatch ? impressionsMatch[1].trim() : undefined;

        const imgs = Array.from(card?.querySelectorAll('img') || []);
        const videos = Array.from(card?.querySelectorAll('video') || []);

        const realImg = imgs.find(img => {
          const src = img.src || '';
          return src.startsWith('http') && !src.includes('data:image/svg') && !src.includes('placeholder');
        });

        let videoUrl = undefined;
        if (videos.length > 0) {
          const video = videos[0];
          videoUrl = video.src || video.querySelector('source')?.src;
        }

        let thumbnailUrl = realImg ? realImg.src : undefined;
        if (!thumbnailUrl) {
          const videoPlayer = card?.querySelector('.video_player, [style*="background-image"]');
          if (videoPlayer) {
            const style = videoPlayer.getAttribute('style') || '';
            const bgMatch = style.match(/background-image:\s*url\(['"](.*?)['"]\)/);
            if (bgMatch) {
              thumbnailUrl = bgMatch[1];
            }
          }
        }

        const pageUrl = adId ? `https://library.tiktok.com/ads/detail/?ad_id=${adId}` : undefined;

        return {
          adId,
          advertiserName,
          headline: undefined,
          description: undefined,
          callToAction: undefined,
          landingPageUrl: undefined,
          impressionsLabel,
          startDate,
          lastSeen,
          regions: [],
          countries: [],
          assets: {
            thumbnailUrl,
            videoUrl,
            imageUrl: thumbnailUrl,
          },
          pageUrl,
          raw: {},
        };
      });
    }, TIKTOK_PATTERNS.cardSelectors);
  }

  private async extractDetail(page: Page, adId: string): Promise<RawCardData | undefined> {
    try {
      const detail = await page.evaluate<RawCardData>(EXTRACT_DETAIL_SCRIPT);

      if (!detail) {
        this.logger.warn({ adId }, 'Detail extraction returned null');
        return undefined;
      }
      if (!detail.adId) detail.adId = adId;

      this.logger.info({
        adId: detail.adId,
        hasVideo: !!detail.assets?.videoUrl,
        videoUrl: detail.assets?.videoUrl?.substring(0, 80),
        hasAdvertiser: !!detail.advertiserName
      }, '📹 Detail page extracted');

      return detail;
    } catch (error) {
      const err = error as Error;
      this.logger.error({ error: err.message, adId }, 'Failed to parse detail page');
      return undefined;
    }
  }

  private async dismissPopups(page: Page): Promise<boolean> {
    // Close buttons
    for (const selector of TIKTOK_PATTERNS.closeSelectors) {
      const handle = await page.$(selector);
      if (handle) {
        await handle.click().catch(() => {});
      }
    }

    // Captcha detection with multiple patterns
    for (const pattern of TIKTOK_PATTERNS.captchaPatterns) {
      const captcha = await page.$(pattern).catch(() => null);
      if (captcha) {
        this.logger.warn({ pattern }, 'Captcha detected');

        // Strategy 1: Rotate identity
        this.rotateIdentity();
        await page.context().clearCookies();

        // Strategy 2: Wait longer with jitter
        const waitTime = 10_000 + Math.random() * 5_000;
        await page.waitForTimeout(waitTime);

        return false;
      }
    }

    return true;
  }
}
