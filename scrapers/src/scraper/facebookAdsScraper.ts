import { PlaywrightCrawler, ProxyConfiguration, RequestQueue } from 'crawlee';
import { Page, Response } from 'playwright';
import { chromium as stealthChromium } from 'playwright-extra';
import StealthPlugin from 'puppeteer-extra-plugin-stealth';

import { FACEBOOK_PATTERNS } from '../config/platformPatterns';
import { RuntimeConfig } from '../config/runtimeConfig';
import { FacebookAd } from '../types/Ad';
import { computeAdHash } from '../utils/hash';
import { applyStealthScripts, StealthOptions } from '../utils/stealth';

import { AbstractPlatformScraper } from './AbstractPlatformScraper';

const chromium = stealthChromium;
chromium.use(StealthPlugin());

interface SearchRequestMeta {
  label: 'SEARCH';
  page: number;
}

interface DetailRequestMeta {
  label: 'DETAIL';
  adId: string;
  fallback?: FacebookAd;
}

type RequestMeta = SearchRequestMeta | DetailRequestMeta;

// GraphQL Response Types
interface FacebookGraphQLResponse {
  data?: {
    ad_library_main?: {
      search_results_connection?: {
        edges: Array<{
          node: {
            collated_results?: FacebookAdNode[];
          };
        }>;
        page_info?: {
          has_next_page: boolean;
          end_cursor?: string;
        };
      };
    };
    ad_library_page_ads?: {
      search_results_connection?: {
        edges: Array<{
          node: {
            collated_results?: FacebookAdNode[];
          };
        }>;
      };
    };
  };
}

interface FacebookAdNode {
  ad_archive_id: string;
  start_date: number;
  end_date: number;
  page_name?: string;
  page_id?: string;
  snapshot: {
    title?: string;
    body?: {
      text?: string;
    };
    caption?: string;
    cta_text?: string;
    cta_type?: string;
    display_format?: string;
    link_url?: string;
    page_name?: string;
    page_id?: string;
    page_profile_picture_url?: string;
    videos?: Array<{
      video_hd_url?: string;
      video_sd_url?: string;
      video_preview_image_url?: string;
      watermarked_video_hd_url?: string;
      watermarked_video_sd_url?: string;
    }>;
    images?: Array<{
      original_image_url?: string;
      resized_image_url?: string;
    }>;
    cards?: Array<{
      title?: string;
      body?: string;
      link_url?: string;
      video_hd_url?: string;
      video_sd_url?: string;
      watermarked_video_hd_url?: string;
      watermarked_video_sd_url?: string;
      image_url?: string;
      original_image_url?: string;
    }>;
  };
  publisher_platform?: string[];
  categories?: string[];
  is_active?: boolean;
  impressions_lower_bound?: number;
  impressions_upper_bound?: number;
  spend_lower_bound?: number;
  spend_upper_bound?: number;
}

export class FacebookAdsScraper extends AbstractPlatformScraper<FacebookAd> {
  private totalApiAds = 0;

  constructor(config: RuntimeConfig) {
    super(config);
  }

  getPlatformName(): string {
    return 'facebook-scraper';
  }

  private buildStealthOptions(): StealthOptions {
    return {
      userAgent: this.config.userAgent,
      platform: 'MacIntel',
      hardwareConcurrency: 8,
      deviceMemory: 8,
      maxTouchPoints: 0,
    };
  }

  async run(): Promise<FacebookAd[]> {
    const queue = await RequestQueue.open();

    const startUrl = this.buildSearchUrl();
    
    await queue.addRequest({
      url: startUrl,
      userData: { label: 'SEARCH', page: 1 } satisfies SearchRequestMeta,
    });

    const proxyConfiguration =
      this.config.proxyUrls.length > 0
        ? new ProxyConfiguration({ proxyUrls: this.config.proxyUrls })
        : undefined;

    const crawler = new PlaywrightCrawler({
      requestQueue: queue,
      maxConcurrency: this.config.concurrency,
      maxRequestRetries: this.config.maxRetries,
      proxyConfiguration,
      // Disable session pool to avoid 403 block detection
      useSessionPool: false,
      browserPoolOptions: {
        useFingerprints: true,
        maxOpenPagesPerBrowser: this.config.maxPagesPerBrowser,
        retireBrowserAfterPageCount: this.config.maxPagesPerBrowser * 2,
      },
      preNavigationHooks: [
        async ({ page }) => {
          await applyStealthScripts(page, this.buildStealthOptions());
          await this.decorateContext(page.context());
        },
      ],
      launchContext: {
        launcher: chromium,
        launchOptions: {
          headless: this.config.headless,
          args: [
            '--disable-blink-features=AutomationControlled',
            '--disable-features=IsolateOrigins,site-per-process',
            '--no-sandbox',
            '--disable-setuid-sandbox',
            '--disable-dev-shm-usage',
            '--disable-accelerated-2d-canvas',
            '--no-first-run',
            '--no-zygote',
            '--disable-gpu',
          ],
        },
      },
      navigationTimeoutSecs: 60,
      requestHandler: async ({ request, page, log, response }) => {
        const meta = request.userData as RequestMeta;
        
        // Log response status but don't fail on 403
        const status = response?.status();
        this.logger.info({ url: request.url, label: meta.label, status }, 'Processing request');
        
        // Even if status is 403, the page might have loaded content
        // Facebook Ads Library sometimes returns 403 but still renders the page
        if (status === 403) {
          this.logger.warn({ url: request.url }, '403 received but continuing - page may still have content');
        }
        
        // Wait for page to be ready
        await page.waitForTimeout(3000);
        
        // Apply rate limiting
        await this.rateLimit();
        
        // Attach Network Listener for GraphQL
        if (meta.label === 'SEARCH') {
          this.attachNetworkListener(page);
        }

        await this.handleConsent(page);
        
        if (meta.label === 'SEARCH') {
          await this.handleSearchPage(page, meta.page, queue);
        }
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

        // Retry with exponential backoff
        if (request.retryCount < this.config.maxRetries) {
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


  private attachNetworkListener(page: Page) {
    page.on('response', async (response: Response) => {
      const url = response.url();
      
      // Check if URL matches any GraphQL pattern
      const isGraphQL = FACEBOOK_PATTERNS.graphqlPatterns.some(pattern => url.includes(pattern));
      if (!isGraphQL) return;

      try {
        const request = response.request();
        const postData = request.postData();
        
        // Check if this is a relevant GraphQL operation
        const isRelevantOp = postData && FACEBOOK_PATTERNS.graphqlOperations.some(op => postData.includes(op));
        if (!isRelevantOp) return;

        const json = await response.json() as FacebookGraphQLResponse;
        this.processGraphQLResponse(json);
      } catch (e) {
        // Ignore JSON parse errors or non-relevant responses
      }
    });

    // Also intercept video URLs
    if (this.config.enableVideoInterception) {
      page.on('response', async (response: Response) => {
        const url = response.url();
        const contentType = response.headers()['content-type'] || '';
        
        if (url.includes('.mp4') || contentType.includes('video')) {
          this.logger.debug({ url: url.substring(0, 100) }, 'Intercepted video URL');
        }
      });
    }
  }

  private processGraphQLResponse(json: FacebookGraphQLResponse) {
    // Try multiple response formats
    const edges = 
      json.data?.ad_library_main?.search_results_connection?.edges ||
      json.data?.ad_library_page_ads?.search_results_connection?.edges;

    if (!edges || edges.length === 0) return;

    let totalAds = 0;
    for (const edge of edges) {
      const collatedResults = edge.node?.collated_results;
      if (!collatedResults) continue;
      
      totalAds += collatedResults.length;
      
      for (const adNode of collatedResults) {
        const ad = this.mapNodeToAd(adNode);
        if (ad && this.isValidAd(ad)) {
          const hash = computeAdHash(ad.adId, ad.startDate);
          if (!this.results.has(hash)) {
            this.results.set(hash, { ...ad, hash });
          }
        }
      }
    }

    this.totalApiAds += totalAds;
    this.logger.info({ count: totalAds, total: this.results.size }, 'Intercepted ads from GraphQL');
  }


  private mapNodeToAd(node: FacebookAdNode): FacebookAd | null {
    if (!node.ad_archive_id) return null;

    const snapshot = node.snapshot || {};
    
    // Dates are unix timestamps (seconds)
    const startDate = node.start_date ? new Date(node.start_date * 1000).toISOString() : undefined;
    const endDate = node.end_date ? new Date(node.end_date * 1000).toISOString() : undefined;

    // Assets - handle multiple formats with explicit HD/SD URLs
    let imageUrl: string | undefined = undefined;
    let videoUrl: string | undefined = undefined;
    let videoHdUrl: string | undefined = undefined;
    let videoSdUrl: string | undefined = undefined;
    let thumbnailUrl: string | undefined = undefined;

    // Try videos first - extract all quality variants
    if (snapshot.videos && snapshot.videos.length > 0) {
      const video = snapshot.videos[0];
      videoHdUrl = video.video_hd_url || video.watermarked_video_hd_url;
      videoSdUrl = video.video_sd_url || video.watermarked_video_sd_url;
      videoUrl = videoHdUrl || videoSdUrl; // Prefer HD
      thumbnailUrl = video.video_preview_image_url;
      imageUrl = video.video_preview_image_url;
    } 
    // Then try images
    else if (snapshot.images && snapshot.images.length > 0) {
      const image = snapshot.images[0];
      imageUrl = image.original_image_url || image.resized_image_url;
      thumbnailUrl = image.resized_image_url || image.original_image_url;
    }
    // Finally try carousel cards
    else if (snapshot.cards && snapshot.cards.length > 0) {
      const card = snapshot.cards[0];
      videoHdUrl = card.video_hd_url || card.watermarked_video_hd_url;
      videoSdUrl = card.video_sd_url || card.watermarked_video_sd_url;
      videoUrl = videoHdUrl || videoSdUrl;
      imageUrl = card.original_image_url || card.image_url;
      thumbnailUrl = card.image_url;
    }

    return {
      platform: 'FACEBOOK',
      adId: node.ad_archive_id,
      advertiserName: node.page_name || snapshot.page_name || 'Unknown',
      facebookPageId: node.page_id || snapshot.page_id,
      facebookPageName: node.page_name || snapshot.page_name,
      startDate,
      endDate,
      pageUrl: FACEBOOK_PATTERNS.detailUrl(node.ad_archive_id),
      assets: {
        imageUrl,
        videoUrl,
        videoHdUrl,
        videoSdUrl,
        thumbnailUrl
      },
      description: snapshot.body?.text || snapshot.caption,
      headline: snapshot.title,
      callToAction: snapshot.cta_text,
      ctaType: snapshot.cta_type,
      displayFormat: snapshot.display_format,
      landingPageUrl: snapshot.link_url,
      quickSearch: true,
      scrapedAt: new Date().toISOString(),
      regions: [],
      isActive: node.is_active,
      impressionsLowerBound: node.impressions_lower_bound,
      impressionsUpperBound: node.impressions_upper_bound,
      spendLowerBound: node.spend_lower_bound,
      spendUpperBound: node.spend_upper_bound,
      publisherPlatforms: node.publisher_platform,
      categories: node.categories,
      raw: node as any
    };
  }

  private async handleSearchPage(page: Page, pageNumber: number, queue: RequestQueue) {
    await page.waitForLoadState('domcontentloaded', { timeout: 15_000 });
    await page.waitForTimeout(1000);

    if (this.config.adaptiveScrolling) {
      await this.adaptiveScroll(page);
    } else {
      await this.fixedScroll(page);
    }
  }


  buildSearchUrl(): string {
    if (this.config.query && this.config.query.startsWith('http')) {
      return this.config.query;
    }

    const params = new URLSearchParams();
    
    params.set('active_status', 'active');
    params.set('ad_type', 'all');
    params.set('country', this.config.country === 'all' ? 'ALL' : (this.config.country || 'US'));
    params.set('media_type', 'all');
    
    // If Facebook Page ID is provided, use page search
    if (this.config.facebookPageId) {
      params.set('search_type', 'page');
      params.set('view_all_page_id', this.config.facebookPageId);
      params.set('is_targeted_country', 'false');
    } else if (this.config.query) {
      params.set('q', this.config.query);
      params.set('search_type', 'keyword_unordered');
    } else {
      params.set('search_type', 'keyword_unordered');
      params.set('q', 'test');
    }

    return `${FACEBOOK_PATTERNS.baseUrl}?${params.toString()}`;
  }


  private async handleConsent(page: Page) {
    try {
      // Try multiple consent button patterns
      for (const selector of FACEBOOK_PATTERNS.consentSelectors) {
        try {
          const button = await page.waitForSelector(selector, { timeout: 2000, state: 'visible' });
          if (button) {
            await button.click();
            await page.waitForTimeout(1000);
            this.logger.debug({ selector }, 'Clicked consent button');
            return;
          }
        } catch (e) {
          // Try next selector
        }
      }
    } catch (e) {
      // No consent dialog found
    }
  }
}
