import { PlaywrightCrawler, ProxyConfiguration, RequestQueue } from 'crawlee';
import { Page, Response } from 'playwright';

import { GOOGLE_PATTERNS } from '../config/platformPatterns';
import { RuntimeConfig } from '../config/runtimeConfig';
import { GoogleAd } from '../types/Ad';
import { computeAdHash } from '../utils/hash';
import { nowIso } from '../utils/time';

import { AbstractPlatformScraper } from './AbstractPlatformScraper';

interface SearchRequestMeta {
  label: 'SEARCH';
  page: number;
}

interface AdvertiserRequestMeta {
  label: 'ADVERTISER';
  advertiserId: string;
}

type RequestMeta = SearchRequestMeta | AdvertiserRequestMeta;

// Google Ads API response types (inferred from network traffic)
interface GoogleAdNode {
  id?: string;
  creative_id?: string;
  advertiser_id?: string;
  advertiser_name?: string;
  advertiser_verified?: boolean;
  advertiser_location?: string;
  headline?: string;
  description?: string;
  display_url?: string;
  landing_page_url?: string;
  image_url?: string;
  video_url?: string;
  thumbnail_url?: string;
  ad_format?: string;
  ad_type?: string;
  first_shown?: string;
  last_shown?: string;
  last_modified?: string;
  regions?: string[];
  region?: string;
}

export class GoogleAdsScraper extends AbstractPlatformScraper<GoogleAd> {
  private totalApiAds = 0;

  constructor(config: RuntimeConfig) {
    super(config);
  }

  getPlatformName(): string {
    return 'google-scraper';
  }

  async run(): Promise<GoogleAd[]> {
    const queue = await RequestQueue.open();

    const startUrl = this.buildSearchUrl();
    this.logger.info({ url: startUrl }, 'Starting Google Ads scrape');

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
      browserPoolOptions: {
        useFingerprints: true,
        maxOpenPagesPerBrowser: this.config.maxPagesPerBrowser,
        retireBrowserAfterPageCount: this.config.maxPagesPerBrowser * 2,
      },
      launchContext: {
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
        this.logger.info({ url: request.url, label: meta.label }, 'Processing request');

        // Apply rate limiting
        await this.rateLimit();

        await this.decorateContext(page.context());

        // Attach network listener for API responses
        if (meta.label === 'SEARCH') {
          this.attachNetworkListener(page);
        }

        if (meta.label === 'SEARCH') {
          await this.handleSearchPage(page, meta.page, queue);
        } else if (meta.label === 'ADVERTISER') {
          await this.handleAdvertiserPage(page, meta.advertiserId);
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

          await new Promise((resolve) => setTimeout(resolve, backoffMs));

          await c.addRequests([
            {
              url: request.url,
              userData: meta,
              uniqueKey: `${request.url}-retry-${Date.now()}`,
            },
          ]);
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

      // Check if URL matches any API pattern
      const isApiCall = GOOGLE_PATTERNS.apiPatterns.some((pattern) => url.includes(pattern));
      if (!isApiCall) return;

      try {
        const contentType = response.headers()['content-type'] || '';
        if (!contentType.includes('json') && !contentType.includes('text')) return;

        const text = await response.text();
        this.processApiResponse(text, url);
      } catch (e) {
        // Ignore parse errors
      }
    });

    // Intercept video URLs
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

  private processApiResponse(text: string, url: string) {
    try {
      // Google uses a special response format with )]}' prefix
      const cleanText = text.replace(/^\)\]\}'/, '').trim();

      // Try to parse as JSON
      let json: any;
      try {
        json = JSON.parse(cleanText);
      } catch {
        // Try to extract JSON from the response (Google sometimes uses nested arrays)
        const jsonMatch = cleanText.match(/\[[\s\S]*\]/);
        if (jsonMatch) {
          json = JSON.parse(jsonMatch[0]);
        } else {
          return;
        }
      }

      // Process the response based on its structure
      const ads = this.extractAdsFromResponse(json);

      if (ads.length > 0) {
        this.logger.info({ count: ads.length, total: this.results.size }, 'Extracted ads from API');
        this.totalApiAds += ads.length;

        for (const ad of ads) {
          if (ad && this.isValidAd(ad)) {
            const hash = computeAdHash(ad.adId, ad.startDate);
            if (!this.results.has(hash)) {
              this.results.set(hash, { ...ad, hash });
            }
          }
        }
      }
    } catch (e) {
      // Ignore parsing errors
    }
  }

  private extractAdsFromResponse(data: any): GoogleAd[] {
    const ads: GoogleAd[] = [];

    if (!data) return ads;

    // Handle array responses
    if (Array.isArray(data)) {
      for (const item of data) {
        const extractedAds = this.extractAdsFromResponse(item);
        ads.push(...extractedAds);
      }
      return ads;
    }

    // Handle object responses
    if (typeof data === 'object') {
      // Check for direct ad data
      if (data.id || data.creative_id || data.advertiserId) {
        const ad = this.mapNodeToAd(data);
        if (ad) ads.push(ad);
        return ads;
      }

      // Check for nested data structures
      const nestedKeys = ['ads', 'creatives', 'results', 'items', 'data'];
      for (const key of nestedKeys) {
        if (data[key] && Array.isArray(data[key])) {
          for (const item of data[key]) {
            const extractedAds = this.extractAdsFromResponse(item);
            ads.push(...extractedAds);
          }
        }
      }

      // Recursively check all values
      for (const value of Object.values(data)) {
        if (typeof value === 'object' && value !== null) {
          const extractedAds = this.extractAdsFromResponse(value);
          ads.push(...extractedAds);
        }
      }
    }

    return ads;
  }

  private mapNodeToAd(node: GoogleAdNode): GoogleAd | null {
    const adId = node.id || node.creative_id || node.advertiser_id;
    if (!adId) return null;

    return {
      platform: 'GOOGLE',
      adId: String(adId),
      advertiserName: node.advertiser_name || 'Unknown',
      advertiserId: node.advertiser_id,
      advertiserVerified: node.advertiser_verified,
      advertiserLocation: node.advertiser_location,
      headline: node.headline,
      description: node.description,
      landingPageUrl: node.landing_page_url || node.display_url,
      pageUrl: GOOGLE_PATTERNS.advertiserUrl(node.advertiser_id || ''),
      assets: {
        imageUrl: node.image_url,
        videoUrl: node.video_url,
        thumbnailUrl: node.thumbnail_url || node.image_url,
      },
      adFormat: node.ad_format,
      adType: node.ad_type,
      startDate: node.first_shown,
      lastSeen: node.last_shown,
      lastModified: node.last_modified,
      creativeId: node.creative_id,
      regions: node.regions || (node.region ? [node.region] : []),
      quickSearch: true,
      scrapedAt: nowIso(),
      raw: node as Record<string, unknown>,
    };
  }


  private async handleSearchPage(page: Page, pageNumber: number, queue: RequestQueue) {
    await page.waitForLoadState('domcontentloaded', { timeout: 15_000 });
    await page.waitForTimeout(2000);

    const currentUrl = page.url();
    const isAdvertiserPage = currentUrl.includes('/advertiser/');
    
    this.logger.info({ isAdvertiserPage, url: currentUrl.substring(0, 80) }, 'Processing page');

    // Handle region selector dialog if present (only on main page)
    if (!isAdvertiserPage) {
      await this.handleRegionDialog(page);
      await this.selectAllTopics(page);

      // Type search query if provided
      if (this.config.query && !this.config.query.startsWith('http')) {
        await this.performSearch(page, this.config.query);
      }
    }

    // Wait for ads to load
    await page.waitForTimeout(2000);
    
    // Try to wait for ad cards to appear
    try {
      await page.waitForSelector('a[href*="/advertiser/"], [role="link"], .creative-preview', { 
        timeout: 10000 
      });
      this.logger.info('Ad elements detected');
    } catch (e) {
      this.logger.warn('No ad elements found within timeout, continuing anyway');
    }

    // Perform scrolling to load more results
    this.logger.info({ maxPages: this.config.maxPages }, 'Starting scroll');
    await this.simpleScroll(page, this.config.maxPages || 10);

    // Extract ads from DOM
    const domAds = await this.extractAdsFromDOM(page);
    this.logger.info({ domAds: domAds.length }, 'Extracted ads from DOM');

    for (const ad of domAds) {
      if (this.isValidAd(ad)) {
        const hash = computeAdHash(ad.adId, ad.startDate);
        if (!this.results.has(hash)) {
          this.results.set(hash, { ...ad, hash });
        }
      }
    }
  }

  private async simpleScroll(page: Page, maxScrolls: number) {
    this.logger.info({ maxScrolls }, 'Starting simple scroll');
    
    for (let i = 0; i < maxScrolls; i++) {
      // Scroll to bottom
      await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
      
      // Wait for content
      await page.waitForTimeout(1500);
      
      // Log progress
      if ((i + 1) % 5 === 0) {
        this.logger.info({ scroll: i + 1, total: this.results.size }, 'Scroll progress');
      }
      
      // Check for end of results
      const hasMoreContent = await page.evaluate(() => {
        const scrollHeight = document.body.scrollHeight;
        const scrollTop = window.scrollY;
        const clientHeight = window.innerHeight;
        return scrollTop + clientHeight < scrollHeight - 100;
      });
      
      if (!hasMoreContent) {
        this.logger.info({ scroll: i + 1 }, 'Reached end of scrollable content');
        break;
      }
    }
    
    this.logger.info({ totalScrolls: maxScrolls, totalAds: this.results.size }, 'Simple scroll complete');
  }

  private async selectAllTopics(page: Page) {
    try {
      // Look for "All topics" button in the topic switcher toolbar
      const allTopicsSelectors = [
        'button:has-text("All topics")',
        'button:has-text("All")',
        '[role="button"]:has-text("All topics")',
        '[aria-label*="All topics"]',
        // Ukrainian translations from earlier
        'button:has-text("Усі теми")',
      ];

      for (const selector of allTopicsSelectors) {
        const btn = await page.$(selector);
        if (btn) {
          const isPressed = await btn.getAttribute('aria-pressed');
          // Only click if not already selected
          if (isPressed !== 'true') {
            await btn.click();
            this.logger.info('Selected "All topics" filter');
            await page.waitForTimeout(1000);
          }
          return;
        }
      }
    } catch (e) {
      this.logger.debug({ error: (e as Error).message }, 'Could not select All topics');
    }
  }

  private async handleAdvertiserPage(page: Page, advertiserId: string) {
    await page.waitForLoadState('domcontentloaded', { timeout: 15_000 });
    await page.waitForTimeout(1000);

    // Scroll to load all ads for this advertiser
    await this.adaptiveScroll(page);

    // Extract ads from DOM
    const domAds = await this.extractAdsFromDOM(page);
    this.logger.info({ advertiserId, adsFound: domAds.length }, 'Extracted advertiser ads');

    for (const ad of domAds) {
      if (this.isValidAd(ad)) {
        const hash = computeAdHash(ad.adId, ad.startDate);
        if (!this.results.has(hash)) {
          this.results.set(hash, { ...ad, hash });
        }
      }
    }
  }

  private async handleRegionDialog(page: Page) {
    // Try multiple times to dismiss any dialogs
    for (let attempt = 0; attempt < 3; attempt++) {
      try {
        // Check for region selector dialog
        const dialog = await page.$('dialog, [role="dialog"]');
        if (!dialog) {
          this.logger.debug('No dialog present');
          return;
        }
        
        this.logger.debug({ attempt }, 'Region dialog detected, handling...');
        
        // If a specific region is requested, try to select it
        if (this.config.country && this.config.country !== 'all' && this.config.country !== 'anywhere') {
          // Try to find and click the region tab
          const regionTab = await page.$(`[role="tab"]:has-text("${this.config.country}")`);
          if (regionTab) {
            await regionTab.click();
            this.logger.info({ region: this.config.country }, 'Selected region');
            await page.waitForTimeout(500);
            return;
          }
        }

        // Otherwise close the dialog
        // First try clicking Cancel button
        const cancelSelectors = [
          'button:has-text("Cancel")',
          'button[aria-label*="Cancel"]',
          'button[aria-label*="Close"]',
          '[role="button"]:has-text("Cancel")',
        ];

        let closed = false;
        for (const selector of cancelSelectors) {
          const cancelBtn = await page.$(selector);
          if (cancelBtn) {
            await cancelBtn.click();
            this.logger.debug('Closed region dialog via Cancel button');
            await page.waitForTimeout(500);
            closed = true;
            break;
          }
        }

        if (!closed) {
          // Try clicking dialog backdrop/presentation
          const backdrop = await page.$('[role="presentation"]');
          if (backdrop) {
            await backdrop.click();
            await page.waitForTimeout(300);
          }

          // Fallback: press Escape
          await page.keyboard.press('Escape');
          await page.waitForTimeout(500);
        }
      } catch (e) {
        this.logger.debug({ error: (e as Error).message }, 'Region dialog handling error');
      }
    }
  }

  private async performSearch(page: Page, query: string) {
    try {
      // Find search input - Google Ads Transparency Center uses various patterns
      const searchSelectors = [
        'input[type="text"]',
        'input[type="search"]',
        '[role="searchbox"]',
        '[role="combobox"]',
        '[aria-label*="Search"]',
        '[aria-label*="search"]',
        '[aria-label*="Find"]',
        '[placeholder*="Search"]',
        '[placeholder*="search"]',
        // Specific to Google Ads Transparency Center
        'input[aria-label*="advertiser"]',
        'input[aria-label*="Advertiser"]',
      ];

      let searchInput = null;
      for (const selector of searchSelectors) {
        searchInput = await page.$(selector);
        if (searchInput) {
          const isVisible = await searchInput.isVisible();
          if (isVisible) break;
          searchInput = null;
        }
      }

      if (searchInput) {
        await searchInput.click();
        await page.waitForTimeout(300);
        
        // Clear existing text
        await searchInput.fill('');
        await page.waitForTimeout(100);
        
        // Type the query
        await searchInput.fill(query);
        await page.waitForTimeout(500);

        // Press Enter to search
        await page.keyboard.press('Enter');
        await page.waitForTimeout(2000);

        this.logger.info({ query }, 'Performed search');

        // Click on first result if available (for advertiser search)
        await this.clickFirstResult(page);
      } else {
        this.logger.warn('Search input not found');
      }
    } catch (e) {
      this.logger.warn({ error: (e as Error).message }, 'Failed to perform search');
    }
  }

  private async clickFirstResult(page: Page) {
    try {
      // Wait for autocomplete/results dropdown
      await page.waitForTimeout(1000);

      // Try to click on first search result
      const resultSelectors = [
        '[role="option"]',
        '[role="listitem"]',
        '.search-result',
        '[class*="result"]',
        '[class*="suggestion"]',
      ];

      for (const selector of resultSelectors) {
        const firstResult = await page.$(selector);
        if (firstResult) {
          const isVisible = await firstResult.isVisible();
          if (isVisible) {
            await firstResult.click();
            this.logger.debug('Clicked on first search result');
            await page.waitForTimeout(1500);
            return;
          }
        }
      }
    } catch (e) {
      // Optional - results might load directly
    }
  }


  private async extractAdsFromDOM(page: Page): Promise<GoogleAd[]> {
    return page.evaluate(() => {
      const ads: any[] = [];
      const seenIds = new Set<string>();

      // Get advertiser info from page URL
      const urlMatch = window.location.href.match(/\/advertiser\/(AR\d+)/);
      const advertiserId = urlMatch ? urlMatch[1] : '';
      
      // Try to find advertiser name from page
      let advertiserName = 'Unknown';
      const advertiserHeader = document.querySelector('h1, [role="heading"]');
      if (advertiserHeader && advertiserHeader.textContent) {
        advertiserName = advertiserHeader.textContent.trim();
      }

      // Strategy 1: Find all ad card links (Google Ads Transparency uses links with specific patterns)
      const adLinks = document.querySelectorAll('a[href*="/creative/"], a[role="link"], [role="link"] a');
      
      for (const link of adLinks) {
        try {
          const href = link.getAttribute('href') || '';
          const creativeMatch = href.match(/\/creative\/([A-Z0-9]+)/i);
          
          let adId = '';
          if (creativeMatch) {
            adId = creativeMatch[1];
          } else {
            // Generate ID from link text/content
            const text = link.textContent || '';
            const numMatch = text.match(/\((\d+)\s+[зof]\s+(\d+)\)/);
            if (numMatch) {
              adId = `${advertiserId}-${numMatch[1]}`;
            }
          }
          
          if (!adId || seenIds.has(adId)) continue;
          seenIds.add(adId);

          // Find the card container (parent with images)
          let card: HTMLElement | null = link.closest('div');
          for (let i = 0; i < 5 && card; i++) {
            if (card.querySelector('img')) break;
            card = card.parentElement;
          }
          
          // Extract image
          let imageUrl = '';
          const imgEl = card?.querySelector('img');
          if (imgEl && imgEl.src && imgEl.src.startsWith('http')) {
            imageUrl = imgEl.src;
          }

          // Extract video
          let videoUrl = '';
          const videoEl = card?.querySelector('video');
          if (videoEl) {
            videoUrl = videoEl.src || videoEl.querySelector('source')?.src || '';
          }

          ads.push({
            platform: 'GOOGLE',
            adId,
            advertiserName,
            advertiserId,
            headline: '',
            description: '',
            landingPageUrl: '',
            pageUrl: href.startsWith('http') ? href : window.location.origin + href,
            assets: {
              imageUrl,
              videoUrl,
              thumbnailUrl: imageUrl,
            },
            startDate: '',
            lastSeen: '',
            regions: [],
            quickSearch: true,
            scrapedAt: new Date().toISOString(),
            raw: {},
          });
        } catch (e) {
          // Skip invalid elements
        }
      }

      // Strategy 2: Find all image containers that look like ad cards
      if (ads.length === 0) {
        const imageContainers = document.querySelectorAll('div > img, figure > img');
        let adIndex = 0;
        
        for (const img of imageContainers) {
          try {
            const imgEl = img as HTMLImageElement;
            if (!imgEl.src || !imgEl.src.startsWith('http')) continue;
            if (imgEl.src.includes('avatar') || imgEl.src.includes('profile')) continue;
            if (imgEl.width < 50 || imgEl.height < 50) continue;
            
            adIndex++;
            const adId = `${advertiserId}-${adIndex}`;
            
            if (seenIds.has(adId)) continue;
            seenIds.add(adId);
            
            ads.push({
              platform: 'GOOGLE',
              adId,
              advertiserName,
              advertiserId,
              headline: '',
              description: '',
              landingPageUrl: '',
              pageUrl: window.location.href,
              assets: {
                imageUrl: imgEl.src,
                videoUrl: '',
                thumbnailUrl: imgEl.src,
              },
              startDate: '',
              lastSeen: '',
              regions: [],
              quickSearch: true,
              scrapedAt: new Date().toISOString(),
              raw: {},
            });
          } catch (e) {
            // Skip
          }
        }
      }

      return ads;
    });
  }

  buildSearchUrl(): string {
    // If query is already a URL, use it directly
    if (this.config.query?.startsWith('http')) {
      return this.config.query;
    }

    const params = new URLSearchParams();

    // Region filter
    const region = this.config.country === 'all' ? 'anywhere' : this.config.country || 'anywhere';
    params.set('region', region);

    // If searching for specific advertiser by ID
    if (this.config.googleAdvertiserId) {
      return `${GOOGLE_PATTERNS.advertiserUrl(this.config.googleAdvertiserId)}?${params.toString()}`;
    }

    return `${GOOGLE_PATTERNS.baseUrl}?${params.toString()}`;
  }

}

