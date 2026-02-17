import { TikTokAdsScraper } from '../scraper/tiktokAdsScraper';
import { RuntimeConfig } from '../config/runtimeConfig';
import { buildLogger } from '../utils/logger';
import dotenv from 'dotenv';

dotenv.config();

const logger = buildLogger('quick-api-test');

async function main() {
  console.log('\n════════════════════════════════════════════════════════════');
  console.log('          QUICK API INTERCEPTION TEST');
  console.log('════════════════════════════════════════════════════════════');
  console.log('Testing if API interception now captures ads correctly');
  console.log('════════════════════════════════════════════════════════════\n');

  const tiktokUrl = 'https://library.tiktok.com/ads?region=all&start_time=1732194664603&end_time=1763730664603&adv_name=GM%20UniverseApps%20Limited&adv_biz_ids=6876460998333563649&query_type=2&sort_type=last_shown_date,desc';

  const startTime = Date.now();

  const config: RuntimeConfig = {
    platform: 'tiktok',
    headless: false, // Run headed to see what's happening
    concurrency: 1,
    maxPages: 100, // Allow more scrolls
    quickSearch: true,
    outputFormats: ['json'],
    outputDir: 'output',
    persist: false,
    authCookies: {
      sessionId: process.env.TIKTOK_SESSION_ID,
      msToken: process.env.TIKTOK_MS_TOKEN,
    },
    proxyUrls: [],
    adIds: [],
    userAgent: '',
    throttleMs: 100,
    country: 'ALL',
    timezone: 'UTC',
    cookieFiles: [],
    minScrollDelay: 500,
    maxScrollDelay: 1000,
    requestsPerMinute: 60,
    randomizeDelays: true,
    maxRetries: 3,
    adaptiveScrolling: true,
    maxConsecutiveNoAds: 10, // Allow more consecutive no-ads before stopping
    requestTimeoutSecs: 300,
    enableVideoInterception: true,
    maxPagesPerBrowser: 10,
    query: tiktokUrl,
  };

  console.log('🚀 Starting TikTok scraper...\n');
  console.log('Watch for "Intercepted TikTok API response" messages.\n');

  const scraper = new TikTokAdsScraper(config);
  const ads = await scraper.run();

  const duration = (Date.now() - startTime) / 1000;

  console.log('\n════════════════════════════════════════════════════════════');
  console.log('                    RESULTS');
  console.log('════════════════════════════════════════════════════════════\n');

  console.log(`📊 Results:`);
  console.log(`   ├── Total Ads: ${ads.length}`);
  console.log(`   ├── Duration: ${duration.toFixed(1)}s`);
  console.log(`   └── Speed: ${(ads.length / duration).toFixed(2)} ads/sec`);

  if (ads.length > 0) {
    console.log('\n📋 Sample Ads:');
    ads.slice(0, 5).forEach((ad, i) => {
      console.log(`   ${i + 1}. ${ad.adId} - ${ad.advertiserName}`);
    });
  }

  console.log('\n════════════════════════════════════════════════════════════\n');
}

main().catch((error) => {
  console.error('Test failed:', error);
  process.exit(1);
});






