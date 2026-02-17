import { FacebookAdsScraper } from '../scraper/facebookAdsScraper';
import { RuntimeConfig } from '../config/runtimeConfig';
import https from 'https';
import dotenv from 'dotenv';

dotenv.config();

async function testUrl(url: string, label: string): Promise<{ url: string; status: number; contentType: string; accessible: boolean }> {
  return new Promise((resolve) => {
    const request = https.get(url, {
      headers: {
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
        'Referer': 'https://www.facebook.com/',
      },
      timeout: 10000,
    }, (response) => {
      resolve({
        url: url.substring(0, 80) + '...',
        status: response.statusCode || 0,
        contentType: response.headers['content-type'] || 'unknown',
        accessible: response.statusCode === 200,
      });
    });

    request.on('error', (err) => {
      resolve({
        url: url.substring(0, 80) + '...',
        status: 0,
        contentType: 'error: ' + err.message,
        accessible: false,
      });
    });

    request.on('timeout', () => {
      request.destroy();
      resolve({
        url: url.substring(0, 80) + '...',
        status: 0,
        contentType: 'timeout',
        accessible: false,
      });
    });
  });
}

async function main() {
  console.log('\n════════════════════════════════════════════════════════════');
  console.log('  TEST: Facebook Video URL Accessibility');
  console.log('════════════════════════════════════════════════════════════\n');

  const facebookUrl = 'https://www.facebook.com/ads/library/?active_status=active&ad_type=all&country=ALL&is_targeted_country=false&media_type=all&search_type=page&view_all_page_id=102120057962217';

  const config: RuntimeConfig = {
    platform: 'facebook',
    headless: true,
    concurrency: 1,
    maxPages: 2,
    quickSearch: true,
    outputFormats: ['json'],
    outputDir: 'output',
    persist: false,
    authCookies: {},
    proxyUrls: [],
    adIds: [],
    userAgent: '',
    throttleMs: 100,
    country: 'ALL',
    timezone: 'UTC',
    cookieFiles: [],
    minScrollDelay: 300,
    maxScrollDelay: 600,
    requestsPerMinute: 60,
    randomizeDelays: true,
    maxRetries: 3,
    adaptiveScrolling: true,
    maxConsecutiveNoAds: 5,
    requestTimeoutSecs: 60,
    enableVideoInterception: true,
    maxPagesPerBrowser: 10,
    query: facebookUrl,
  };

  console.log('🚀 Scraping Facebook ads...\n');

  const scraper = new FacebookAdsScraper(config);
  const ads = await scraper.run();

  console.log(`\n📊 Scraped ${ads.length} ads. Testing URL accessibility...\n`);

  // Get ads with videos
  const adsWithVideo = ads.filter(ad => ad.assets?.videoUrl).slice(0, 5);
  const adsWithImage = ads.filter(ad => ad.assets?.imageUrl).slice(0, 3);

  console.log('📹 Testing Video URLs (first 5):');
  for (let i = 0; i < adsWithVideo.length; i++) {
    const ad = adsWithVideo[i];
    const videoUrl = ad.assets?.videoUrl || '';
    console.log(`\n   ${i + 1}. Ad ${ad.adId}:`);
    console.log(`      Full URL: ${videoUrl}`);
    
    if (videoUrl) {
      const result = await testUrl(videoUrl, 'video');
      console.log(`      Status: ${result.status} (${result.accessible ? '✅ ACCESSIBLE' : '❌ NOT ACCESSIBLE'})`);
      console.log(`      Content-Type: ${result.contentType}`);
    }
  }

  console.log('\n\n🖼️  Testing Image URLs (first 3):');
  for (let i = 0; i < adsWithImage.length; i++) {
    const ad = adsWithImage[i];
    const imageUrl = ad.assets?.imageUrl || '';
    console.log(`\n   ${i + 1}. Ad ${ad.adId}:`);
    console.log(`      Full URL: ${imageUrl}`);
    
    if (imageUrl) {
      const result = await testUrl(imageUrl, 'image');
      console.log(`      Status: ${result.status} (${result.accessible ? '✅ ACCESSIBLE' : '❌ NOT ACCESSIBLE'})`);
      console.log(`      Content-Type: ${result.contentType}`);
    }
  }

  // Summary
  console.log('\n════════════════════════════════════════════════════════════');
  console.log('                    SUMMARY');
  console.log('════════════════════════════════════════════════════════════\n');

  console.log(`Total ads: ${ads.length}`);
  console.log(`Ads with video: ${ads.filter(a => a.assets?.videoUrl).length}`);
  console.log(`Ads with image: ${ads.filter(a => a.assets?.imageUrl).length}`);

  console.log('\n════════════════════════════════════════════════════════════\n');
}

main().catch(console.error);






