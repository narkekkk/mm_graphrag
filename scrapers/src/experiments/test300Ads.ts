import { TikTokAdsScraper } from '../scraper/tiktokAdsScraper';
import { RuntimeConfig } from '../config/runtimeConfig';
import { buildLogger } from '../utils/logger';
import dotenv from 'dotenv';
import fs from 'fs';
import path from 'path';

dotenv.config();

const logger = buildLogger('test-300-ads');

async function main() {
  console.log('\n════════════════════════════════════════════════════════════');
  console.log('        TEST: 300 CREATIVES WITH VIDEO URL EXTRACTION');
  console.log('════════════════════════════════════════════════════════════');
  console.log('Target: 300 ads');
  console.log('Mode: quickSearch=true (API interception for speed)');
  console.log('════════════════════════════════════════════════════════════\n');

  const tiktokUrl = 'https://library.tiktok.com/ads?region=all&start_time=1732194664603&end_time=1763730664603&adv_name=GM%20UniverseApps%20Limited&adv_biz_ids=6876460998333563649&query_type=2&sort_type=last_shown_date,desc';

  const startTime = Date.now();

  // Calculate scrolls needed for ~300 ads (12 ads per API call)
  const targetAds = 300;
  const adsPerScroll = 12;
  const maxScrolls = Math.ceil(targetAds / adsPerScroll) + 5; // Add buffer

  const config: RuntimeConfig = {
    platform: 'tiktok',
    headless: true,
    concurrency: 1,
    maxPages: maxScrolls,
    quickSearch: true, // Use API interception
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
    minScrollDelay: 300,
    maxScrollDelay: 600,
    requestsPerMinute: 60,
    randomizeDelays: true,
    maxRetries: 3,
    adaptiveScrolling: true,
    maxConsecutiveNoAds: 10,
    requestTimeoutSecs: 300,
    enableVideoInterception: true,
    maxPagesPerBrowser: 10,
    query: tiktokUrl,
  };

  console.log(`🚀 Starting scraper (target: ~${targetAds} ads, max scrolls: ${maxScrolls})...\n`);

  const scraper = new TikTokAdsScraper(config);
  const ads = await scraper.run();

  const duration = (Date.now() - startTime) / 1000;

  // Analyze results
  const totalAds = ads.length;
  const adsWithVideo = ads.filter(ad => ad.assets?.videoUrl && ad.assets.videoUrl.startsWith('http')).length;
  const adsWithImage = ads.filter(ad => ad.assets?.imageUrl && ad.assets.imageUrl.startsWith('http')).length;
  const adsWithThumbnail = ads.filter(ad => ad.assets?.thumbnailUrl && ad.assets.thumbnailUrl.startsWith('http')).length;
  const adsWithAnyMedia = ads.filter(ad => 
    (ad.assets?.videoUrl && ad.assets.videoUrl.startsWith('http')) ||
    (ad.assets?.imageUrl && ad.assets.imageUrl.startsWith('http')) ||
    (ad.assets?.thumbnailUrl && ad.assets.thumbnailUrl.startsWith('http'))
  ).length;

  const videoSuccessRate = totalAds > 0 ? (adsWithVideo / totalAds) * 100 : 0;
  const imageSuccessRate = totalAds > 0 ? (adsWithImage / totalAds) * 100 : 0;
  const anyMediaSuccessRate = totalAds > 0 ? (adsWithAnyMedia / totalAds) * 100 : 0;
  const adsPerSecond = totalAds > 0 ? totalAds / duration : 0;

  // Save results
  const timestamp = new Date().toISOString().replace(/[:.]/g, '-');
  const outputPath = path.join('output', `test-300-ads-${timestamp}.json`);
  fs.writeFileSync(outputPath, JSON.stringify({
    platform: 'tiktok',
    target: targetAds,
    url: tiktokUrl,
    stats: {
      totalAds,
      adsWithVideo,
      adsWithImage,
      adsWithThumbnail,
      adsWithAnyMedia,
      videoSuccessRate: `${videoSuccessRate.toFixed(1)}%`,
      imageSuccessRate: `${imageSuccessRate.toFixed(1)}%`,
      anyMediaSuccessRate: `${anyMediaSuccessRate.toFixed(1)}%`,
      durationSeconds: duration.toFixed(1),
      adsPerSecond: adsPerSecond.toFixed(2),
    },
    ads: ads.map(ad => ({
      adId: ad.adId,
      advertiserName: ad.advertiserName,
      hasVideo: !!ad.assets?.videoUrl,
      hasImage: !!ad.assets?.imageUrl,
      hasThumbnail: !!ad.assets?.thumbnailUrl,
      videoUrl: ad.assets?.videoUrl?.substring(0, 100),
      imageUrl: ad.assets?.imageUrl?.substring(0, 100),
      thumbnailUrl: ad.assets?.thumbnailUrl?.substring(0, 100),
    })),
  }, null, 2));

  console.log('\n════════════════════════════════════════════════════════════');
  console.log('                    RESULTS');
  console.log('════════════════════════════════════════════════════════════\n');

  console.log(`📁 Results saved to: ${outputPath}\n`);

  console.log(`📊 Results:`);
  console.log(`   ├── Total Ads: ${totalAds}`);
  console.log(`   ├── With Video URL: ${adsWithVideo} (${videoSuccessRate.toFixed(1)}%)`);
  console.log(`   ├── With Image URL: ${adsWithImage} (${imageSuccessRate.toFixed(1)}%)`);
  console.log(`   ├── With Thumbnail: ${adsWithThumbnail}`);
  console.log(`   ├── With Any Media: ${adsWithAnyMedia} (${anyMediaSuccessRate.toFixed(1)}%)`);
  console.log(`   ├── Duration: ${(duration / 60).toFixed(2)} min (${duration.toFixed(1)}s)`);
  console.log(`   └── Speed: ${adsPerSecond.toFixed(2)} ads/sec`);

  // Show sample video URLs
  const adsWithVideos = ads.filter(ad => ad.assets?.videoUrl);
  if (adsWithVideos.length > 0) {
    console.log('\n📹 Sample Video URLs:');
    adsWithVideos.slice(0, 5).forEach((ad, i) => {
      console.log(`   ${i + 1}. Ad ${ad.adId}: ${ad.assets?.videoUrl?.substring(0, 80)}...`);
    });
  } else {
    console.log('\n⚠️  No video URLs found in quick search mode.');
    console.log('   Note: TikTok only provides video URLs on detail pages.');
    console.log('   Use quickSearch=false to extract video URLs (slower).');
  }

  // Show sample image URLs
  const adsWithImages = ads.filter(ad => ad.assets?.imageUrl || ad.assets?.thumbnailUrl);
  if (adsWithImages.length > 0) {
    console.log('\n🖼️  Sample Image/Thumbnail URLs:');
    adsWithImages.slice(0, 3).forEach((ad, i) => {
      const url = ad.assets?.imageUrl || ad.assets?.thumbnailUrl;
      console.log(`   ${i + 1}. Ad ${ad.adId}: ${url?.substring(0, 80)}...`);
    });
  }

  console.log('\n════════════════════════════════════════════════════════════');
  console.log('                     TEST COMPLETE');
  console.log('════════════════════════════════════════════════════════════\n');
}

main().catch((error) => {
  console.error('Test failed:', error);
  process.exit(1);
});






