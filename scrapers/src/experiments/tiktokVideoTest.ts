import { TikTokAdsScraper } from '../scraper/tiktokAdsScraper';
import { RuntimeConfig } from '../config/runtimeConfig';
import { buildLogger } from '../utils/logger';
import dotenv from 'dotenv';
import fs from 'fs';
import path from 'path';

dotenv.config();

const logger = buildLogger('tiktok-video-test');

async function main() {
  console.log('\n════════════════════════════════════════════════════════════');
  console.log('      TIKTOK VIDEO URL EXTRACTION TEST (Full Detail Mode)');
  console.log('════════════════════════════════════════════════════════════');
  console.log('Mode: quickSearch=false (will visit each ad detail page)');
  console.log('Target: 50 ads with video URL extraction');
  console.log('════════════════════════════════════════════════════════════\n');

  const tiktokUrl = 'https://library.tiktok.com/ads?region=all&start_time=1732194664603&end_time=1763730664603&adv_name=GM%20UniverseApps%20Limited&adv_biz_ids=6876460998333563649&query_type=2&sort_type=last_shown_date,desc';

  const startTime = process.hrtime.bigint();

  const config: RuntimeConfig = {
    platform: 'tiktok',
    headless: true,
    concurrency: 5, // Higher concurrency for detail pages
    maxPages: 10, // Lower since we'll visit detail pages
    quickSearch: false, // FULL DETAIL MODE - visit each ad page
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
    maxScrollDelay: 800,
    requestsPerMinute: 60,
    randomizeDelays: true,
    maxRetries: 3,
    adaptiveScrolling: true,
    maxConsecutiveNoAds: 3, // Stop faster for this test
    requestTimeoutSecs: 300,
    enableVideoInterception: true,
    maxPagesPerBrowser: 10,
    query: tiktokUrl,
  };

  console.log('🚀 Starting TikTok scraper in FULL DETAIL mode...\n');

  const scraper = new TikTokAdsScraper(config);
  const ads = await scraper.run();

  const endTime = process.hrtime.bigint();
  const durationNs = endTime - startTime;
  const durationMs = Number(durationNs) / 1_000_000;
  const durationSeconds = durationMs / 1000;

  // Analyze results
  const totalAds = ads.length;
  const adsWithVideo = ads.filter(ad => ad.assets?.videoUrl && ad.assets.videoUrl.startsWith('http')).length;
  const adsWithImage = ads.filter(ad => ad.assets?.imageUrl && ad.assets.imageUrl.startsWith('http')).length;
  const adsWithThumbnail = ads.filter(ad => ad.assets?.thumbnailUrl && ad.assets.thumbnailUrl.startsWith('http')).length;

  const videoSuccessRate = totalAds > 0 ? (adsWithVideo / totalAds) * 100 : 0;
  const imageSuccessRate = totalAds > 0 ? (adsWithImage / totalAds) * 100 : 0;
  const adsPerSecond = totalAds > 0 ? totalAds / durationSeconds : 0;

  // Save results
  const timestamp = new Date().toISOString().replace(/[:.]/g, '-');
  const outputPath = path.join('output', `tiktok-video-test-${timestamp}.json`);
  fs.writeFileSync(outputPath, JSON.stringify({
    platform: 'tiktok',
    mode: 'full-detail',
    url: tiktokUrl,
    stats: {
      totalAds,
      adsWithVideo,
      adsWithImage,
      adsWithThumbnail,
      videoSuccessRate: `${videoSuccessRate.toFixed(1)}%`,
      imageSuccessRate: `${imageSuccessRate.toFixed(1)}%`,
      durationSeconds: durationSeconds.toFixed(1),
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
    })),
  }, null, 2));

  console.log('\n════════════════════════════════════════════════════════════');
  console.log('                    RESULTS');
  console.log('════════════════════════════════════════════════════════════\n');

  console.log(`📁 Results saved to: ${outputPath}\n`);

  console.log(`📊 TikTok Full Detail Mode Results:`);
  console.log(`   ├── Total Ads: ${totalAds}`);
  console.log(`   ├── With Video URL: ${adsWithVideo} (${videoSuccessRate.toFixed(1)}%)`);
  console.log(`   ├── With Image URL: ${adsWithImage} (${imageSuccessRate.toFixed(1)}%)`);
  console.log(`   ├── With Thumbnail: ${adsWithThumbnail}`);
  console.log(`   ├── Duration: ${(durationSeconds / 60).toFixed(2)} min (${durationSeconds.toFixed(1)}s)`);
  console.log(`   └── Speed: ${adsPerSecond.toFixed(2)} ads/sec`);

  // Show sample video URLs
  const adsWithVideos = ads.filter(ad => ad.assets?.videoUrl);
  if (adsWithVideos.length > 0) {
    console.log('\n📹 Sample Video URLs:');
    adsWithVideos.slice(0, 3).forEach((ad, i) => {
      console.log(`   ${i + 1}. Ad ${ad.adId}: ${ad.assets?.videoUrl?.substring(0, 80)}...`);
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






