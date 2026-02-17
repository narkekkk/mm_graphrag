import { TikTokAdsScraper } from '../scraper/tiktokAdsScraper';
import { RuntimeConfig } from '../config/runtimeConfig';
import dotenv from 'dotenv';
import fs from 'fs';
import path from 'path';

dotenv.config();

async function main() {
  console.log('\n════════════════════════════════════════════════════════════');
  console.log('  TEST: VIDEO URL DECODING (Getting Real CDN URLs)');
  console.log('════════════════════════════════════════════════════════════');
  console.log('Target: 50 ads with decoded TikTok CDN URLs');
  console.log('════════════════════════════════════════════════════════════\n');

  const tiktokUrl = 'https://library.tiktok.com/ads?region=all&start_time=1732194664603&end_time=1763730664603&adv_name=GM%20UniverseApps%20Limited&adv_biz_ids=6876460998333563649&query_type=2&sort_type=last_shown_date,desc';

  const startTime = Date.now();

  const config: RuntimeConfig = {
    platform: 'tiktok',
    headless: true,
    concurrency: 1,
    maxPages: 5,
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

  console.log('🚀 Starting scraper...\n');

  const scraper = new TikTokAdsScraper(config);
  const ads = await scraper.run();

  const duration = (Date.now() - startTime) / 1000;

  // Analyze URLs
  const totalAds = ads.length;
  const adsWithVideo = ads.filter(ad => ad.assets?.videoUrl).length;
  const adsWithDecodedCdn = ads.filter(ad => {
    const url = ad.assets?.videoUrl || '';
    return url.includes('tiktokcdn.com') || url.includes('byteoversea.com');
  }).length;
  const adsWithProxyUrl = ads.filter(ad => {
    const url = ad.assets?.videoUrl || '';
    return url.includes('library.tiktok.com/api');
  }).length;

  // Save results
  const timestamp = new Date().toISOString().replace(/[:.]/g, '-');
  const outputPath = path.join('output', `decoded-urls-test-${timestamp}.json`);
  fs.writeFileSync(outputPath, JSON.stringify({
    platform: 'tiktok',
    stats: {
      totalAds,
      adsWithVideo,
      adsWithDecodedCdn,
      adsWithProxyUrl,
      cdnDecodeRate: `${((adsWithDecodedCdn / adsWithVideo) * 100).toFixed(1)}%`,
      durationSeconds: duration.toFixed(1),
    },
    sampleUrls: ads.slice(0, 10).map(ad => ({
      adId: ad.adId,
      videoUrl: ad.assets?.videoUrl,
      imageUrl: ad.assets?.imageUrl,
    })),
    allAds: ads.map(ad => ({
      adId: ad.adId,
      advertiserName: ad.advertiserName,
      videoUrl: ad.assets?.videoUrl,
      imageUrl: ad.assets?.imageUrl,
      thumbnailUrl: ad.assets?.thumbnailUrl,
    })),
  }, null, 2));

  console.log('\n════════════════════════════════════════════════════════════');
  console.log('                    RESULTS');
  console.log('════════════════════════════════════════════════════════════\n');

  console.log(`📁 Results saved to: ${outputPath}\n`);

  console.log(`📊 URL Analysis:`);
  console.log(`   ├── Total Ads: ${totalAds}`);
  console.log(`   ├── With Video URL: ${adsWithVideo}`);
  console.log(`   ├── Decoded to CDN URL: ${adsWithDecodedCdn} (${((adsWithDecodedCdn / adsWithVideo) * 100).toFixed(1)}%)`);
  console.log(`   ├── Still Proxy URL: ${adsWithProxyUrl}`);
  console.log(`   └── Duration: ${duration.toFixed(1)}s`);

  // Show sample decoded URLs
  console.log('\n📹 Sample Video URLs (first 5):');
  ads.slice(0, 5).forEach((ad, i) => {
    const url = ad.assets?.videoUrl || 'N/A';
    const isCdn = url.includes('tiktokcdn.com') || url.includes('byteoversea.com');
    const status = isCdn ? '✅ CDN' : '⚠️ Proxy';
    console.log(`   ${i + 1}. [${status}] ${url.substring(0, 80)}...`);
  });

  console.log('\n════════════════════════════════════════════════════════════');
  if (adsWithDecodedCdn === adsWithVideo) {
    console.log('  ✅ SUCCESS: All video URLs decoded to real CDN URLs!');
  } else if (adsWithDecodedCdn > 0) {
    console.log(`  ⚠️ PARTIAL: ${adsWithDecodedCdn}/${adsWithVideo} URLs decoded`);
  } else {
    console.log('  ❌ ISSUE: No URLs were decoded');
  }
  console.log('════════════════════════════════════════════════════════════\n');
}

main().catch(console.error);






