import { FacebookAdsScraper } from '../scraper/facebookAdsScraper';
import { TikTokAdsScraper } from '../scraper/tiktokAdsScraper';
import { RuntimeConfig } from '../config/runtimeConfig';
import { buildLogger } from '../utils/logger';
import { BaseAd } from '../types/Ad';
import dotenv from 'dotenv';
import fs from 'fs';
import path from 'path';

dotenv.config();

const logger = buildLogger('speed-test');

interface TestResult {
  platform: string;
  url: string;
  totalAds: number;
  adsWithVideo: number;
  adsWithImage: number;
  adsWithAnyMedia: number;
  videoSuccessRate: number;
  imageSuccessRate: number;
  anyMediaSuccessRate: number;
  durationSeconds: number;
  durationMinutes: number;
  adsPerSecond: number;
  avgMsPerAd: number;
}

function getBaseConfig(): RuntimeConfig {
  return {
    platform: 'tiktok',
    headless: true,
    concurrency: 3,
    maxPages: 100,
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
    maxScrollDelay: 800,
    requestsPerMinute: 60,
    randomizeDelays: true,
    maxRetries: 3,
    adaptiveScrolling: true,
    maxConsecutiveNoAds: 5,
    requestTimeoutSecs: 300,
    enableVideoInterception: true,
    maxPagesPerBrowser: 10,
  };
}

async function runTest(
  platform: 'facebook' | 'tiktok',
  url: string,
  targetAds: number,
): Promise<TestResult> {
  const startTime = process.hrtime.bigint();

  // Calculate maxPages to get roughly target ads (assume ~20 ads per scroll)
  const estimatedScrolls = Math.ceil(targetAds / 15);
  
  const config: RuntimeConfig = {
    ...getBaseConfig(),
    platform,
    query: url,
    maxPages: estimatedScrolls,
    facebookPageId: platform === 'facebook' ? '102120057962217' : undefined,
  };

  console.log(`\n🚀 Starting ${platform.toUpperCase()} scraper...`);
  console.log(`   URL: ${url.substring(0, 80)}...`);
  console.log(`   Target: ~${targetAds} ads`);
  console.log(`   Max scrolls: ${estimatedScrolls}`);
  console.log('');

  let scraper;
  if (platform === 'facebook') {
    scraper = new FacebookAdsScraper(config);
  } else {
    scraper = new TikTokAdsScraper(config);
  }

  const ads = await scraper.run();
  const endTime = process.hrtime.bigint();
  const durationNs = endTime - startTime;
  const durationMs = Number(durationNs) / 1_000_000;
  const durationSeconds = durationMs / 1000;
  const durationMinutes = durationSeconds / 60;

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
  const adsPerSecond = totalAds > 0 ? totalAds / durationSeconds : 0;
  const avgMsPerAd = totalAds > 0 ? durationMs / totalAds : 0;

  // Save results to file
  const timestamp = new Date().toISOString().replace(/[:.]/g, '-');
  const outputPath = path.join('output', `speedtest-${platform}-${timestamp}.json`);
  fs.writeFileSync(outputPath, JSON.stringify({
    platform,
    url,
    stats: {
      totalAds,
      adsWithVideo,
      adsWithImage,
      adsWithThumbnail,
      adsWithAnyMedia,
      videoSuccessRate: `${videoSuccessRate.toFixed(1)}%`,
      imageSuccessRate: `${imageSuccessRate.toFixed(1)}%`,
      anyMediaSuccessRate: `${anyMediaSuccessRate.toFixed(1)}%`,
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

  console.log(`   📁 Results saved to: ${outputPath}`);

  return {
    platform,
    url,
    totalAds,
    adsWithVideo,
    adsWithImage,
    adsWithAnyMedia,
    videoSuccessRate,
    imageSuccessRate,
    anyMediaSuccessRate,
    durationSeconds,
    durationMinutes,
    adsPerSecond,
    avgMsPerAd,
  };
}

async function main() {
  const TARGET_ADS = 500;

  console.log('\n════════════════════════════════════════════════════════════');
  console.log('         SCRAPER SPEED & MEDIA SUCCESS RATE TEST');
  console.log('════════════════════════════════════════════════════════════');
  console.log(`Target: ~${TARGET_ADS} ads per platform`);
  console.log('Measuring: Speed, Video URL %, Image URL %');
  console.log('════════════════════════════════════════════════════════════\n');

  // Test URLs
  const tiktokUrl = 'https://library.tiktok.com/ads?region=all&start_time=1732194664603&end_time=1763730664603&adv_name=GM%20UniverseApps%20Limited&adv_biz_ids=6876460998333563649&query_type=2&sort_type=last_shown_date,desc';
  const facebookUrl = 'https://www.facebook.com/ads/library/?active_status=active&ad_type=all&country=ALL&is_targeted_country=false&media_type=all&search_type=page&view_all_page_id=102120057962217';

  let tiktokResult: TestResult | null = null;
  let facebookResult: TestResult | null = null;

  // Run TikTok test
  console.log('\n🎵 ═══════════════════════════════════════════════════════════');
  console.log('   TIKTOK ADS LIBRARY TEST');
  console.log('   Advertiser: GM UniverseApps Limited');
  console.log('═══════════════════════════════════════════════════════════\n');

  try {
    tiktokResult = await runTest('tiktok', tiktokUrl, TARGET_ADS);
    
    console.log('\n   📊 TikTok Results:');
    console.log(`   ├── Total Ads: ${tiktokResult.totalAds}`);
    console.log(`   ├── With Video URL: ${tiktokResult.adsWithVideo} (${tiktokResult.videoSuccessRate.toFixed(1)}%)`);
    console.log(`   ├── With Image URL: ${tiktokResult.adsWithImage} (${tiktokResult.imageSuccessRate.toFixed(1)}%)`);
    console.log(`   ├── With Any Media: ${tiktokResult.adsWithAnyMedia} (${tiktokResult.anyMediaSuccessRate.toFixed(1)}%)`);
    console.log(`   ├── Duration: ${tiktokResult.durationMinutes.toFixed(2)} min (${tiktokResult.durationSeconds.toFixed(1)}s)`);
    console.log(`   └── Speed: ${tiktokResult.adsPerSecond.toFixed(2)} ads/sec`);
  } catch (error) {
    console.error('   ❌ TikTok test failed:', (error as Error).message);
  }

  // Wait between tests
  console.log('\n⏳ Waiting 5 seconds before Facebook test...\n');
  await new Promise(resolve => setTimeout(resolve, 5000));

  // Run Facebook test
  console.log('\n🔵 ═══════════════════════════════════════════════════════════');
  console.log('   FACEBOOK ADS LIBRARY TEST');
  console.log('   Page ID: 102120057962217');
  console.log('═══════════════════════════════════════════════════════════\n');

  try {
    facebookResult = await runTest('facebook', facebookUrl, TARGET_ADS);
    
    console.log('\n   📊 Facebook Results:');
    console.log(`   ├── Total Ads: ${facebookResult.totalAds}`);
    console.log(`   ├── With Video URL: ${facebookResult.adsWithVideo} (${facebookResult.videoSuccessRate.toFixed(1)}%)`);
    console.log(`   ├── With Image URL: ${facebookResult.adsWithImage} (${facebookResult.imageSuccessRate.toFixed(1)}%)`);
    console.log(`   ├── With Any Media: ${facebookResult.adsWithAnyMedia} (${facebookResult.anyMediaSuccessRate.toFixed(1)}%)`);
    console.log(`   ├── Duration: ${facebookResult.durationMinutes.toFixed(2)} min (${facebookResult.durationSeconds.toFixed(1)}s)`);
    console.log(`   └── Speed: ${facebookResult.adsPerSecond.toFixed(2)} ads/sec`);
  } catch (error) {
    console.error('   ❌ Facebook test failed:', (error as Error).message);
  }

  // Final comparison
  console.log('\n\n════════════════════════════════════════════════════════════');
  console.log('                    FINAL COMPARISON');
  console.log('════════════════════════════════════════════════════════════\n');

  if (tiktokResult && facebookResult) {
    console.table([
      {
        Metric: 'Total Ads',
        TikTok: tiktokResult.totalAds,
        Facebook: facebookResult.totalAds,
      },
      {
        Metric: 'Video URL %',
        TikTok: `${tiktokResult.videoSuccessRate.toFixed(1)}%`,
        Facebook: `${facebookResult.videoSuccessRate.toFixed(1)}%`,
      },
      {
        Metric: 'Image URL %',
        TikTok: `${tiktokResult.imageSuccessRate.toFixed(1)}%`,
        Facebook: `${facebookResult.imageSuccessRate.toFixed(1)}%`,
      },
      {
        Metric: 'Any Media %',
        TikTok: `${tiktokResult.anyMediaSuccessRate.toFixed(1)}%`,
        Facebook: `${facebookResult.anyMediaSuccessRate.toFixed(1)}%`,
      },
      {
        Metric: 'Duration (sec)',
        TikTok: tiktokResult.durationSeconds.toFixed(1),
        Facebook: facebookResult.durationSeconds.toFixed(1),
      },
      {
        Metric: 'Ads/second',
        TikTok: tiktokResult.adsPerSecond.toFixed(2),
        Facebook: facebookResult.adsPerSecond.toFixed(2),
      },
    ]);

    // Determine winners
    const fasterPlatform = tiktokResult.adsPerSecond > facebookResult.adsPerSecond ? 'TikTok' : 'Facebook';
    const betterMediaPlatform = tiktokResult.anyMediaSuccessRate > facebookResult.anyMediaSuccessRate ? 'TikTok' : 'Facebook';

    console.log('\n🏆 WINNERS:');
    console.log(`   ⚡ Speed: ${fasterPlatform}`);
    console.log(`   🎬 Media Extraction: ${betterMediaPlatform}`);
  } else {
    if (tiktokResult) {
      console.log('TikTok Results:');
      console.table([{
        'Total Ads': tiktokResult.totalAds,
        'Video %': `${tiktokResult.videoSuccessRate.toFixed(1)}%`,
        'Image %': `${tiktokResult.imageSuccessRate.toFixed(1)}%`,
        'Any Media %': `${tiktokResult.anyMediaSuccessRate.toFixed(1)}%`,
        'Duration': `${tiktokResult.durationSeconds.toFixed(1)}s`,
        'Ads/sec': tiktokResult.adsPerSecond.toFixed(2),
      }]);
    }
    if (facebookResult) {
      console.log('Facebook Results:');
      console.table([{
        'Total Ads': facebookResult.totalAds,
        'Video %': `${facebookResult.videoSuccessRate.toFixed(1)}%`,
        'Image %': `${facebookResult.imageSuccessRate.toFixed(1)}%`,
        'Any Media %': `${facebookResult.anyMediaSuccessRate.toFixed(1)}%`,
        'Duration': `${facebookResult.durationSeconds.toFixed(1)}s`,
        'Ads/sec': facebookResult.adsPerSecond.toFixed(2),
      }]);
    }
  }

  console.log('\n════════════════════════════════════════════════════════════');
  console.log('                     TEST COMPLETE');
  console.log('════════════════════════════════════════════════════════════\n');
}

main().catch((error) => {
  console.error('Test failed:', error);
  logger.error({ error: error.message || error }, 'Speed test failed');
  process.exit(1);
});






