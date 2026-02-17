import { FacebookAdsScraper } from '../scraper/facebookAdsScraper';
import { TikTokAdsScraper } from '../scraper/tiktokAdsScraper';
import { RuntimeConfig } from '../config/runtimeConfig';
import { buildLogger } from '../utils/logger';
import { BaseAd } from '../types/Ad';
import dotenv from 'dotenv';

dotenv.config();

const logger = buildLogger('benchmark');

interface BenchmarkResult {
  platform: string;
  totalAds: number;
  adsWithMedia: number;
  durationMinutes: number;
  adsPerSecond: number;
  avgMsPerAd: number;
  mediaSuccessRate: number;
}

async function runBenchmark(
  platform: 'facebook' | 'tiktok',
  configOverrides: Partial<RuntimeConfig>,
  maxPages: number,
): Promise<BenchmarkResult> {
  const startTime = process.hrtime.bigint();

  const config: RuntimeConfig = {
    ...({
      platform,
      headless: true,
      concurrency: 1,
      maxPages,
      quickSearch: true,
      outputFormats: [],
      outputDir: 'output',
      persist: false,
      authCookies: {
        sessionId: process.env.TIKTOK_SESSION_ID,
        msToken: process.env.TIKTOK_MS_TOKEN,
      },
      proxyUrls: [],
      adIds: [],
      userAgent: '',
      throttleMs: 0,
      country: 'ALL',
      timezone: 'UTC',
      cookieFiles: [],
      minScrollDelay: 300,
      maxScrollDelay: 800,
      requestsPerMinute: 30,
      randomizeDelays: true,
      maxRetries: 3,
      adaptiveScrolling: true,
      maxConsecutiveNoAds: 5,
      requestTimeoutSecs: 300,
      enableVideoInterception: true,
      maxPagesPerBrowser: 10,
    } as RuntimeConfig), // Base config
    ...configOverrides,
  };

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
  const durationMinutes = durationMs / (1000 * 60);

  const totalAds = ads.length;
  const adsWithMedia = ads.filter(
    (ad) => ad.assets?.imageUrl || ad.assets?.videoUrl,
  ).length;
  const adsPerSecond = totalAds > 0 ? totalAds / (durationMs / 1000) : 0;
  const avgMsPerAd = totalAds > 0 ? durationMs / totalAds : 0;
  const mediaSuccessRate = totalAds > 0 ? (adsWithMedia / totalAds) * 100 : 0;

  logger.info(
    `Benchmark for ${platform} completed. Ads: ${totalAds}, Duration: ${durationMinutes.toFixed(
      2,
    )} min`,
  );

  return {
    platform,
    totalAds,
    adsWithMedia,
    durationMinutes,
    adsPerSecond,
    avgMsPerAd,
    mediaSuccessRate,
  };
}

async function main() {
  console.log('\n🚀 Starting Benchmark Test');
  console.log('Target: ~1000 ads from each platform');
  console.log('════════════════════════════════════════════════════════════\n');

  // Facebook Benchmark
  console.log('🔵 === FACEBOOK BENCHMARK ===');
  console.log('Target: ~1000 ads from page ID 102120057962217');
  const facebookUrl = 'https://www.facebook.com/ads/library/?active_status=active&ad_type=all&country=ALL&is_targeted_country=false&media_type=all&search_type=page&view_all_page_id=102120057962217';
  console.log(`URL: ${facebookUrl}\n`);
  
  const facebookResult = await runBenchmark(
    'facebook',
    {
      query: facebookUrl,
      facebookPageId: '102120057962217',
      maxPages: 100,
    },
    100,
  );

  console.log('\n⏸️  Waiting 5 seconds before TikTok benchmark...\n');
  await new Promise(resolve => setTimeout(resolve, 5000));

  // TikTok Benchmark
  console.log('🎵 === TIKTOK BENCHMARK ===');
  console.log('Target: Ads for "UniverseApps Limited" using provided URL');
  const tiktokUrl = 'https://library.tiktok.com/ads?region=all&start_time=1759266000000&end_time=1763935200000&adv_name=%22UniverseApps%20Limited%22&adv_biz_ids=&query_type=1&sort_type=last_shown_date,desc';
  console.log(`URL: ${tiktokUrl}\n`);
  
  const tiktokResult = await runBenchmark(
    'tiktok',
    {
      query: tiktokUrl, // Use the FULL URL provided by user
      maxPages: 100,
    },
    100,
  );

  console.log('\n\n📊 === BENCHMARK RESULTS COMPARISON ===\n');
  console.table([
    {
      Platform: 'Facebook',
      'Total Ads': facebookResult.totalAds,
      'Ads with Media': facebookResult.adsWithMedia,
      'Media %': `${facebookResult.mediaSuccessRate.toFixed(1)} %`,
      'Duration (min)': facebookResult.durationMinutes.toFixed(2),
      'Ads/second': facebookResult.adsPerSecond.toFixed(2),
      'Avg ms/ad': facebookResult.avgMsPerAd.toFixed(0),
    },
    {
      Platform: 'TikTok',
      'Total Ads': tiktokResult.totalAds,
      'Ads with Media': tiktokResult.adsWithMedia,
      'Media %': `${tiktokResult.mediaSuccessRate.toFixed(1)} %`,
      'Duration (min)': tiktokResult.durationMinutes.toFixed(2),
      'Ads/second': tiktokResult.adsPerSecond.toFixed(2),
      'Avg ms/ad': tiktokResult.avgMsPerAd.toFixed(0),
    },
  ]);

  const fasterPlatform =
    facebookResult.adsPerSecond > tiktokResult.adsPerSecond
      ? 'Facebook'
      : 'TikTok';
  const speedDifference =
    fasterPlatform === 'Facebook'
      ? (facebookResult.adsPerSecond / tiktokResult.adsPerSecond) * 100 - 100
      : (tiktokResult.adsPerSecond / facebookResult.adsPerSecond) * 100 - 100;

  console.log(`\n🏆 WINNER:`);
  console.log(`   ${fasterPlatform} is ${speedDifference.toFixed(1)}% FASTER`);
  console.log(`\n📈 MEDIA EXTRACTION:`);
  console.log(`   Facebook: ${facebookResult.mediaSuccessRate.toFixed(1)}% success rate`);
  console.log(`   TikTok: ${tiktokResult.mediaSuccessRate.toFixed(1)}% success rate`);
  console.log(`\n⏱️  TIME SAVED:`);
  console.log(`   ${fasterPlatform === 'Facebook' ? 'TikTok' : 'Facebook'} saved ${(Math.abs(tiktokResult.durationMinutes - facebookResult.durationMinutes)).toFixed(2)} minutes`);
}

main().catch((error) => {
  console.error(error);
  logger.error({ error: error.message || error }, 'Benchmark run failed');
  process.exit(1);
});
