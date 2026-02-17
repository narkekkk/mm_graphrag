import { TikTokAdsScraper } from '../scraper/tiktokAdsScraper';
import { RuntimeConfig } from '../config/runtimeConfig';
import dotenv from 'dotenv';
import fs from 'fs';
import path from 'path';

dotenv.config();

async function main() {
  console.log('\n════════════════════════════════════════════════════════════');
  console.log('  TEST: VIDEO DOWNLOAD (10 Videos)');
  console.log('════════════════════════════════════════════════════════════');
  console.log('Target: Scrape 10 ads and download their videos immediately');
  console.log('════════════════════════════════════════════════════════════\n');

  const tiktokUrl = 'https://library.tiktok.com/ads?region=all&start_time=1732194664603&end_time=1763730664603&adv_name=GM%20UniverseApps%20Limited&adv_biz_ids=6876460998333563649&query_type=2&sort_type=last_shown_date,desc';

  const startTime = Date.now();
  const outputDir = 'output/video-download-test';

  // Create output directory
  if (!fs.existsSync(outputDir)) {
    fs.mkdirSync(outputDir, { recursive: true });
  }

  const config: RuntimeConfig = {
    platform: 'tiktok',
    headless: true,
    concurrency: 1,
    maxPages: 1, // Just 1 scroll to get ~12 ads
    quickSearch: true,
    outputFormats: ['json'],
    outputDir: outputDir,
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

  console.log(`\n📊 Scraped ${ads.length} ads. Now downloading first 10 videos...\n`);

  // Take first 10 ads with video URLs
  const adsWithVideo = ads.filter(ad => ad.assets?.videoUrl).slice(0, 10);
  
  console.log(`Found ${adsWithVideo.length} ads with video URLs to download.\n`);

  // Download videos
  const downloadResults: { adId: string; success: boolean; filepath?: string; error?: string }[] = [];

  for (let i = 0; i < adsWithVideo.length; i++) {
    const ad = adsWithVideo[i];
    console.log(`\n[${i + 1}/${adsWithVideo.length}] Downloading video for ad ${ad.adId}...`);
    console.log(`   URL: ${ad.assets?.videoUrl?.substring(0, 80)}...`);

    try {
      const filepath = await scraper.downloadVideo(
        ad.assets?.videoUrl || '',
        ad.adId,
        outputDir
      );

      if (filepath) {
        downloadResults.push({ adId: ad.adId, success: true, filepath });
      } else {
        downloadResults.push({ adId: ad.adId, success: false, error: 'Download returned undefined' });
      }
    } catch (error) {
      const err = error as Error;
      downloadResults.push({ adId: ad.adId, success: false, error: err.message });
    }
  }

  const duration = (Date.now() - startTime) / 1000;

  // Calculate stats
  const successCount = downloadResults.filter(r => r.success).length;
  const failCount = downloadResults.filter(r => !r.success).length;
  const successRate = (successCount / downloadResults.length) * 100;

  // Check video file sizes
  const videosDir = path.join(outputDir, 'videos');
  let totalSize = 0;
  const videoFiles: { filename: string; size: string }[] = [];

  if (fs.existsSync(videosDir)) {
    const files = fs.readdirSync(videosDir);
    for (const file of files) {
      const filepath = path.join(videosDir, file);
      const stats = fs.statSync(filepath);
      totalSize += stats.size;
      videoFiles.push({
        filename: file,
        size: `${(stats.size / 1024 / 1024).toFixed(2)} MB`
      });
    }
  }

  // Save results
  const timestamp = new Date().toISOString().replace(/[:.]/g, '-');
  const resultsPath = path.join(outputDir, `download-results-${timestamp}.json`);
  fs.writeFileSync(resultsPath, JSON.stringify({
    timestamp: new Date().toISOString(),
    stats: {
      totalAds: ads.length,
      adsWithVideo: adsWithVideo.length,
      downloadAttempts: downloadResults.length,
      successful: successCount,
      failed: failCount,
      successRate: `${successRate.toFixed(1)}%`,
      totalDurationSeconds: duration.toFixed(1),
      totalVideoSize: `${(totalSize / 1024 / 1024).toFixed(2)} MB`,
    },
    downloadResults,
    videoFiles,
    ads: adsWithVideo.map(ad => ({
      adId: ad.adId,
      advertiserName: ad.advertiserName,
      videoUrl: ad.assets?.videoUrl,
      imageUrl: ad.assets?.imageUrl,
    })),
  }, null, 2));

  // Print results
  console.log('\n════════════════════════════════════════════════════════════');
  console.log('                    RESULTS');
  console.log('════════════════════════════════════════════════════════════\n');

  console.log(`📁 Results saved to: ${resultsPath}`);
  console.log(`📁 Videos saved to: ${videosDir}\n`);

  console.log(`📊 Download Statistics:`);
  console.log(`   ├── Total Ads Scraped: ${ads.length}`);
  console.log(`   ├── Ads with Video URL: ${adsWithVideo.length}`);
  console.log(`   ├── Download Attempts: ${downloadResults.length}`);
  console.log(`   ├── Successful: ${successCount} (${successRate.toFixed(1)}%)`);
  console.log(`   ├── Failed: ${failCount}`);
  console.log(`   ├── Total Video Size: ${(totalSize / 1024 / 1024).toFixed(2)} MB`);
  console.log(`   └── Duration: ${duration.toFixed(1)}s`);

  if (videoFiles.length > 0) {
    console.log('\n📹 Downloaded Videos:');
    videoFiles.forEach((vf, i) => {
      console.log(`   ${i + 1}. ${vf.filename} (${vf.size})`);
    });
  }

  // Show failed downloads
  const failed = downloadResults.filter(r => !r.success);
  if (failed.length > 0) {
    console.log('\n❌ Failed Downloads:');
    failed.forEach((f, i) => {
      console.log(`   ${i + 1}. Ad ${f.adId}: ${f.error}`);
    });
  }

  console.log('\n════════════════════════════════════════════════════════════');
  if (successRate >= 80) {
    console.log(`  ✅ SUCCESS: ${successRate.toFixed(1)}% download success rate!`);
  } else if (successRate >= 50) {
    console.log(`  ⚠️ PARTIAL: ${successRate.toFixed(1)}% download success rate`);
  } else {
    console.log(`  ❌ LOW SUCCESS: Only ${successRate.toFixed(1)}% downloads succeeded`);
  }
  console.log('════════════════════════════════════════════════════════════\n');
}

main().catch(console.error);






