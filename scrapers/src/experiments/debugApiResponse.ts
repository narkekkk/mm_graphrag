import { chromium } from 'playwright';
import dotenv from 'dotenv';
import fs from 'fs';

dotenv.config();

/**
 * Debug script to capture and analyze TikTok API response structure
 */
async function main() {
  console.log('\n════════════════════════════════════════════════════════════');
  console.log('  DEBUG: Capturing TikTok API Response Structure');
  console.log('════════════════════════════════════════════════════════════\n');

  const browser = await chromium.launch({ headless: true });
  const context = await browser.newContext();
  
  // Add auth cookies if available
  if (process.env.TIKTOK_MS_TOKEN) {
    await context.addCookies([{
      name: 'msToken',
      value: process.env.TIKTOK_MS_TOKEN,
      domain: '.tiktok.com',
      path: '/',
      expires: -1,
      httpOnly: true,
      secure: true,
      sameSite: 'Lax',
    }]);
  }

  const page = await context.newPage();

  const apiResponses: any[] = [];

  // Capture ALL responses
  page.on('response', async (response) => {
    const url = response.url();
    
    if (response.request().method() === 'POST' && 
        (url.includes('/api/') || url.includes('/commercial/') || url.includes('search'))) {
      try {
        const json = await response.json();
        console.log(`\n📡 Captured API Response from: ${url.substring(0, 80)}...`);
        
        // Save the raw response
        apiResponses.push({
          url,
          timestamp: new Date().toISOString(),
          data: json,
        });

        // Analyze the structure
        if (json.data) {
          console.log('\n📊 Response Structure:');
          console.log(`   ├── json.data keys: ${Object.keys(json.data).join(', ')}`);
          
          // Check different data locations
          let adsArray: any[] | null = null;
          let adsLocation = '';
          
          if (Array.isArray(json.data.search_result)) {
            adsArray = json.data.search_result;
            adsLocation = 'json.data.search_result';
          } else if (Array.isArray(json.data.ads)) {
            adsArray = json.data.ads;
            adsLocation = 'json.data.ads';
          } else if (Array.isArray(json.data.creative_list)) {
            adsArray = json.data.creative_list;
            adsLocation = 'json.data.creative_list';
          } else if (Array.isArray(json.data.list)) {
            adsArray = json.data.list;
            adsLocation = 'json.data.list';
          } else if (Array.isArray(json.data)) {
            adsArray = json.data;
            adsLocation = 'json.data (direct array)';
          }
          
          if (adsArray && adsArray.length > 0) {
            console.log(`   ├── Ads array at: ${adsLocation} (${adsArray.length} items)`);
            
            const firstAd = adsArray[0];
            console.log(`   └── First ad keys: ${Object.keys(firstAd).join(', ')}`);
            
            // Print the first ad in detail
            console.log('\n🔍 First Ad Structure (full):');
            console.log(JSON.stringify(firstAd, null, 2));
            
            // Check video-related fields
            console.log('\n📹 Checking video-related fields in first ad:');
            const videoFields = ['videos', 'video_url', 'media_url', 'video', 'videoUrl', 
                               'playable_url', 'playable', 'ad_video', 'cover_info', 
                               'material_info', 'creative_info'];
            for (const field of videoFields) {
              if (firstAd[field] !== undefined) {
                console.log(`   ├── ${field}: ${JSON.stringify(firstAd[field]).substring(0, 200)}`);
              }
            }
            
            // Check image-related fields
            console.log('\n🖼️  Checking image-related fields:');
            const imageFields = ['images', 'image_url', 'cover_url', 'thumbnail_url', 
                               'cover', 'thumbnail', 'image', 'imageUrl', 'cover_image'];
            for (const field of imageFields) {
              if (firstAd[field] !== undefined) {
                console.log(`   ├── ${field}: ${JSON.stringify(firstAd[field]).substring(0, 200)}`);
              }
            }
          }
        }
      } catch (e) {
        // Not JSON or error parsing
      }
    }
  });

  const tiktokUrl = 'https://library.tiktok.com/ads?region=all&start_time=1732194664603&end_time=1763730664603&adv_name=GM%20UniverseApps%20Limited&adv_biz_ids=6876460998333563649&query_type=2&sort_type=last_shown_date,desc';

  console.log('🌐 Navigating to TikTok Ad Library...');
  await page.goto(tiktokUrl, { waitUntil: 'domcontentloaded', timeout: 30000 });
  
  console.log('⏳ Waiting for API responses...');
  await page.waitForTimeout(3000);

  // Scroll once to trigger more API calls
  console.log('📜 Scrolling to trigger more API calls...');
  await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
  await page.waitForTimeout(2000);

  // Click "View More" if available
  try {
    const viewMore = await page.$('.loading_more_text, .loading_more');
    if (viewMore) {
      await viewMore.click();
      await page.waitForTimeout(2000);
    }
  } catch (e) {}

  await browser.close();

  // Save all captured responses
  const outputPath = 'output/debug-api-responses.json';
  fs.writeFileSync(outputPath, JSON.stringify(apiResponses, null, 2));
  
  console.log('\n════════════════════════════════════════════════════════════');
  console.log(`✅ Captured ${apiResponses.length} API responses`);
  console.log(`📁 Saved to: ${outputPath}`);
  console.log('════════════════════════════════════════════════════════════\n');
}

main().catch(console.error);






