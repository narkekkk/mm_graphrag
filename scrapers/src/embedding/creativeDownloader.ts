import fs from 'fs';
import path from 'path';
import https from 'https';
import http from 'http';

import pLimit from 'p-limit';

import { CreativeFile, DownloadProgress } from '../types/Embedding';
import { BaseAd } from '../types/Ad';
import { AppLogger, buildLogger } from '../utils/logger';

const MAX_RETRIES = 3;
const RETRY_DELAYS = [500, 1000, 2000]; // Faster backoff
const REQUEST_TIMEOUT = 30000; // 30 seconds

export interface DownloadOptions {
  creativesDir: string;
  concurrency: number;
  skipExisting: boolean;
  maxRetries?: number;
}

export class CreativeDownloader {
  private logger: AppLogger;
  private progress: DownloadProgress = {
    total: 0,
    completed: 0,
    failed: 0,
    skipped: 0,
  };

  constructor() {
    this.logger = buildLogger('creative-downloader');
  }

  /**
   * Download all creatives from ads to local storage
   */
  async downloadAll(ads: BaseAd[], options: DownloadOptions): Promise<CreativeFile[]> {
    const { creativesDir, concurrency, skipExisting } = options;
    const maxRetries = options.maxRetries ?? MAX_RETRIES;
    
    // Create directories
    const videosDir = path.join(creativesDir, 'videos');
    const imagesDir = path.join(creativesDir, 'images');
    
    fs.mkdirSync(videosDir, { recursive: true });
    fs.mkdirSync(imagesDir, { recursive: true });

    // Build download tasks with fallback URLs
    const tasks: Array<{
      ad: BaseAd;
      urls: Array<{ url: string; type: 'video' | 'image' }>;
      outputDir: string;
    }> = [];

    for (const ad of ads) {
      const videoUrl = ad.assets?.videoUrl;
      const imageUrl = ad.assets?.imageUrl;
      const thumbnailUrl = ad.assets?.thumbnailUrl;

      const urls: Array<{ url: string; type: 'video' | 'image' }> = [];

      // Add video URL (try decoded first, then original)
      if (videoUrl && videoUrl.startsWith('http')) {
        const decodedUrl = this.decodeTikTokProxyUrl(videoUrl);
        if (decodedUrl && decodedUrl !== videoUrl) {
          urls.push({ url: decodedUrl, type: 'video' });
        }
        urls.push({ url: videoUrl, type: 'video' });
      }

      // Add image URLs as fallback
      if (imageUrl && imageUrl.startsWith('http')) {
        urls.push({ url: imageUrl, type: 'image' });
      }
      if (thumbnailUrl && thumbnailUrl.startsWith('http') && thumbnailUrl !== imageUrl) {
        urls.push({ url: thumbnailUrl, type: 'image' });
      }

      if (urls.length > 0) {
        tasks.push({ ad, urls, outputDir: creativesDir });
      }
    }

    this.progress.total = tasks.length;
    this.logger.info({ total: tasks.length, concurrency, maxRetries }, 'Starting creative downloads');

    // Process with concurrency limit
    const limit = pLimit(concurrency);
    const results = await Promise.allSettled(
      tasks.map(task => 
        limit(async () => {
          return this.downloadWithFallback(task.ad, task.urls, task.outputDir, skipExisting, maxRetries);
        })
      )
    );

    // Filter successful downloads
    const creativeFiles: CreativeFile[] = [];
    for (const result of results) {
      if (result.status === 'fulfilled' && result.value) {
        creativeFiles.push(result.value);
      }
    }

    this.logger.info({
      total: this.progress.total,
      completed: this.progress.completed,
      skipped: this.progress.skipped,
      failed: this.progress.failed,
    }, 'Download complete');

    return creativeFiles;
  }

  /**
   * Try downloading from multiple URLs with retries
   */
  private async downloadWithFallback(
    ad: BaseAd,
    urls: Array<{ url: string; type: 'video' | 'image' }>,
    outputDir: string,
    skipExisting: boolean,
    maxRetries: number
  ): Promise<CreativeFile | null> {
    let lastError: Error | null = null;

    for (const { url, type } of urls) {
      const ext = type === 'video' ? 'mp4' : this.getImageExtension(url);
      const subDir = type === 'video' ? 'videos' : 'images';
      const outputPath = path.join(outputDir, subDir, `${ad.adId}.${ext}`);

      // Check if already exists
      if (skipExisting && fs.existsSync(outputPath)) {
        const stats = fs.statSync(outputPath);
        if (stats.size > 1000) {
          this.progress.skipped++;
          this.logProgress();
          return {
            adId: ad.adId,
            adHash: ad.hash || ad.adId,
            type,
            localPath: outputPath,
            originalUrl: url,
          };
        }
      }

      // Try downloading with retries
      for (let attempt = 0; attempt < maxRetries; attempt++) {
        try {
          await this.downloadFile(url, outputPath, ad.adId);
          this.progress.completed++;
          this.logProgress();
          return {
            adId: ad.adId,
            adHash: ad.hash || ad.adId,
            type,
            localPath: outputPath,
            originalUrl: url,
          };
        } catch (error) {
          lastError = error as Error;
          
          if (attempt < maxRetries - 1) {
            const delay = RETRY_DELAYS[attempt] || 2000;
            await this.sleep(delay);
          }
        }
      }
    }

    // All attempts failed
    this.progress.failed++;
    this.logProgress();
    this.logger.warn({ adId: ad.adId, error: lastError?.message }, 'Download failed after retries');
    return null;
  }

  /**
   * Decode TikTok's proxy video URL
   */
  private decodeTikTokProxyUrl(proxyUrl: string): string | null {
    if (proxyUrl.includes('tiktokcdn.com') || 
        proxyUrl.includes('byteoversea.com') ||
        proxyUrl.includes('tiktokcdn-')) {
      return proxyUrl;
    }

    const proxyMatch = proxyUrl.match(/library\.tiktok\.com\/api\/v\d+\/cdn\/\d+\/video\/([A-Za-z0-9+/=]+)/);
    
    if (proxyMatch && proxyMatch[1]) {
      try {
        const decoded = Buffer.from(proxyMatch[1], 'base64').toString('utf-8');
        if (decoded.startsWith('http')) {
          return decoded;
        }
      } catch {
        // Ignore
      }
    }

    return null;
  }

  /**
   * Download a single file
   */
  private downloadFile(url: string, outputPath: string, adId: string, redirectCount = 0): Promise<void> {
    return new Promise((resolve, reject) => {
      if (redirectCount > 5) {
        reject(new Error('Too many redirects'));
        return;
      }

      const protocol = url.startsWith('https') ? https : http;
      const headers = this.getHeadersForUrl(url);

      const request = protocol.get(url, { headers, timeout: REQUEST_TIMEOUT }, (response) => {
        // Handle redirects
        if ([301, 302, 303, 307, 308].includes(response.statusCode || 0)) {
          const redirectUrl = response.headers.location;
          if (redirectUrl) {
            const absoluteUrl = redirectUrl.startsWith('http') 
              ? redirectUrl 
              : new URL(redirectUrl, url).href;
            response.resume(); // Consume response to free up connection
            this.downloadFile(absoluteUrl, outputPath, adId, redirectCount + 1)
              .then(resolve)
              .catch(reject);
            return;
          }
        }

        if (response.statusCode !== 200) {
          response.resume();
          reject(new Error(`HTTP ${response.statusCode}`));
          return;
        }

        const fileStream = fs.createWriteStream(outputPath);
        
        response.pipe(fileStream);

        fileStream.on('finish', () => {
          fileStream.close();
          const stats = fs.statSync(outputPath);
          if (stats.size > 1000) {
            this.logger.debug({ adId, size: `${(stats.size / 1024).toFixed(1)}KB` }, 'Downloaded');
            resolve();
          } else {
            fs.unlinkSync(outputPath);
            reject(new Error('File too small'));
          }
        });

        fileStream.on('error', (err) => {
          fs.unlink(outputPath, () => {});
          reject(err);
        });

        response.on('error', (err) => {
          fs.unlink(outputPath, () => {});
          reject(err);
        });
      });

      request.on('error', (err) => {
        reject(err);
      });

      request.on('timeout', () => {
        request.destroy();
        reject(new Error('Timeout'));
      });
    });
  }

  /**
   * Get headers for URL
   */
  private getHeadersForUrl(url: string): Record<string, string> {
    const baseHeaders = {
      'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
      'Accept': '*/*',
      'Accept-Language': 'en-US,en;q=0.9',
    };

    if (url.includes('tiktok') || url.includes('byteoversea') || url.includes('ibyteimg')) {
      return {
        ...baseHeaders,
        'Referer': 'https://library.tiktok.com/',
        'Origin': 'https://library.tiktok.com',
      };
    }
    
    if (url.includes('google')) {
      return { ...baseHeaders, 'Referer': 'https://adstransparency.google.com/' };
    }
    
    if (url.includes('facebook') || url.includes('fbcdn')) {
      return { ...baseHeaders, 'Referer': 'https://www.facebook.com/ads/library/' };
    }
    
    return baseHeaders;
  }

  private getImageExtension(url: string): string {
    try {
      const urlPath = new URL(url).pathname.toLowerCase();
      if (urlPath.includes('.png')) return 'png';
      if (urlPath.includes('.gif')) return 'gif';
      if (urlPath.includes('.webp')) return 'webp';
    } catch {
      // Ignore
    }
    return 'jpg';
  }

  private sleep(ms: number): Promise<void> {
    return new Promise(resolve => setTimeout(resolve, ms));
  }

  private logProgress(): void {
    const { total, completed, skipped, failed } = this.progress;
    const processed = completed + skipped + failed;
    const percent = total > 0 ? Math.round((processed / total) * 100) : 0;
    
    if (processed % 10 === 0 || processed === total) {
      this.logger.info({ 
        progress: `${processed}/${total} (${percent}%)`,
        completed,
        skipped,
        failed,
      }, 'Download progress');
    }
  }

  getProgress(): DownloadProgress {
    return { ...this.progress };
  }
}
