import fs from 'fs';
import path from 'path';

import { GoogleGenerativeAI, Part } from '@google/generative-ai';
import pLimit from 'p-limit';

import { CreativeFile, AdDescription, AnalysisProgress } from '../types/Embedding';
import { AppLogger, buildLogger } from '../utils/logger';

const GEMINI_MODEL = 'gemini-2.0-flash';

const ANALYSIS_PROMPT = `Analyze this advertisement creative and provide a standardized description.

Focus on:
1. **Visual Content**: What is shown in the video/image (people, products, scenes, actions)
2. **Style**: Visual style, colors, aesthetics, production quality
3. **Message**: The main message or value proposition being communicated
4. **Call to Action**: Any visible CTA or implied action
5. **Product/Service**: What product or service is being advertised
6. **Target Audience**: Who this ad appears to target
7. **Emotion/Tone**: The emotional appeal (excitement, trust, urgency, etc.)

Provide a concise, structured description in 2-4 sentences that captures the essence of this ad creative.
Be specific and descriptive to enable clustering similar ads together.

Response format: Just the description text, no headers or bullet points.`;

export interface AnalyzerOptions {
  concurrency: number;
  apiKey: string;
}

export class CreativeAnalyzer {
  private logger: AppLogger;
  private genAI: GoogleGenerativeAI;
  private progress: AnalysisProgress = {
    total: 0,
    completed: 0,
    failed: 0,
    cached: 0,
  };

  constructor(apiKey: string) {
    this.logger = buildLogger('creative-analyzer');
    this.genAI = new GoogleGenerativeAI(apiKey);
  }

  /**
   * Analyze all creatives and generate descriptions
   */
  async analyzeAll(
    creatives: CreativeFile[],
    options: AnalyzerOptions,
    existingDescriptions?: Map<string, AdDescription>
  ): Promise<AdDescription[]> {
    const { concurrency } = options;

    this.progress.total = creatives.length;
    this.logger.info({ total: creatives.length, concurrency }, 'Starting creative analysis with Gemini 2.5 Flash');

    const limit = pLimit(concurrency);
    const results = await Promise.allSettled(
      creatives.map(creative =>
        limit(async () => {
          // Check cache
          if (existingDescriptions?.has(creative.adHash)) {
            this.progress.cached++;
            this.logProgress();
            return existingDescriptions.get(creative.adHash)!;
          }

          try {
            const description = await this.analyzeCreative(creative);
            this.progress.completed++;
            this.logProgress();
            return description;
          } catch (error) {
            this.progress.failed++;
            this.logProgress();
            const err = error as Error;
            this.logger.warn({ adId: creative.adId, error: err.message }, 'Analysis failed');
            return null;
          }
        })
      )
    );

    // Filter successful analyses
    const descriptions: AdDescription[] = [];
    for (const result of results) {
      if (result.status === 'fulfilled' && result.value) {
        descriptions.push(result.value);
      }
    }

    this.logger.info({
      total: this.progress.total,
      completed: this.progress.completed,
      cached: this.progress.cached,
      failed: this.progress.failed,
    }, 'Analysis complete');

    return descriptions;
  }

  /**
   * Analyze a single creative with Gemini
   */
  private async analyzeCreative(creative: CreativeFile): Promise<AdDescription> {
    const model = this.genAI.getGenerativeModel({ model: GEMINI_MODEL });

    // Read file and convert to base64
    const fileBuffer = fs.readFileSync(creative.localPath);
    const base64Data = fileBuffer.toString('base64');
    
    // Determine MIME type
    const mimeType = this.getMimeType(creative);

    const filePart: Part = {
      inlineData: {
        data: base64Data,
        mimeType,
      },
    };

    this.logger.debug({ adId: creative.adId, type: creative.type, mimeType }, 'Sending to Gemini');

    const result = await model.generateContent([
      { text: ANALYSIS_PROMPT },
      filePart,
    ]);

    const response = result.response;
    const description = response.text().trim();

    if (!description) {
      throw new Error('Empty response from Gemini');
    }

    this.logger.debug({ adId: creative.adId, descLength: description.length }, 'Analysis complete');

    return {
      adId: creative.adId,
      adHash: creative.adHash,
      description,
      creativeType: creative.type,
      processedAt: new Date().toISOString(),
    };
  }

  /**
   * Get MIME type for creative file
   */
  private getMimeType(creative: CreativeFile): string {
    if (creative.type === 'video') {
      return 'video/mp4';
    }

    const ext = path.extname(creative.localPath).toLowerCase();
    switch (ext) {
      case '.png':
        return 'image/png';
      case '.gif':
        return 'image/gif';
      case '.webp':
        return 'image/webp';
      default:
        return 'image/jpeg';
    }
  }

  /**
   * Log progress
   */
  private logProgress(): void {
    const { total, completed, cached, failed } = this.progress;
    const processed = completed + cached + failed;
    const percent = total > 0 ? Math.round((processed / total) * 100) : 0;
    
    if (processed % 5 === 0 || processed === total) {
      this.logger.info({ 
        progress: `${processed}/${total} (${percent}%)`,
        completed,
        cached,
        failed,
      }, 'Analysis progress');
    }
  }

  /**
   * Get analysis stats
   */
  getProgress(): AnalysisProgress {
    return { ...this.progress };
  }
}

