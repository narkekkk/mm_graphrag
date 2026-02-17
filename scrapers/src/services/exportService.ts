import fs from 'fs/promises';
import path from 'path';

import { BaseAd } from '../types/Ad';
import { nowIso } from '../utils/time';

export interface ExportOptions {
  outputDir: string;
  formats: Array<'json' | 'csv'>;
}

const defaultColumns = [
  'platform',
  'adId',
  'advertiserName',
  'headline',
  'description',
  'landingPageUrl',
  'pageUrl',
  'impressionsLabel',
  'impressionsMin',
  'impressionsMax',
  'startDate',
  'endDate',
  'regions',
];

const toCsv = (ads: BaseAd[], columns = defaultColumns) => {
  const header = columns.join(',');
  const rows = ads.map((ad) =>
    columns
      .map((col) => {
        const value = (() => {
          switch (col) {
            case 'impressionsLabel':
              return ad.impressions?.label;
            case 'impressionsMin':
              return ad.impressions?.min;
            case 'impressionsMax':
              return ad.impressions?.max;
            case 'regions':
              return ad.regions.join('|');
            default:
              return (ad as unknown as Record<string, unknown>)[col];
          }
        })();

        if (value === undefined || value === null) return '';
        const stringified =
          typeof value === 'string' ? value : JSON.stringify(value);
        return `"${stringified.replace(/"/g, '""')}"`;
      })
      .join(','),
  );

  return [header, ...rows].join('\n');
};

export const exportResults = async (
  ads: BaseAd[],
  { outputDir, formats }: ExportOptions,
) => {
  if (!ads.length) return;

  await fs.mkdir(outputDir, { recursive: true });
  const suffix = nowIso()?.replace(/[:]/g, '-').replace(/\.\d+Z$/, '') || 'export';

  if (formats.includes('json')) {
    const jsonPath = path.join(outputDir, `ads-${suffix}.json`);
    await fs.writeFile(jsonPath, JSON.stringify(ads, null, 2), 'utf8');
  }

  if (formats.includes('csv')) {
    const csvPath = path.join(outputDir, `ads-${suffix}.csv`);
    await fs.writeFile(csvPath, toCsv(ads), 'utf8');
  }
};
