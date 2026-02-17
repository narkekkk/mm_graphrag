import { Prisma, PrismaClient, Platform } from '@prisma/client';

import { BaseAd } from '../types/Ad';
import { computeAdHash } from '../utils/hash';
import { AppLogger, buildLogger } from '../utils/logger';

const prisma = new PrismaClient();

export class AdRepository {
  private logger: AppLogger;

  constructor() {
    this.logger = buildLogger('ad-repository');
  }

  async upsertAds(ads: BaseAd[]) {
    if (!ads.length) {
      return { created: 0, updated: 0, records: [] };
    }

    const hashes = ads.map((ad) => ad.hash ?? computeAdHash(ad.adId, ad.startDate));
    const existing = await prisma.ad.findMany({
      where: { adHash: { in: hashes } },
      select: { adHash: true },
    });
    const existingSet = new Set(existing.map((item) => item.adHash));

    const operations = ads.map((ad) => this.buildUpsert(ad));
    const result = await prisma.$transaction(operations);

    const created = hashes.filter((hash) => !existingSet.has(hash)).length;
    const updated = result.length - created;

    this.logger.info(
      { created, updated, total: result.length },
      'Ads persisted with upsert/dedup logic',
    );
    return { created, updated, records: result };
  }

  async listRecent(limit = 50) {
    return prisma.ad.findMany({
      take: limit,
      orderBy: { scrapedAt: 'desc' },
      include: { advertiser: true, adRegions: { include: { region: true } } },
    });
  }

  async close() {
    await prisma.$disconnect();
  }

  private buildUpsert(ad: BaseAd) {
    const hash = ad.hash ?? computeAdHash(ad.adId, ad.startDate);

    const regionCreates = this.buildRegionRel(ad.regions);
    const advertiserRel = ad.advertiserName
      ? {
          connectOrCreate: {
            where: { name: ad.advertiserName },
            create: {
              name: ad.advertiserName,
              externalId: ad.advertiserId || undefined,
            },
          },
        }
      : undefined;

    const data: Prisma.AdCreateInput = {
      platform: ad.platform as Platform,
      adId: ad.adId,
      adHash: hash,
      advertiserName: ad.advertiserName,
      advertiserId: ad.advertiserId,
      headline: ad.headline,
      description: ad.description,
      callToAction: ad.callToAction,
      profileImageUrl: ad.profileImageUrl,
      landingPageUrl: ad.landingPageUrl,
      pageUrl: ad.pageUrl,
      impressionsLabel: ad.impressions?.label,
      impressionsMin: ad.impressions?.min,
      impressionsMax: ad.impressions?.max,
      startDate: ad.startDate ? new Date(ad.startDate) : undefined,
      endDate: ad.endDate ? new Date(ad.endDate) : undefined,
      lastSeen: ad.lastSeen ? new Date(ad.lastSeen) : undefined,
      quickSearch: ad.quickSearch,
      stats: ad.stats as Prisma.InputJsonValue | undefined,
      targeting: ad.targeting as Prisma.InputJsonValue | undefined,
      assets: ad.assets as Prisma.InputJsonValue | undefined,
      scrapedAt: ad.scrapedAt ? new Date(ad.scrapedAt) : new Date(),
      advertiser: advertiserRel,
      adRegions: { create: regionCreates },
    };

    return prisma.ad.upsert({
      where: { adHash: hash },
      create: data,
      update: {
        ...data,
        adHash: hash,
        adRegions: {
          deleteMany: {},
          create: regionCreates,
        },
      },
    });
  }

  private buildRegionRel(
    regions: string[],
  ): Prisma.AdRegionCreateWithoutAdInput[] {
    const unique = Array.from(new Set(regions.filter(Boolean)));
    return unique.map((code) => ({
      region: {
        connectOrCreate: {
          where: { code },
          create: { code },
        },
      },
    }));
  }
}
