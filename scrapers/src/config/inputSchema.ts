import { z } from 'zod';

export const inputSchema = z.object({
  query: z
    .string()
    .min(1, 'query should not be empty')
    .describe('Free text query for ads search')
    .optional(),
  advertiserName: z
    .string()
    .min(1, 'advertiserName should not be empty')
    .describe('Filter by advertiser brand name')
    .optional(),
  adIds: z
    .array(z.string().min(1))
    .default([])
    .describe('Direct list of ad ids to crawl'),
  country: z
    .string()
    .min(1)
    .describe('Filter by ISO country code, e.g. US or GB')
    .optional(),
  startDate: z
    .string()
    .describe('ISO start date for ad first seen filter')
    .optional(),
  endDate: z
    .string()
    .describe('ISO end date for ad last seen filter')
    .optional(),
  timezone: z.string().default('UTC'),
  quickSearch: z.boolean().default(true),
  maxPages: z.number().int().min(1).max(1000).default(100),
});

export type InputParams = z.infer<typeof inputSchema>;
