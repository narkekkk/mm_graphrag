# TikTok Ads Scraper Plan

## 1. Project & Environment Setup

- Initialize a Node.js + TypeScript workspace (`package.json`, `tsconfig.json`) with Playwright, Crawlee (for queue/proxy helpers), zod/pino, and Prisma (or equivalent) for Postgres access.
- Add tooling: dotenv for secrets, eslint/prettier for consistency, and npm scripts (`dev`, `scrape`, `migrate`).
- Define `.env.example` with TikTok session/cookie placeholders, proxy URLs, and Postgres DSN.

## 2. Input/Config Layer

- Create `src/config/inputSchema.ts` using zod to validate inputs mirroring Apify parameters (`query`, `advertiserName`, `adIds`, `country`, `startDate`, `endDate`, `timezone`, `quickSearch`, `maxPages`).
- Implement `src/config/runtimeConfig.ts` to merge CLI/env arguments and expose runtime flags (e.g., throttling, headless toggle, proxy pool).

## 3. Scraper Engine

- Build `src/scraper/tiktokAdsScraper.ts` leveraging Playwright:
- Handles two flows: (a) search results pagination, (b) direct ad detail fetch for explicit `adIds`.
- Implements quickSearch (search-only fields) vs full detail mode (open each detail card to scrape targeting, impressions, advertiser info).
- Includes adaptive waiters, captcha/popup handling, retry/backoff, rotating proxies/user-agents, and concurrency control via Crawlee request queue.
- Normalize raw data to a `TikTokAd` DTO (`src/types/TikTokAd.ts`) matching Apify output fields.

## 4. Persistence & Monitoring

- Define Prisma schema in `prisma/schema.prisma` with `Ad`, `Advertiser`, `Region`, and join tables to store metadata (impressions range, targeting, assets URLs, timestamps, hash for dedup).
- Implement `src/db/adRepository.ts` with upsert/dedup logic (hash on `adId` + `adStartDate`), and batch insertion from scraper results.
- Add `src/services/exportService.ts` to expose results via CLI (JSON/CSV) and optional REST endpoint (`src/server.ts`) for dashboards.

## 5. CLI Runner & Scheduling

- Create `src/cli/runScraper.ts` that parses args, loads config, kicks scraper, persists ads, and logs stats (counts, new vs existing).
- Provide cron-ready npm script and docs explaining how to schedule runs / integrate with monitoring.

## 6. Testing & Verification

- Add unit tests for config parsing and ad normalization (Vitest/Jest).
- Provide integration test stub (mocks Playwright HTML fixtures) to validate parsing without hitting TikTok.
- Document manual verification steps (Playwright `--headed` run, sample `.env`) in `README.md`.