# TikTok Ads Scraper

Playwright + Crawlee scraper for TikTok Ads Creative Center with a Prisma/Postgres sink and JSON/CSV exports.

## Setup

1. Install deps: `npm install` (ensure `node-v20.17.0-darwin-arm64/bin` is on your PATH or use your local Node 20+).
2. Create `.env` from `.env.example` and fill `TIKTOK_SESSION_ID`, `TIKTOK_MS_TOKEN`, and `DATABASE_URL`. Add proxies if you expect throttling.
3. Prime the database: `npm run db:push` (or `npm run migrate` once you add migrations) then `npm run generate` for Prisma client.

## CLI usage

```
npm run scrape -- --query "shoes" --country US --max-pages 2
npm run scrape -- --ad-ids 1234567890 0987654321 --full-details
```

Key flags (env mirrors in parentheses):

- `--query`, `--advertiser`, `--ad-ids`, `--country`, `--start-date`, `--end-date`, `--timezone`
- `--max-pages` (`SCRAPER_MAX_PAGES`) default 5
- `--full-details`/`--quick-search` toggles detail scraping (`SCRAPER_QUICK_SEARCH`)
- `--concurrency` (`SCRAPER_CONCURRENCY`) default 3
- `--proxy` (`TIKTOK_PROXY_URL`) rotate one or more proxy URLs
- `--output` (`SCRAPER_OUTPUTS`) csv/json, saved to `outputDir` (`OUTPUT_DIR`)
- `--no-persist` to skip Postgres writes

Scripts:

- `npm run dev` – headed debug run
- `npm run scrape` – production-style run
- `npm run serve` – lightweight REST endpoint exposing `/ads`
- `npm run lint` / `npm run test` / `npm run coverage`
- `npm run generate` / `npm run db:push` / `npm run migrate`

## Architecture

- **Scraper**: `src/scraper/tiktokAdsScraper.ts` uses PlaywrightCrawler to paginate search or directly hit ad detail pages, with proxy rotation, headless toggle, throttle, and captcha/popup guards.
- **Normalization**: `src/scraper/normalizers.ts` converts raw DOM data into a `TikTokAd` DTO.
- **Persistence**: `prisma/schema.prisma` defines `Ad`, `Advertiser`, `Region`, and the join table; `src/db/adRepository.ts` dedups via a hash of adId + startDate.
- **Exports**: `src/services/exportService.ts` writes JSON/CSV snapshots; `src/server.ts` exposes `/ads` + `/health`.
- **Config**: `src/config/inputSchema.ts` + `runtimeConfig.ts` validate/merge CLI/env settings.

## Manual verification

1. Run headed with a short query: `npm run dev -- --query "coffee" --country US --max-pages 1`.
2. Watch Playwright open Ads Creative Center; confirm your session cookies avoid captcha. Update proxy/cookies if pages stall.
3. Inspect the `output` directory for JSON/CSV and/or check DB inserts:
   - `psql $DATABASE_URL -c "select adid, advertisername, scrapedat from \"Ad\" order by scrapedat desc limit 5;"`
4. Toggle `--full-details` to verify detail-page parsing; ensure throttling/proxies keep the session stable.

## Scheduling

Use cron/systemd to run `npm run scrape` with the needed flags/environment. Example cron entry:

```
PATH=/Users/you/tiktok scraper/node-v20.17.0-darwin-arm64/bin:/usr/local/bin:/usr/bin
0 */6 * * * cd /path/to/tiktok\ scraper && npm run scrape -- --query "winter fashion" --country US >> /var/log/tiktok-scraper.log 2>&1
```

Ensure the environment contains `.env` values (or export them in the cron line) and that Prisma migrations run before scheduling.
