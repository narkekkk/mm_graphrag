import http, { Server } from 'http';

import dotenv from 'dotenv';

import { AdRepository } from './db/adRepository';
import { buildLogger } from './utils/logger';

dotenv.config();

const logger = buildLogger('server');
const repository = new AdRepository();

let server: Server | null = null;

/**
 * Graceful shutdown handler
 */
const shutdown = async (signal?: string) => {
  logger.info({ signal }, 'Shutting down server...');

  try {
    // Close HTTP server
    if (server) {
      await new Promise<void>((resolve) => {
        server!.close(() => {
          logger.info('HTTP server closed');
          resolve();
        });
      });
    }

    // Close database connection
    await repository.close();
    logger.info('Database connection closed');
  } catch (error) {
    logger.error({ error }, 'Error during shutdown');
  }

  logger.info('Shutdown complete');
  process.exit(0);
};

// Register shutdown handlers
process.on('SIGINT', () => shutdown('SIGINT'));
process.on('SIGTERM', () => shutdown('SIGTERM'));

export const startServer = (port = Number(process.env.PORT) || 4000) => {
  server = http.createServer(async (req, res) => {
    // Set JSON content type for all responses
    res.setHeader('Content-Type', 'application/json');

    try {
      if (!req.url) {
        res.statusCode = 400;
        return res.end(JSON.stringify({ error: 'Missing url' }));
      }

      // Health check endpoint with database connectivity check
      if (req.url.startsWith('/health')) {
        try {
          // Verify database connection by executing a simple query
          await repository.listRecent(1);
          res.statusCode = 200;
          return res.end(
            JSON.stringify({
              status: 'ok',
              db: 'connected',
              timestamp: new Date().toISOString(),
            }),
          );
        } catch (dbError) {
          logger.warn({ error: dbError }, 'Health check: database unavailable');
          res.statusCode = 503;
          return res.end(
            JSON.stringify({
              status: 'degraded',
              db: 'disconnected',
              timestamp: new Date().toISOString(),
            }),
          );
        }
      }

      // Ads listing endpoint
      if (req.url.startsWith('/ads')) {
        try {
          const recent = await repository.listRecent(100);
          res.statusCode = 200;
          return res.end(JSON.stringify({ count: recent.length, ads: recent }));
        } catch (dbError) {
          logger.error({ error: dbError }, 'Failed to fetch ads');
          res.statusCode = 503;
          return res.end(
            JSON.stringify({
              error: 'Database unavailable',
              message: 'Could not fetch ads at this time',
            }),
          );
        }
      }

      // 404 for unknown routes
      res.statusCode = 404;
      return res.end(JSON.stringify({ error: 'Not found' }));
    } catch (error) {
      // Catch-all error handler
      logger.error({ error, url: req.url, method: req.method }, 'Request handler error');
      res.statusCode = 500;
      return res.end(JSON.stringify({ error: 'Internal server error' }));
    }
  });

  server.listen(port, () => {
    logger.info({ port }, `Server listening on http://localhost:${port}`);
  });

  // Handle server errors
  server.on('error', (error) => {
    logger.error({ error }, 'Server error');
    shutdown('SERVER_ERROR');
  });

  return server;
};

if (require.main === module) {
  startServer();
}
