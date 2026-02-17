import pino, { LoggerOptions } from 'pino';

export const buildLogger = (name: string) => {
  const isDev = process.env.NODE_ENV !== 'production';

  let transport: LoggerOptions['transport'];
  if (isDev && process.env.PINO_PRETTY !== 'false') {
    try {
      // Only enable pretty printing when the optional dependency is available.
      require.resolve('pino-pretty');
      transport = {
        target: 'pino-pretty',
        options: { colorize: true, translateTime: 'SYS:standard' },
      };
    } catch {
      transport = undefined;
    }
  }

  const options: LoggerOptions = {
    name,
    level: process.env.LOG_LEVEL || 'info',
    transport,
  };

  return pino(options);
};

export type AppLogger = ReturnType<typeof buildLogger>;
