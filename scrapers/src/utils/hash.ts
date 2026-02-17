import crypto from 'crypto';

export const hashKey = (input: string) =>
  crypto.createHash('sha256').update(input).digest('hex');

export const computeAdHash = (adId: string, startDate?: string) =>
  hashKey(`${adId}-${startDate || 'unknown'}`);
