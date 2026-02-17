import { DateTime } from 'luxon';

export const toISO = (value?: string, timezone = 'UTC') => {
  if (!value) return undefined;
  const dt = DateTime.fromISO(value, { zone: timezone });
  if (!dt.isValid) return undefined;
  return dt.toUTC().toISO();
};

export const nowIso = () => DateTime.utc().toISO();

export const parseImpressionRange = (label: string) => {
  const cleaned = label.replace(/[, ]/g, '');
  const rangeMatch = cleaned.match(/(\d+)(?:-(\d+))?/);

  if (!rangeMatch) {
    return { label };
  }

  const min = Number.parseInt(rangeMatch[1], 10);
  const max = rangeMatch[2] ? Number.parseInt(rangeMatch[2], 10) : undefined;
  return { label, min, max };
};
