import { BaseAd } from '../types/Ad';

export interface Scraper {
  run(): Promise<BaseAd[]>;
}



