"""
Python wrapper for the Node.js ad scrapers.

Provides a convenient interface to scrape ads from TikTok, Facebook, and Google
using the integrated TypeScript scrapers.

Usage:
    from src.services.scraper_client import AdScraper, Platform
    
    scraper = AdScraper()
    
    # Scrape TikTok ads
    ads = scraper.scrape_tiktok(query="fitness app", country="US", max_pages=10)
    
    # Scrape Facebook ads by page ID
    ads = scraper.scrape_facebook(page_id="123456789", max_pages=50)
    
    # Scrape Google ads
    ads = scraper.scrape_google(advertiser="Nike", max_pages=20)
"""

import json
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

import structlog

logger = structlog.get_logger()


class Platform(str, Enum):
    """Supported scraping platforms."""
    TIKTOK = "tiktok"
    FACEBOOK = "facebook"
    GOOGLE = "google"


@dataclass
class AdAssets:
    """Media assets associated with an ad."""
    video_url: Optional[str] = None
    video_hd_url: Optional[str] = None
    video_sd_url: Optional[str] = None
    image_url: Optional[str] = None
    thumbnail_url: Optional[str] = None


@dataclass
class ScrapedAd:
    """Represents a scraped ad."""
    platform: Platform
    ad_id: str
    advertiser_name: str
    advertiser_id: Optional[str] = None
    headline: Optional[str] = None
    description: Optional[str] = None
    call_to_action: Optional[str] = None
    landing_page_url: Optional[str] = None
    page_url: Optional[str] = None
    regions: List[str] = field(default_factory=list)
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    last_seen: Optional[str] = None
    assets: Optional[AdAssets] = None
    scraped_at: Optional[str] = None
    raw: Optional[Dict[str, Any]] = None
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ScrapedAd":
        """Create ScrapedAd from dictionary."""
        assets_data = data.get("assets", {})
        assets = AdAssets(
            video_url=assets_data.get("videoUrl"),
            video_hd_url=assets_data.get("videoHdUrl"),
            video_sd_url=assets_data.get("videoSdUrl"),
            image_url=assets_data.get("imageUrl"),
            thumbnail_url=assets_data.get("thumbnailUrl"),
        ) if assets_data else None
        
        return cls(
            platform=Platform(data.get("platform", "tiktok").lower()),
            ad_id=data.get("adId", ""),
            advertiser_name=data.get("advertiserName", "Unknown"),
            advertiser_id=data.get("advertiserId"),
            headline=data.get("headline"),
            description=data.get("description"),
            call_to_action=data.get("callToAction"),
            landing_page_url=data.get("landingPageUrl"),
            page_url=data.get("pageUrl"),
            regions=data.get("regions", []),
            start_date=data.get("startDate"),
            end_date=data.get("endDate"),
            last_seen=data.get("lastSeen"),
            assets=assets,
            scraped_at=data.get("scrapedAt"),
            raw=data.get("raw"),
        )


class AdScraper:
    """
    Client for the integrated ad scrapers.
    
    Wraps the Node.js scrapers and provides a Pythonic interface.
    """
    
    def __init__(
        self,
        scrapers_dir: Optional[Path] = None,
        output_dir: Optional[Path] = None,
        headless: bool = True,
        concurrency: int = 3,
        timeout_seconds: int = 600,
    ):
        """
        Initialize the scraper client.
        
        Args:
            scrapers_dir: Path to the scrapers directory (auto-detected if None)
            output_dir: Where to save scraped data (temp dir if None)
            headless: Run browser in headless mode
            concurrency: Number of concurrent browser tabs
            timeout_seconds: Max time for scraping operation
        """
        if scrapers_dir is None:
            # Default: scrapers directory in project root
            self.scrapers_dir = Path(__file__).parent.parent.parent / "scrapers"
        else:
            self.scrapers_dir = Path(scrapers_dir)
        
        if not self.scrapers_dir.exists():
            raise FileNotFoundError(
                f"Scrapers directory not found: {self.scrapers_dir}\n"
                "Run 'cd scrapers && ./setup.sh' to install."
            )
        
        self.output_dir = Path(output_dir) if output_dir else None
        self.headless = headless
        self.concurrency = concurrency
        self.timeout_seconds = timeout_seconds
        
        # Verify Node.js is available
        self._verify_node()
    
    def _verify_node(self):
        """Verify Node.js is installed."""
        try:
            result = subprocess.run(
                ["node", "--version"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode != 0:
                raise RuntimeError("Node.js check failed")
            
            version = result.stdout.strip()
            logger.debug("Node.js version", version=version)
        except FileNotFoundError:
            raise RuntimeError(
                "Node.js is not installed. Please install Node.js 20+ first.\n"
                "https://nodejs.org/"
            )
    
    def scrape_tiktok(
        self,
        query: Optional[str] = None,
        advertiser: Optional[str] = None,
        ad_ids: Optional[List[str]] = None,
        country: str = "US",
        max_pages: int = 5,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> List[ScrapedAd]:
        """
        Scrape ads from TikTok Ads Library.
        
        Args:
            query: Search keyword
            advertiser: Advertiser name to filter by
            ad_ids: Specific ad IDs to scrape
            country: Country code (US, GB, etc.) or "all"
            max_pages: Maximum scroll pages
            start_date: Start date filter (YYYY-MM-DD)
            end_date: End date filter (YYYY-MM-DD)
            
        Returns:
            List of scraped ads
        """
        cmd_args = ["--platform", "tiktok"]
        
        if query:
            cmd_args.extend(["--query", query])
        if advertiser:
            cmd_args.extend(["--advertiser", advertiser])
        if ad_ids:
            cmd_args.extend(["--ad-ids"] + ad_ids)
        if country:
            cmd_args.extend(["--country", country])
        if start_date:
            cmd_args.extend(["--start-date", start_date])
        if end_date:
            cmd_args.extend(["--end-date", end_date])
        
        cmd_args.extend(["--max-pages", str(max_pages)])
        
        return self._run_scraper(cmd_args)
    
    def scrape_facebook(
        self,
        page_id: Optional[str] = None,
        query: Optional[str] = None,
        url: Optional[str] = None,
        country: str = "US",
        max_pages: int = 50,
    ) -> List[ScrapedAd]:
        """
        Scrape ads from Facebook Ads Library.
        
        Args:
            page_id: Facebook Page ID to get all ads from
            query: Search keyword
            url: Full Facebook Ads Library URL
            country: Country code
            max_pages: Maximum scroll pages
            
        Returns:
            List of scraped ads
        """
        cmd_args = ["--platform", "facebook"]
        
        if page_id:
            cmd_args.extend(["--facebook-page-id", page_id])
        elif url:
            cmd_args.extend(["--query", url])
        elif query:
            cmd_args.extend(["--query", query])
        
        if country:
            cmd_args.extend(["--country", country])
        
        cmd_args.extend(["--max-pages", str(max_pages)])
        
        return self._run_scraper(cmd_args)
    
    def scrape_google(
        self,
        advertiser: Optional[str] = None,
        query: Optional[str] = None,
        country: str = "US",
        max_pages: int = 10,
    ) -> List[ScrapedAd]:
        """
        Scrape ads from Google Ads Transparency Center.
        
        Args:
            advertiser: Advertiser name
            query: Search query
            country: Country code
            max_pages: Maximum pages to scrape
            
        Returns:
            List of scraped ads
        """
        cmd_args = ["--platform", "google"]
        
        if advertiser:
            cmd_args.extend(["--advertiser", advertiser])
        elif query:
            cmd_args.extend(["--query", query])
        
        if country:
            cmd_args.extend(["--country", country])
        
        cmd_args.extend(["--max-pages", str(max_pages)])
        
        return self._run_scraper(cmd_args)
    
    def _run_scraper(self, extra_args: List[str]) -> List[ScrapedAd]:
        """Run the Node.js scraper with given arguments."""
        # Create temp output directory if not specified
        if self.output_dir:
            output_dir = self.output_dir
            output_dir.mkdir(parents=True, exist_ok=True)
        else:
            output_dir = Path(tempfile.mkdtemp(prefix="scraper_"))
        
        # Build command
        cmd = [
            "npx", "tsx", "src/cli/runScraper.ts",
            "--output-dir", str(output_dir),
            "--output", "json",
            "--no-persist",
            "--concurrency", str(self.concurrency),
        ]
        
        if self.headless:
            cmd.append("--headless")
        else:
            cmd.append("--headed")
        
        cmd.extend(extra_args)
        
        logger.info("Running scraper", cmd=" ".join(cmd[:6]) + "...")
        
        try:
            result = subprocess.run(
                cmd,
                cwd=str(self.scrapers_dir),
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
            
            if result.returncode != 0:
                logger.error("Scraper failed", stderr=result.stderr[:500])
                raise RuntimeError(f"Scraper failed: {result.stderr[:200]}")
            
            logger.debug("Scraper output", stdout=result.stdout[:200])
            
        except subprocess.TimeoutExpired:
            logger.warning("Scraper timeout", timeout=self.timeout_seconds)
        
        # Load results
        return self._load_results(output_dir)
    
    def _load_results(self, output_dir: Path) -> List[ScrapedAd]:
        """Load scraped ads from output directory."""
        json_files = list(output_dir.glob("ads-*.json"))
        
        if not json_files:
            json_files = list(output_dir.glob("*.json"))
        
        if not json_files:
            logger.warning("No JSON results found", path=str(output_dir))
            return []
        
        # Get most recent file
        latest_file = max(json_files, key=lambda f: f.stat().st_mtime)
        logger.info("Loading results", file=latest_file.name)
        
        with open(latest_file) as f:
            data = json.load(f)
        
        # Handle different formats
        if isinstance(data, list):
            ads_data = data
        elif isinstance(data, dict) and "ads" in data:
            ads_data = data["ads"]
        else:
            ads_data = [data]
        
        ads = [ScrapedAd.from_dict(ad) for ad in ads_data]
        logger.info("Loaded ads", count=len(ads))
        
        return ads


def get_scraper(**kwargs) -> AdScraper:
    """Factory function to get a scraper instance."""
    return AdScraper(**kwargs)
