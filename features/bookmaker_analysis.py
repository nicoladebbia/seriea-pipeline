#!/usr/bin/env python3
"""The books side by side: the 1X2 price of each group of bookmakers, de-vigged.

Per match: the sharp books' mean probability (Pinnacle, BetCRIS, Matchbook, the
exchanges), the recreational books', every book's, and the largest gap between
the first two (`divergence`, with the gap per outcome beside it).

Numbers and no verdict (2026-12-07). The entry also said which way "the sharps
lean" (a gap above 2 points), called a gap above 3 points "actionable" and
listed the books more than 5 points from the consensus. Measured on the 2,477
matches since 2019-20 with Pinnacle's closing price and the market average:
the two are the same forecast (log-loss 0.9634 against 0.9635, z -0.5), the
largest gap on any outcome is half a point at the median and above 2 points on
0.2% of matches, and where Pinnacle stood more than a point above the average
(139 outcomes) that outcome landed 2 points above the average's price, z +0.5.
The labels' readers (a typed "market intelligence" score and a stake
multiplier) were deleted the same day.

Reads: data/upcoming/odds_bookmakers.json (per-bookmaker prices)
Writes: data/upcoming/bookmaker_analysis.json
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import DATA_DIR, atomic_write_json
from scripts.utils.match_timing import now_utc

log = logging.getLogger(__name__)

# Bookmaker classification registry
# Sharp books: low margin (2-3%), fast line movement, professional bettors welcome
SHARP_BOOKMAKERS = {
    "Pinnacle": {"tier": "sharp", "typical_margin": 0.02},
    "BetCRIS": {"tier": "sharp", "typical_margin": 0.025},
    "Matchbook": {"tier": "sharp", "typical_margin": 0.02},
    "Betfair Exchange": {"tier": "sharp", "typical_margin": 0.02},
    "Betfair": {"tier": "sharp", "typical_margin": 0.025},
    "Smarkets": {"tier": "sharp", "typical_margin": 0.02},
}

# Soft books: higher margin (6-11%), limit winning accounts, recreational bettors
SOFT_BOOKMAKERS = {
    "bet365": {"tier": "soft", "typical_margin": 0.07},
    "Bet365": {"tier": "soft", "typical_margin": 0.07},
    "William Hill": {"tier": "soft", "typical_margin": 0.06},
    "Unibet": {"tier": "soft", "typical_margin": 0.06},
    "Betway": {"tier": "soft", "typical_margin": 0.06},
    "1xBet": {"tier": "soft", "typical_margin": 0.08},
    "888sport": {"tier": "soft", "typical_margin": 0.07},
    "Ladbrokes": {"tier": "soft", "typical_margin": 0.06},
    "Coral": {"tier": "soft", "typical_margin": 0.06},
    "Paddy Power": {"tier": "soft", "typical_margin": 0.06},
    "BetVictor": {"tier": "soft", "typical_margin": 0.06},
    "BoyleSports": {"tier": "soft", "typical_margin": 0.07},
    "Betfred": {"tier": "soft", "typical_margin": 0.07},
    "SNAI": {"tier": "soft", "typical_margin": 0.08},
    "Lottomatica": {"tier": "soft", "typical_margin": 0.08},
    "Eurobet": {"tier": "soft", "typical_margin": 0.07},
    "Sisal": {"tier": "soft", "typical_margin": 0.08},
    "Betsson": {"tier": "soft", "typical_margin": 0.06},
    "LeoVegas": {"tier": "soft", "typical_margin": 0.07},
}

# Mid-tier books: moderate margin, somewhat sharp-tolerant
MID_BOOKMAKERS = {
    "DraftKings": {"tier": "mid", "typical_margin": 0.05},
    "FanDuel": {"tier": "mid", "typical_margin": 0.05},
    "BetMGM": {"tier": "mid", "typical_margin": 0.05},
    "Caesars": {"tier": "mid", "typical_margin": 0.05},
    "PointsBet": {"tier": "mid", "typical_margin": 0.05},
    "BetRivers": {"tier": "mid", "typical_margin": 0.05},
    "Marathon Bet": {"tier": "mid", "typical_margin": 0.04},
    "Marathonbet": {"tier": "mid", "typical_margin": 0.04},
    "Coolbet": {"tier": "mid", "typical_margin": 0.04},
    "Nordicbet": {"tier": "mid", "typical_margin": 0.05},
}


def _to_vig_free(home: float, draw: float, away: float) -> Dict[str, float]:
    """Convert decimal odds to vig-free implied probabilities."""
    if home <= 1.0 or draw <= 1.0 or away <= 1.0:
        return {}
    raw_h = 1.0 / home
    raw_d = 1.0 / draw
    raw_a = 1.0 / away
    total = raw_h + raw_d + raw_a
    if total <= 0:
        return {}
    return {
        "prob_H": raw_h / total,
        "prob_D": raw_d / total,
        "prob_A": raw_a / total,
        "margin": round((total - 1.0) * 100, 2),
    }


class BookmakerAnalyzer:
    """Analyzes per-bookmaker odds for sharp/soft divergence."""

    def __init__(self):
        self.bookmaker_data = {}  # match -> {h2h: [{bookmaker, home, draw, away}]}
        self.analysis = {}  # match -> analysis result
        self.unreadable = False  # the price file is on disk and could not be read

    def load(self, path: Path = None) -> bool:
        """Load per-bookmaker odds data."""
        if path is None:
            path = DATA_DIR / "upcoming" / "odds_bookmakers.json"

        self.unreadable = False
        if not path.exists():
            log.info(f"No per-book prices at {path}")
            return False

        try:
            with open(path) as f:
                data = json.load(f)
            self.bookmaker_data = data.get("matches") or {}
        except (OSError, ValueError, AttributeError) as e:
            # on disk and not usable: say so, and say it is not "no prices"
            self.unreadable = True
            log.error(f"Per-book prices at {path} cannot be read: {e}")
            return False
        log.info(f"Loaded bookmaker data for {len(self.bookmaker_data)} matches")
        return bool(self.bookmaker_data)

    def classify_bookmakers(self, bookmakers: List[Dict]) -> Dict[str, List[Dict]]:
        """Split bookmaker entries into sharp/mid/soft/unknown tiers."""
        classified = {"sharp": [], "mid": [], "soft": [], "unknown": []}
        for entry in bookmakers:
            name = entry.get("bookmaker", "")
            if name in SHARP_BOOKMAKERS:
                classified["sharp"].append(entry)
            elif name in MID_BOOKMAKERS:
                classified["mid"].append(entry)
            elif name in SOFT_BOOKMAKERS:
                classified["soft"].append(entry)
            else:
                classified["unknown"].append(entry)
        return classified

    def compute_sharp_consensus(self, bookmakers: List[Dict]) -> Optional[Dict[str, float]]:
        """Compute weighted vig-free average from sharp bookmakers."""
        classified = self.classify_bookmakers(bookmakers)
        sharp = classified["sharp"]
        if not sharp:
            return None

        total_weight = 0.0
        prob_H, prob_D, prob_A = 0.0, 0.0, 0.0

        for entry in sharp:
            probs = _to_vig_free(entry.get("home", 0), entry.get("draw", 0), entry.get("away", 0))
            if not probs:
                continue
            # Weight by inverse margin (lower margin = more weight)
            margin = max(probs["margin"], 0.5) / 100.0
            w = 1.0 / margin
            prob_H += w * probs["prob_H"]
            prob_D += w * probs["prob_D"]
            prob_A += w * probs["prob_A"]
            total_weight += w

        if total_weight == 0:
            return None

        return {
            "prob_H": prob_H / total_weight,
            "prob_D": prob_D / total_weight,
            "prob_A": prob_A / total_weight,
            "source_count": len(sharp),
        }

    def compute_soft_consensus(self, bookmakers: List[Dict]) -> Optional[Dict[str, float]]:
        """Compute weighted vig-free average from soft bookmakers."""
        classified = self.classify_bookmakers(bookmakers)
        soft = classified["soft"]
        if not soft:
            return None

        total_weight = 0.0
        prob_H, prob_D, prob_A = 0.0, 0.0, 0.0

        for entry in soft:
            probs = _to_vig_free(entry.get("home", 0), entry.get("draw", 0), entry.get("away", 0))
            if not probs:
                continue
            w = 1.0  # Equal weight for soft books
            prob_H += w * probs["prob_H"]
            prob_D += w * probs["prob_D"]
            prob_A += w * probs["prob_A"]
            total_weight += w

        if total_weight == 0:
            return None

        return {
            "prob_H": prob_H / total_weight,
            "prob_D": prob_D / total_weight,
            "prob_A": prob_A / total_weight,
            "source_count": len(soft),
        }

    def compute_market_consensus(self, bookmakers: List[Dict]) -> Optional[Dict[str, float]]:
        """Compute overall market consensus from all bookmakers."""
        if not bookmakers:
            return None

        total = 0.0
        prob_H, prob_D, prob_A = 0.0, 0.0, 0.0

        for entry in bookmakers:
            probs = _to_vig_free(entry.get("home", 0), entry.get("draw", 0), entry.get("away", 0))
            if not probs:
                continue
            prob_H += probs["prob_H"]
            prob_D += probs["prob_D"]
            prob_A += probs["prob_A"]
            total += 1.0

        if total == 0:
            return None

        return {
            "prob_H": prob_H / total,
            "prob_D": prob_D / total,
            "prob_A": prob_A / total,
            "source_count": int(total),
        }

    def compute_sharp_soft_divergence(
        self, sharp: Dict[str, float], soft: Dict[str, float]
    ) -> Dict[str, float]:
        """The sharp books' probability minus the recreational books', per outcome,
        and the largest of the three in absolute value."""
        div_H = sharp["prob_H"] - soft["prob_H"]
        div_D = sharp["prob_D"] - soft["prob_D"]
        div_A = sharp["prob_A"] - soft["prob_A"]

        max_div = max(abs(div_H), abs(div_D), abs(div_A))

        return {
            "home_divergence": round(div_H, 4),
            "draw_divergence": round(div_D, 4),
            "away_divergence": round(div_A, 4),
            "max_divergence": round(max_div, 4),
        }

    def analyze_match(self, match_key: str) -> Dict:
        """Run full bookmaker analysis for a match."""
        match_data = self.bookmaker_data.get(match_key, {})
        h2h_bookmakers = match_data.get("h2h", [])

        result = {
            "match": match_key,
            "bookmakers_total": len(h2h_bookmakers),
            "sharp_consensus": None,
            "soft_consensus": None,
            "market_consensus": None,
            "divergence": None,
            "has_sharp_data": False,
        }

        if not h2h_bookmakers:
            return result

        classified = self.classify_bookmakers(h2h_bookmakers)
        result["sharp_count"] = len(classified["sharp"])
        result["soft_count"] = len(classified["soft"])
        result["mid_count"] = len(classified["mid"])
        result["unknown_count"] = len(classified["unknown"])

        # Market consensus (all bookmakers)
        market = self.compute_market_consensus(h2h_bookmakers)
        if market:
            result["market_consensus"] = {
                "prob_H": round(market["prob_H"], 4),
                "prob_D": round(market["prob_D"], 4),
                "prob_A": round(market["prob_A"], 4),
            }

        # Sharp consensus
        sharp = self.compute_sharp_consensus(h2h_bookmakers)
        if sharp:
            result["has_sharp_data"] = True
            result["sharp_consensus"] = {
                "prob_H": round(sharp["prob_H"], 4),
                "prob_D": round(sharp["prob_D"], 4),
                "prob_A": round(sharp["prob_A"], 4),
                "source_count": sharp["source_count"],
            }

        # Soft consensus
        soft = self.compute_soft_consensus(h2h_bookmakers)
        if soft:
            result["soft_consensus"] = {
                "prob_H": round(soft["prob_H"], 4),
                "prob_D": round(soft["prob_D"], 4),
                "prob_A": round(soft["prob_A"], 4),
                "source_count": soft["source_count"],
            }

        # Divergence
        if sharp and soft:
            div = self.compute_sharp_soft_divergence(sharp, soft)
            result["divergence"] = round(div["max_divergence"], 4)
            result["divergence_detail"] = {
                "home": round(div["home_divergence"], 4),
                "draw": round(div["draw_divergence"], 4),
                "away": round(div["away_divergence"], 4),
            }

        return result

    def analyze_all(self) -> Dict:
        """Analyze all matches and return results."""
        results = {}
        for match_key in self.bookmaker_data:
            r = self.analyze_match(match_key)
            if isinstance(r, dict):
                r.setdefault("league", "serie_a")
            results[match_key] = r

        self.analysis = results
        return results

    def save(self, path: Path = None) -> Path:
        """Save analysis to JSON."""
        if path is None:
            path = DATA_DIR / "upcoming" / "bookmaker_analysis.json"

        path.parent.mkdir(parents=True, exist_ok=True)

        output = {
            "analyzed_at": now_utc().isoformat(),
            "matches": self.analysis,
            "summary": {
                "total_matches": len(self.analysis),
                "with_sharp_data": sum(1 for m in self.analysis.values() if m.get("has_sharp_data")),
            },
        }

        atomic_write_json(path, output, indent=2)
        log.info(f"Saved bookmaker analysis: {output['summary']}")
        return path


def run_bookmaker_analysis() -> Dict:
    """Put the books side by side and write the file. Returns the analysis.

    No per-book prices on file is a result too, and it is written (an empty
    `matches`): until 2026-12-07 the run returned without writing, so the file
    went on showing the books of an earlier price list beside today's odds, and
    every rule that asks "is the comparison behind the odds?" (the dashboard's
    loop, the incremental run) was told yes again at every look. A price file
    that is on disk and cannot be read is another thing: the comparison on file
    is left as it is and the ERROR above names the file.
    """
    analyzer = BookmakerAnalyzer()
    if not analyzer.load():
        if not analyzer.unreadable:
            analyzer.analysis = {}
            analyzer.save()
        return {}

    results = analyzer.analyze_all()
    analyzer.save()
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    results = run_bookmaker_analysis()
    if results:
        for match, data in results.items():
            div = data.get("divergence", 0) or 0
            print(f"  {match}: {data.get('bookmakers_total', 0)} books, largest sharp-recreational gap {div:.3f}")
