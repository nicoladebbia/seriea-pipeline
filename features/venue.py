"""Venue features: what is known about the ground before anyone turns up.

Travel distance for the away side, altitude difference, the home ground's
capacity. All of it comes from one table kept by hand, ``SERIE_A_STADIUMS``.
A club the table does not hold gets blanks, never 0 km.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def _ground(name: str, city: str, capacity: int, altitude_m: int, lat: float, lon: float) -> dict:
    return {"name": name, "city": city, "capacity": capacity, "altitude_m": altitude_m, "lat": lat, "lon": lon}


# The ground of every club in the Serie A record since 2005-06.
#
#   capacity    the stadium's stated capacity. For the 23 clubs added on
#               2026-12-04 it is the figure of the Wikipedia stadium article
#               (en or it) read that day: today's number, not each season's.
#               Livorno held 19,238 in 2013-14 and holds 14,267 now. Cremonese
#               is the least certain: 16,003 in the infobox, 14,834 after a
#               later cut described in the same article.
#   altitude_m  ground elevation at the coordinates. The 23 clubs added on
#               2026-12-04 and Atalanta carry the Open-Meteo elevation model's
#               reading (a 90 m surface model, about +-15 m at a stadium). The
#               others were checked against it that day and are within 30 m.
#               Atalanta read 352 until then; the model says 265.
#   lat / lon   the stadium. Each was checked to lie within 7 km of the centre
#               of its city.
#
# A club plays where its latest Serie A season was played: Carpi is in Modena.
# ``tests/test_venue_features.py`` fails on the match record until a promoted
# club gets its line here.
SERIE_A_STADIUMS: dict[str, dict] = {
    "Inter": _ground("San Siro", "Milan", 75923, 122, 45.478, 9.124),
    "Milan": _ground("San Siro", "Milan", 75923, 122, 45.478, 9.124),
    "Juventus": _ground("Allianz Stadium", "Turin", 41507, 239, 45.110, 7.641),
    "Napoli": _ground("Diego Armando Maradona", "Naples", 54726, 5, 40.828, 14.193),
    "Roma": _ground("Stadio Olimpico", "Rome", 72698, 18, 41.934, 12.455),
    "Lazio": _ground("Stadio Olimpico", "Rome", 72698, 18, 41.934, 12.455),
    "Atalanta": _ground("Gewiss Stadium", "Bergamo", 24950, 265, 45.709, 9.681),
    "Fiorentina": _ground("Artemio Franchi", "Florence", 43147, 50, 43.781, 11.282),
    "Bologna": _ground("Renato Dall'Ara", "Bologna", 36462, 54, 44.492, 11.310),
    "Torino": _ground("Stadio Olimpico Grande Torino", "Turin", 27994, 239, 45.042, 7.650),
    "Udinese": _ground("Dacia Arena", "Udine", 25144, 113, 46.082, 13.200),
    "Genoa": _ground("Luigi Ferraris", "Genoa", 36599, 19, 44.416, 8.952),
    "Sampdoria": _ground("Luigi Ferraris", "Genoa", 36599, 19, 44.416, 8.952),
    "Cagliari": _ground("Unipol Domus", "Cagliari", 16416, 4, 39.200, 9.137),
    "Sassuolo": _ground("Mapei Stadium", "Reggio Emilia", 23717, 58, 44.714, 10.650),
    "Empoli": _ground("Stadio Carlo Castellani", "Empoli", 16284, 28, 43.726, 10.946),
    "Verona": _ground("Stadio Bentegodi", "Verona", 39211, 59, 45.435, 10.969),
    "Hellas Verona": _ground("Stadio Bentegodi", "Verona", 39211, 59, 45.435, 10.969),
    "Lecce": _ground("Via del Mare", "Lecce", 40670, 49, 40.355, 18.190),
    "Monza": _ground("U-Power Stadium", "Monza", 16917, 162, 45.584, 9.280),
    "Parma": _ground("Stadio Tardini", "Parma", 22352, 55, 44.795, 10.339),
    "Venezia": _ground("Stadio Penzo", "Venice", 11150, 1, 45.432, 12.377),
    "Como": _ground("Stadio Sinigaglia", "Como", 13602, 201, 45.819, 9.069),
    # added 2026-12-04: every other club of the record since 2005-06
    "Frosinone": _ground("Stadio Benito Stirpe", "Frosinone", 16227, 181, 41.634, 13.322),
    "Salernitana": _ground("Stadio Arechi", "Salerno", 29739, 5, 40.645, 14.824),
    "Spezia": _ground("Stadio Alberto Picco", "La Spezia", 11466, 7, 44.102, 9.809),
    "SPAL": _ground("Stadio Paolo Mazza", "Ferrara", 16134, 14, 44.840, 11.608),
    "Benevento": _ground("Stadio Ciro Vigorito", "Benevento", 16867, 125, 41.116, 14.781),
    "Crotone": _ground("Stadio Ezio Scida", "Crotone", 16547, 9, 39.079, 17.117),
    "Chievo": _ground("Stadio Bentegodi", "Verona", 39211, 59, 45.435, 10.969),
    "Cremonese": _ground("Stadio Giovanni Zini", "Cremona", 16003, 46, 45.140, 10.035),
    "Brescia": _ground("Stadio Mario Rigamonti", "Brescia", 16002, 173, 45.571, 10.237),
    "Pisa": _ground("Arena Garibaldi", "Pisa", 12508, 2, 43.725, 10.400),
    "Pescara": _ground("Stadio Adriatico", "Pescara", 20476, 4, 42.455, 14.229),
    "Palermo": _ground("Stadio Renzo Barbera", "Palermo", 36215, 36, 38.153, 13.342),
    "Bari": _ground("Stadio San Nicola", "Bari", 58270, 53, 41.085, 16.840),
    "Catania": _ground("Stadio Angelo Massimino", "Catania", 23266, 66, 37.516, 15.071),
    "Cesena": _ground("Stadio Dino Manuzzi", "Cesena", 20194, 31, 44.141, 12.262),
    "Livorno": _ground("Stadio Armando Picchi", "Livorno", 14267, 7, 43.527, 10.314),
    "Messina": _ground("Stadio San Filippo", "Messina", 38722, 104, 38.161, 15.521),
    "Novara": _ground("Stadio Silvio Piola", "Novara", 17875, 144, 45.436, 8.596),
    "Reggina": _ground("Stadio Oreste Granillo", "Reggio Calabria", 27543, 8, 38.093, 15.635),
    "Siena": _ground("Stadio Artemio Franchi", "Siena", 15373, 329, 43.322, 11.326),
    "Treviso": _ground("Stadio Omobono Tenni", "Treviso", 10000, 15, 45.670, 12.256),
    "Ascoli": _ground("Stadio Cino e Lillo Del Duca", "Ascoli Piceno", 12461, 145, 42.861, 13.594),
    "Carpi": _ground("Stadio Alberto Braglia", "Modena", 21092, 35, 44.654, 10.923),
}

# The lookup the features read. One league, one table.
ALL_STADIUMS: dict[str, dict] = SERIE_A_STADIUMS


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate the great circle distance between two points in km."""
    R = 6371  # Radius of Earth in km

    lat1_rad = np.radians(lat1)
    lat2_rad = np.radians(lat2)
    delta_lat = np.radians(lat2 - lat1)
    delta_lon = np.radians(lon2 - lon1)

    a = np.sin(delta_lat / 2) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(delta_lon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    return R * c


def get_travel_distance(home_team: str, away_team: str) -> float:
    """Travel distance for the away team in km; NaN when either ground is not on file.

    Until 2026-12-04 an unknown club gave 0.0: 2,869 of 8,111 Serie A rows
    (35%) said the away side had not travelled, next to the 113 real
    same-ground derbies. Twenty-three clubs were missing from the table.
    """
    home_info = ALL_STADIUMS.get(home_team)
    away_info = ALL_STADIUMS.get(away_team)

    if not home_info or not away_info:
        return float("nan")

    return haversine_distance(
        home_info["lat"], home_info["lon"],
        away_info["lat"], away_info["lon"]
    )


def get_altitude_difference(home_team: str, away_team: str) -> float:
    """Altitude difference (home - away) in metres; NaN when either ground is not on file."""
    home_info = ALL_STADIUMS.get(home_team)
    away_info = ALL_STADIUMS.get(away_team)

    if not home_info or not away_info:
        return float("nan")

    return home_info["altitude_m"] - away_info["altitude_m"]


def ground_label(team: str) -> str | None:
    """"San Siro, Milan": the home ground as a reader sees it, None for a club
    the table does not hold (a made-up "<Club> Stadium" was on every upcoming
    prediction until 2026-12-05)."""
    ground = ALL_STADIUMS.get(team)
    if not ground:
        return None
    name, city = ground["name"], ground["city"]
    return name if city in name else f"{name}, {city}"


def get_stadium_capacity(team: str) -> int | None:
    """Capacity of the club's ground; None when the ground is not on file."""
    info = ALL_STADIUMS.get(team)
    return info["capacity"] if info else None


def clubs_without_a_stadium(df: pd.DataFrame) -> list[str]:
    """The clubs of these matches that the stadium table does not hold."""
    clubs = pd.concat([df.get("home_team", pd.Series(dtype=object)), df.get("away_team", pd.Series(dtype=object))])
    return sorted({str(c) for c in clubs.dropna().unique() if c and c not in ALL_STADIUMS})


def add_venue_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add venue-related features to match DataFrame.

    Features added:
    - travel_distance_km: Away team's travel distance
    - altitude_diff: Altitude difference (home - away)
    - home_stadium_capacity: Home team's stadium capacity
    - is_neutral_venue: Whether played at neutral venue
    - long_travel: Flag for travel > 500km
    - altitude_advantage: Flag for altitude > 200m difference

    Every one of them is blank for a club the table does not hold (and the
    build log names the club): a distance of 0.0 is a derby, not an unknown.
    """
    df = df.copy()

    log.info("Adding venue features...")

    unknown = clubs_without_a_stadium(df)
    if unknown:
        log.warning(
            "No stadium on file for %d club(s): %s. Their travel distance, altitude and capacity are blank "
            "(features.venue.SERIE_A_STADIUMS)", len(unknown), ", ".join(unknown))

    # one lookup per pairing, not per row
    pairs = df[["home_team", "away_team"]].drop_duplicates()
    pairs = pairs[pairs["home_team"].notna() & pairs["away_team"].notna()].copy()
    pairs["travel_distance_km"] = [round(get_travel_distance(h, a), 1) for h, a in zip(pairs["home_team"], pairs["away_team"])]
    pairs["altitude_diff"] = [get_altitude_difference(h, a) for h, a in zip(pairs["home_team"], pairs["away_team"])]
    # Capacity. Nothing here reads the match's own attendance: the crowd is
    # counted after kick-off. ``capacity_ratio`` (attendance / capacity) did,
    # and until 2026-12-04 it was an input of both O/U models and the draw
    # detector: the real gate on every training row, a flat 0.0 on every
    # fixture they were asked about, which is what an empty 2020-21 ground
    # looked like to them.
    pairs["home_stadium_capacity"] = [get_stadium_capacity(h) for h in pairs["home_team"]]
    pairs["home_stadium_capacity"] = pairs["home_stadium_capacity"].astype("float64")
    # a flag about a distance nobody measured is not a "no"
    pairs["long_travel"] = (pairs["travel_distance_km"] > 500).astype("float64").where(pairs["travel_distance_km"].notna())
    pairs["altitude_advantage"] = (pairs["altitude_diff"] > 200).astype("float64").where(pairs["altitude_diff"].notna())

    made = ["travel_distance_km", "altitude_diff", "home_stadium_capacity", "long_travel", "altitude_advantage"]
    index = df.index
    df = df.drop(columns=[c for c in made if c in df.columns]).merge(pairs, on=["home_team", "away_team"], how="left")
    df.index = index
    df["is_neutral_venue"] = 0

    # Normalize travel distance (0-1 scale, max ~1500km across top-5 leagues)
    df["travel_distance_norm"] = df["travel_distance_km"] / 1500

    n_long_travel = (df["long_travel"] > 0).sum()
    n_altitude = (df["altitude_advantage"] > 0).sum()

    log.info(f"Added venue features: {n_long_travel} long travels, {n_altitude} altitude advantages")

    return df
