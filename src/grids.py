"""The eleven US grids in the benchmark and the cities that stand for their weather.

Grids: every balancing authority whose demand averaged at least 10 GW from July 2025
through June 2026. Weights are rough metro populations in millions inside each footprint.
"""

GRIDS = {
    "PJM": ("PJM Interconnection", "America/New_York", [
        ("Philadelphia", 39.95, -75.17, 6.2), ("Newark", 40.74, -74.17, 5.0), ("Washington", 38.90, -77.04, 6.3),
        ("Chicago", 41.88, -87.63, 9.0), ("Columbus", 39.96, -83.00, 4.0), ("Pittsburgh", 40.44, -79.99, 2.4),
        ("Cleveland", 41.50, -81.69, 3.0), ("Richmond", 37.54, -77.44, 3.0)]),
    "MISO": ("Midcontinent ISO", "America/New_York", [
        ("Minneapolis", 44.98, -93.27, 3.7), ("Detroit", 42.33, -83.05, 4.4), ("Indianapolis", 39.77, -86.16, 3.0),
        ("St. Louis", 38.63, -90.20, 2.8), ("Milwaukee", 43.04, -87.91, 2.5), ("New Orleans", 29.95, -90.07, 2.5),
        ("Des Moines", 41.59, -93.62, 2.0), ("Little Rock", 34.75, -92.29, 1.8)]),
    "ERCO": ("ERCOT, Texas", "America/Chicago", [
        ("Houston", 29.76, -95.37, 7.3), ("Dallas", 32.78, -96.80, 8.0), ("San Antonio", 29.42, -98.49, 2.7),
        ("Austin", 30.27, -97.74, 2.4), ("Midland", 32.00, -102.08, 1.2), ("McAllen", 26.20, -98.23, 1.3)]),
    "SWPP": ("Southwest Power Pool", "America/Chicago", [
        ("Kansas City", 39.10, -94.58, 2.2), ("Oklahoma City", 35.47, -97.52, 1.5), ("Tulsa", 36.15, -95.99, 1.0),
        ("Omaha", 41.26, -95.93, 1.0), ("Wichita", 37.69, -97.34, 0.8), ("Lubbock", 33.58, -101.86, 0.8)]),
    "SOCO": ("Southern Company", "America/New_York", [
        ("Atlanta", 33.75, -84.39, 6.3), ("Birmingham", 33.52, -86.80, 1.5), ("Mobile", 30.69, -88.04, 1.0),
        ("Macon", 32.84, -83.63, 1.0)]),
    "CISO": ("California ISO", "America/Los_Angeles", [
        ("Los Angeles basin", 34.05, -117.75, 9.0), ("San Diego", 32.80, -117.00, 3.3), ("San Jose", 37.34, -121.89, 5.0),
        ("Fresno", 36.74, -119.79, 2.5), ("Antioch", 38.00, -121.80, 2.0)]),
    "TVA": ("Tennessee Valley Authority", "America/Chicago", [
        ("Nashville", 36.16, -86.78, 2.1), ("Memphis", 35.15, -90.05, 1.3), ("Knoxville", 35.96, -83.92, 0.9),
        ("Huntsville", 34.73, -86.59, 0.8)]),
    "NYIS": ("New York ISO", "America/New_York", [
        ("New York City", 40.71, -74.01, 9.0), ("Long Island", 40.79, -73.13, 2.9), ("Albany", 42.65, -73.75, 1.5),
        ("Buffalo", 42.89, -78.88, 2.0)]),
    "FPL": ("Florida Power & Light", "America/New_York", [
        ("Miami", 25.76, -80.19, 6.1), ("Fort Myers", 26.64, -81.87, 1.5), ("Melbourne", 28.08, -80.61, 1.3),
        ("Jacksonville area", 29.65, -81.60, 0.8)]),
    "ISNE": ("ISO New England", "America/New_York", [
        ("Boston", 42.36, -71.06, 6.0), ("Hartford", 41.77, -72.67, 3.5), ("Manchester", 42.99, -71.46, 2.0)]),
    "DUK": ("Duke Energy Carolinas", "America/New_York", [
        ("Charlotte", 35.23, -80.84, 2.8), ("Greenville", 34.85, -82.40, 1.4), ("Durham", 35.99, -78.90, 1.2)]),
}

# Three operators publish a number that cannot be compared with real demand as a day-ahead forecast.
# Decided on development data. They get a forecast here too, but never count in the headline.
NOT_A_FORECAST = {
    "SWPP": "The published number sat about 11% away from reported demand all year, so it does not look like a comparable day-ahead forecast.",
    "CISO": "The published number sat about 9% away from reported demand, so it does not look like a comparable day-ahead forecast.",
    "SOCO": "The published number follows real demand to within 0.3% after removing a fixed offset. "
            "No forecast made a day earlier is that good, so it was probably filled in afterwards.",
}
HEADLINE = tuple(grid for grid in GRIDS if grid not in NOT_A_FORECAST)
