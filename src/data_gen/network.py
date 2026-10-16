# Map of the airports, rail terminal and destinations around El Paso.
# Distances are approximate (only ELP -> TUS 320 mi is checked).

# id: (name, type, lat, lon)
NODES = {
    "ELP": ("El Paso International Airport", "airport_origin", 31.807, -106.378),
    "ABQ": ("Albuquerque International Sunport", "airport_alternate", 35.040, -106.609),
    "MAF": ("Midland International Air & Space Port", "airport_alternate", 31.943, -102.202),
    "TUS": ("Tucson International Airport", "airport_alternate", 32.116, -110.941),
    "LBB": ("Lubbock Preston Smith International", "airport_alternate", 33.664, -101.823),
    "PHX": ("Phoenix Sky Harbor International", "airport_alternate", 33.437, -112.008),
    "STT": ("UP Santa Teresa Intermodal Terminal", "rail_terminal", 31.840, -106.700),
    "BRO": ("Brownsville (Starbase / Port of Brownsville)", "destination", 25.906, -97.426),
    "IAH": ("Houston", "destination", 29.990, -95.336),
    "SAT": ("San Antonio", "destination", 29.534, -98.469),
    "DFW": ("Dallas-Fort Worth", "destination", 32.897, -97.038),
}

ALTERNATE_AIRPORTS = ["ABQ", "MAF", "TUS", "LBB", "PHX"]
DESTINATIONS = ["BRO", "IAH", "SAT", "DFW"]

# road miles from El Paso
ROAD_MI_FROM_ELP = {
    "ABQ": 266, "MAF": 305, "TUS": 320, "LBB": 345, "PHX": 430, "STT": 20,
    "BRO": 805, "IAH": 745, "SAT": 550, "DFW": 635,
}

# flight hours from airport to destination (ASSUMPTION)
FLIGHT_H = {
    "ELP": {"BRO": 2.0, "IAH": 1.8, "SAT": 1.4, "DFW": 1.6},
    "ABQ": {"BRO": 2.4, "IAH": 2.1, "SAT": 1.9, "DFW": 1.7},
    "MAF": {"BRO": 1.6, "IAH": 1.4, "SAT": 1.1, "DFW": 1.1},
    "TUS": {"BRO": 2.7, "IAH": 2.5, "SAT": 2.2, "DFW": 2.2},
    "LBB": {"BRO": 1.9, "IAH": 1.6, "SAT": 1.3, "DFW": 1.0},
    "PHX": {"BRO": 2.9, "IAH": 2.6, "SAT": 2.3, "DFW": 2.2},
}

# cargo flight times at the alternate airports (hour of day, ASSUMPTION)
# if the truck is late you wait for the next one
ALT_CARGO_DEPARTURES = {
    "ABQ": [5.5, 21.5],
    "MAF": [6.0, 22.0],
    "TUS": [5.0, 21.0],
    "LBB": [6.5, 22.5],
    "PHX": [4.5, 13.0, 21.0, 23.75],
}

# train hours from Santa Teresa (ASSUMPTION)
RAIL_TRANSIT_H = {"SAT": 40.0, "IAH": 52.0, "DFW": 56.0, "BRO": 76.0}
