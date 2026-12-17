"""
Script to extract the glacier IDs required for our study: all glaciers
larger than 1 km² in the Andes (RGI regions 16 and 17), and a random sample of
up to 50 of them in each hydroclimatic zone (all of them if a zone has fewer).

If needed, this script can be altered to extract glaciers from other regions, but
if the glacier IDs are chosen, a glacier ID file (see glaciers_example.txt) can be created
and used manually instead of running this script.
"""
import os
import random

import geopandas as gpd
import pandas as pd
from oggm import cfg, utils

cfg.initialize()

HERE = os.path.dirname(os.path.abspath(__file__))
N_PER_ZONE = 50
SEED = 42
MIN_AREA_KM2 = 1
LON_RANGE = (-86, -58)   # the Andes (RGI region 16 also has glaciers elsewhere in the tropics)

# Hydroclimatic zones, north to south: latitude band [north, south]
# (the same as SUB_REGION_LATITUDES in GlUQ-SA's src/constants.py)
ZONES = {
    'IT': [11, -8],    # Inner Tropics
    'OT': [-8, -20],   # Outer Tropics
    'DA': [-20, -30],  # Desert Andes
    'CA': [-30, -35],  # Central Andes
    'NP': [-35, -45],  # North Patagonian Andes
    'SP': [-45, -52],  # South Patagonian Andes
    'FA': [-52, -56],  # Fuegian Andes
}


def zone_of(lat):
    """Zone of a latitude (the northern one on a boundary), None outside every band."""
    return next((z for z, band in ZONES.items() if min(band) <= lat <= max(band)), None)


rgi = pd.concat([gpd.read_file(utils.get_rgi_region_file(region, version='62'))
                 for region in ['16', '17']])
rgi = rgi.loc[(rgi.Area > MIN_AREA_KM2) & rgi.CenLon.between(*LON_RANGE)]
rgi['zone'] = [zone_of(lat) for lat in rgi.CenLat]

glacier_ids = sorted(rgi.RGIId)
print(f'Total glacier IDs: {len(glacier_ids)}')

with open(os.path.join(HERE, 'andean_glaciers.txt'), 'w') as f:
    f.write('\n'.join(glacier_ids) + '\n')

# Up to N_PER_ZONE glaciers per zone; fixed seed: the same sample every time
rng = random.Random(SEED)
sample = []
for zone in ZONES:
    ids = sorted(rgi.RGIId[rgi.zone == zone])
    chosen = rng.sample(ids, min(N_PER_ZONE, len(ids)))
    print(f'{zone}: {len(chosen)} of {len(ids)} glaciers')
    sample.extend(chosen)
sample = sorted(sample)

with open(os.path.join(HERE, f'glaciers_sample{N_PER_ZONE}_per_zone.txt'), 'w') as f:
    f.write('\n'.join(sample) + '\n')