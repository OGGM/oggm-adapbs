"""
Script to extract the glacier IDs required for our study: all glaciers
larger than 1 km² in RGI regions 16 and 17, and a random test sample of 100.

If needed, this script can be altered to extract glaciers from other regions, but
if the glacier IDs are chosen, a glacier ID file (see glaciers_example.txt) can be created
and used manually instead of running this script.
"""
import os
import random

import geopandas as gpd
from oggm import cfg, utils

cfg.initialize()

HERE = os.path.dirname(os.path.abspath(__file__))
N_SAMPLE = 100
SEED = 42

glacier_ids = []
for region in ['16', '17']:
    fp = utils.get_rgi_region_file(region, version='62')
    rgi = gpd.read_file(fp)
    rgi = rgi.loc[rgi.Area > 1]  # for the paper, only glaciers larger than 1 km²
    glacier_ids.extend(rgi.RGIId.tolist())

glacier_ids = sorted(glacier_ids)
print(f'Total glacier IDs: {len(glacier_ids)}')

with open(os.path.join(HERE, 'andean_glaciers.txt'), 'w') as f:
    f.write('\n'.join(glacier_ids) + '\n')

# Fixed seed: the same sample every time
sample = sorted(random.Random(SEED).sample(glacier_ids, N_SAMPLE))

with open(os.path.join(HERE, f'glaciers_sample{N_SAMPLE}.txt'), 'w') as f:
    f.write('\n'.join(sample) + '\n')