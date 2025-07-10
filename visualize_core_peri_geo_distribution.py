# python visualize_core_peri_geo_distribution.py --msa Philadelphia 

# pyright: reportMissingImports=false, reportUnboundVariable=false, reportGeneralTypeIssues=false, reportOptionalSubscript=false

import argparse
import os
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from mpl_toolkits.basemap import Basemap
import pickle
import pickle5
import gzip

import constants

#####################################################################################
# Functions

def gload(filename):
    file = gzip.GzipFile(filename, 'rb')
    try:
        res = pickle.load(file)
    except:
        res = pickle5.load(file)
    file.close()
    return res

def load_combined_dict(combined_dict_path):
    if(combined_dict_path[-3:]=='npy'):
        combined_dict = np.load(combined_dict_path, allow_pickle=True).item()
    elif(combined_dict_path[-3:]=='pkl'):
        with open(combined_dict_path, 'rb') as f: 
            combined_dict = pickle5.load(f)
    elif(combined_dict_path[-3:]=='npz'):
        combined_dict = np.load(combined_dict_path, allow_pickle=True)['data'].item()
    elif(combined_dict_path[-6:]=='pkl.gz'):
        combined_dict = gload(combined_dict_path)
    return combined_dict

#####################################################################################
# Roots and parameters

root = os.getcwd()
parser = argparse.ArgumentParser()
parser.add_argument('--dataroot', default=os.path.join(root, 'data'),
                    help='Root to retrieve data.')
parser.add_argument('--figroot', default=os.path.join(root, 'figures'),
                    help='Root to save generated figure.')        
parser.add_argument('--msa', 
                    help='Abbreviation of MSA.')                        
parser.add_argument('--num_seg_groups', type=int, default=5, #10,
                    help='Num of CBG groups with different levels of income/minority rates.')                 
args = parser.parse_args() 

county_list = constants.msa2county_dict[constants.msa_abbrev2full_dict[args.msa]]

######################################################################################################
# Load data

# Load county FIPS data
county2fips_df = pd.read_csv(os.path.join(args.dataroot, 'US_FIPS_Codes.csv'), header=1, dtype=str)
county2fips_df['FIPS_combined'] = county2fips_df.apply(lambda x : x['FIPS State']+x['FIPS County'], axis=1) 
# Map counties of interest to FIPS
county_fips_list = []
for county in county_list:
    county_fips_list.append(county2fips_df[(county2fips_df['State']==constants.state_abbrev2full_dict[county[1]]) & (county2fips_df['County Name']==county[0])]['FIPS_combined'].values[0])
# Load cbg_list and POI mobility from combined_dict
combined_dict_normal_path = os.path.join(args.dataroot, f'combined_dict_msa_onlystablepois_{args.msa}.pkl.gz')
combined_dict_normal = load_combined_dict(combined_dict_normal_path)      
cbg_list = combined_dict_normal['cbg_list']


# Load data of CBG geographic boundaries
geo_filepath = os.path.join(args.dataroot, 'cb_2019_us_bg_500k/cb_2019_us_bg_500k.shp') 
geo = gpd.read_file(geo_filepath)
# Compute county FIPS code by adding up two columns
geo['county_fips'] = geo['STATEFP'] + geo['COUNTYFP']
geo['cbg_fips'] = geo['STATEFP'] + geo['COUNTYFP'] + geo['TRACTCE']+geo['BLKGRPCE']
geo_cbg_list = list(geo['cbg_fips'])
# Select relevant CBGs
cbg_set = set(cbg_list)
geo['to_keep'] = geo['cbg_fips'].apply(lambda x : True if (x in cbg_set) else False)
geo = geo[geo['to_keep']]
geo.reset_index(drop=True, inplace=True)
geo.drop(['to_keep'], axis=1) # Drop the auxiliary column
# Only select contiguous area (https://en.wikipedia.org/wiki/Contiguous_United_States)
non_contiguous_state_fips = ['02', '15', '60', '66', '72', '78'] #Alaska, Hawaii, American Samoa, Guam, Puerto Rico, Virgin Islands
geo['to_keep'] = geo['STATEFP'].apply(lambda x : True if (x not in non_contiguous_state_fips) else False)
geo = geo[geo['to_keep']]
geo.reset_index(drop=True, inplace=True)
geo.drop(['to_keep'], axis=1) # Drop the auxiliary column
# CBGs located in the MSA of interest
geo['in_msa'] = geo['county_fips'].apply(lambda x : True if x in county_fips_list else False)
# Extract the total bounds for the MSA
msa_bounds = geo.total_bounds
leftmost_lon, downmost_lat, rightmost_lon, upmost_lat = msa_bounds[0], msa_bounds[1], msa_bounds[2], msa_bounds[3]


core_lat = np.load(os.path.join(args.dataroot, f'core_lat_{args.msa}.npy'))
core_lon = np.load(os.path.join(args.dataroot, f'core_lon_{args.msa}.npy'))
peri_lat = np.load(os.path.join(args.dataroot, f'peri_lat_{args.msa}.npy'))
peri_lon = np.load(os.path.join(args.dataroot, f'peri_lon_{args.msa}.npy'))

# Visualize POI points with the basemap of a map
# Create a Basemap instance with the desired region and projection
plt.figure(figsize=(12, 8))
m = Basemap(projection='merc', llcrnrlat=downmost_lat, urcrnrlat=upmost_lat, llcrnrlon=leftmost_lon, urcrnrlon=rightmost_lon, resolution='i') #m = Basemap(projection='merc', llcrnrlat=33.5, urcrnrlat=34.2, llcrnrlon=-118.7, urcrnrlon=-118.1, resolution='i')
# Draw map features
m.fillcontinents(color='white',lake_color='lightblue') #color='lightgrey' #m.drawcoastlines() #m.drawcountries() #m.drawstates()
m.drawmapboundary(fill_color='lightgrey')
m.drawcoastlines(color='grey')
m.drawrivers(color='grey')
# Draw points
x, y = m(core_lon, core_lat) # Convert latitudes and longitudes to map coordinates
plt.scatter(x, y, c='salmon', s=7, alpha=1, zorder=10) 
x, y = m(peri_lon, peri_lat) 
plt.scatter(x, y, c='cornflowerblue', s=7, alpha=1, zorder=10) 
## Draw circle center
x_center, y_center = m(np.mean(core_lon), np.mean(core_lat)) 
plt.scatter(x_center, y_center, c='r', marker='^', s=24, zorder=10)
x_center, y_center = m(np.mean(peri_lon), np.mean(peri_lat))
plt.scatter(x_center, y_center, c='b', marker='^', s=24, zorder=10)
plt.scatter([], [], c='salmon', label='Core Venues') 
plt.scatter([], [], c='cornflowerblue', label='Peripheral Venues') 
plt.legend(fontsize=14)
m.drawcounties() # Put it after legend so that the county won't appear in the legend
fig_savepath = os.path.join(args.figroot, f'fig4a.svg') #png
plt.savefig(fig_savepath, bbox_inches='tight')
print('Figure saved at: ', fig_savepath)


metric_show_dict = {
    'radius_of_gyration': 'Radius of Gyration', 
    'enclosing_radius': 'Minimum Enclosing Radius', 
    'grid_entropy': 'Entropy', 
}

count2character_dict = {0:'b', 1:'c', 2:'d'}
count = 0
for metric in ['radius_of_gyration', 'enclosing_radius', 'grid_entropy']: 
    core_metric_list = np.load(os.path.join(args.dataroot, f'core_{metric}_list.npy'))
    peri_metric_list = np.load(os.path.join(args.dataroot, f'peri_{metric}_list.npy'))
    data1, data2 = core_metric_list, peri_metric_list
    plt.figure(figsize=(2,4))
    plt.scatter(np.zeros_like(data1)+0.5, data1, s=30, color='firebrick', label='Core POIs', alpha=0.4)
    plt.scatter(np.ones_like(data2), data2, s=30, color='royalblue', label='Peripheral POIs', alpha=0.4)
    plt.ylabel(metric_show_dict[metric], fontsize=15)
    plt.xticks([0.5, 1], ['Core\nVenues', 'Peripheral\nVenues'], fontsize=11) 
    plt.xlim(0.1,1.4)
    fig_savepath = os.path.join(args.figroot, f'fig4{count2character_dict[count]}.svg') #png
    plt.savefig(fig_savepath, bbox_inches='tight')
    print('Figure saved at: ', fig_savepath)

    count += 1