# python visualize_network.py 

# pyright: reportMissingImports=false, reportUnboundVariable=false, reportGeneralTypeIssues=false, reportOptionalSubscript=false


import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.lines import Line2D
import math
import os
import pdb

import constants

root = os.getcwd()
dataroot = os.path.join(root, 'data')
figroot = os.path.join(root, 'figures')


# Constants
mergedcat2num_dict = {
    'Management of Companies and Enterprises': 8,
    'Lessors of Real Estate': 2,
    'Lessors of Nonfinancial Intangible Assets (except Copyrighted Works)': 8,
    'Elementary and Secondary Schools': 7,
    'Junior Colleges, Colleges, Universities, and Professional Schools': 7,
    'Technical and Trade Schools': 7,
    'Mining, Quarrying, and Oil and Gas Extraction': 11,
    'Advertising, Public Relations, and Other Services': 8,
    'Monetary Authorities-Central Bank': 10,
    'Depository Credit Intermediation': 10,
    'Nondepository Credit Intermediation': 10,
    'Activities Related to Credit Intermediation': 10,
    'Securities, Commodity Contracts, and Other Financial Investments and Related Activities': 10,
    'Wholesale Electronic Markets and Agents and Brokers': 11,
    'Rooming and Boarding Houses, Dormitories, and Workers\' Camps': 2,
    'Drinking Places (Alcoholic Beverages)': 1,
    'Publishing Industries (except Internet)': 9,
    'Data Processing, Hosting, and Related Services': 9,
    'Other Information Services': 9,
    'Automotive Repair and Maintenance': 10,
    'Commercial and Industrial Machinery and Equipment (except Automotive and Electronic) Repair and Maintenance': 10,
    'Private Households': 2,
    'Offices of Physicians': 3,
    'Offices of Dentists': 3,
    'Offices of Other Health Practitioners': 3,
    'Medical and Diagnostic Laboratories': 8,
    'General Medical and Surgical Hospitals': 3,
    'Nursing Care Facilities (Skilled Nursing Facilities)': 3,
    'Residential Intellectual and Developmental Disability, Mental Health, and Substance Abuse Facilities': 3,
    'Continuing Care Retirement Communities and Other Residential Care Facilities': 3,
    'Individual and Family Services': 3,
    'Community Food and Housing, and Emergency and Other Relief Services': 4,
    'Vocational Rehabilitation Services': 7,
    'Child Day Care Services': 3,
    'Electronics and Appliance Stores': 12,
    'Grocery Stores': 1,
    'Specialty Food Stores': 1,
    'Beer, Wine, and Liquor Stores': 12,
    'Health and Personal Care Stores': 1,
    'Gasoline Stations': 1,
    'Jewelry, Luggage, and Leather Goods Stores': 12,
    'Sporting Goods, Hobby, and Musical Instrument Stores': 12,
    'Book Stores and News Dealers': 12,
    'Office Supplies, Stationery, and Gift Stores': 12,
    'Used Merchandise Stores and Other Miscellaneous Store Retailers': 12,
    'Beer, Wine, and Distilled Alcoholic Beverage Supplies': 11,
    'Grocery and Farm Product Raw Material Supplies': 11,
    'Heavy Industries': 10,
    'Light Industries': 10,
    'Justice, Public Order, Executive, Legislative, and Other General Government Support': 4,
    'Insurance, Funds, and Trusts': 8,
    'General Merchandise Stores': 1,
    'Specialty Hospitals': 3,
    'Management, Scientific, Technical, and Design Services': 8,
    'Personal and Laundry Services': 12,
    'Outpatient Care Centers, Home Health Care Services, and Other Ambulatory Health Care Services': 3,
    'Florists, Lawn and Garden Equipment and Supplies Stores': 12,
    'Restaurants and Other Eating Places': 1,
    'Transportation and Warehousing': 11,
    'Legal and Accounting Services': 8,
    'Religious, Grantmaking, Civic, Professional, and Similar Organizations': 5,
    'Administrative and Support Services': 8,
    'Traveler Arrangement, Reservation and Accommodation': 6,
    'Electronic and Precision Equipment Repair and Maintenance': 12,
    'Personal and Household Goods Repair and Maintenance': 12,
    'Automobile Dealers': 12,
    'Automotive Parts, Accessories, and Tire Stores': 12,
    'Clothing and Shoe Stores': 12,
    'Real Estate Agents and Brokers, and Rental and Leasing Services': 8,
    'Performing Arts Companies and Motion Picture Theaters': 6,
    'Parks, Recreational Camps, Museums, Historical Sites, and Similar Institutions': 6,
    'Construction, Utilities and Waste Management': 11,
    'Furniture and Home Furnishing Stores': 12,
    'Administration of Public Programs, Space Research, National Security and International Affairs': 4,
    'Spectator Sports, Sports Facilities, and Other Recreation Industries': 6,
    'Sound Recording Industries, Broadcasting (except Internet) and Telecommunications': 9,
}

color_palette = [    #'#E69F00',  # Type 0: Food & Beverage (Physiological - Warm Orange)
    '#F0E442',  # Type 1: Grocery & Daily Essentials (Physiological - Yellow)
    '#CC79A7',  # Type 2: Shelter & Housing (Safety - Soft Pink)
    '#0072B2',  # Type 3: Healthcare & Medical Services (Safety - Calm Blue)
    '#009E73',  # Type 4: Safety & Emergency Services (Safety - Green)
    '#56B4E9',  # Type 5: Religious & Charity (Social - Light Blue)
    '#8255aa',  # Type 6: Leisure & Recreation (Social - Purple)
    '#AA4499',  # Type 7: Education & Training (Esteem - Rich Magenta)
    '#999999',  # Type 8: Professional & Legal Services (Esteem - Neutral Gray)
    '#c3a0dc',  # Type 9: Arts, Culture, & Creativity (Self-Actualization - Lavender)
    '#7F4F24',  # Type 10: Business & Economic Empowerment (Self-Actualization - Earthy Brown)
    '#5B9C5A',  # Type 11: Wholesale & Logistics (Safety - Forest Green)
    '#FF6347',  # Type 12: Lifestyle & Consumer Goods (Self-Actualization - Vibrant Red-Orange)
]


# Load data

cat_list = np.load(os.path.join(dataroot, 'network_cat_list.npy'))
cat2num_dict = {cat : mergedcat2num_dict[cat] for cat in cat_list}
color_list = [color_palette[cat2num_dict[cat]-1] for cat in cat_list]
cat2position_dict = dict(zip(cat_list, np.arange(len(cat_list))))
print(cat2position_dict)

G = nx.read_weighted_edgelist(os.path.join(dataroot, 'network_G.weighted.edgelist'))
measures = np.load(os.path.join(dataroot, 'network_measures.npy'), allow_pickle=True).item()
pos = np.load(os.path.join(dataroot, 'network_pos.npy'), allow_pickle=True).item()
df = pd.read_csv(os.path.join(dataroot, 'network_df.csv'))
T = nx.read_weighted_edgelist(os.path.join(dataroot, 'network_T.weighted.edgelist'))

# Correct node labels: from '1','2','3' to 1,2,3
mapping = dict(zip(T, np.arange(len(T.nodes))))
T = nx.relabel_nodes(T, mapping)
mapping = dict(zip(G, np.arange(len(G.nodes))))
G = nx.relabel_nodes(G, mapping)

# Set node sizes according to total visits
node_size_array = np.zeros(len(df))
for idx in range(len(df)):
    node_size_array[idx] = int(math.pow(np.array(df.loc[idx, 'visits_normal']), 1/2.5) * 10)


# Define your discrete colors
colors = color_palette

# Define your categories
categories = [
    'Grocery & Daily Essentials',
    'Shelter & Housing',
    'Healthcare & Medical Services',
    'Safety & Emergency Services',
    'Religious & Charity',
    'Leisure & Recreation',
    'Education & Training',
    'Professional & Legal Services',
    'Arts, Culture, & Creativity',
    'Business & Economic Empowerment',
    'Wholesale & Logistics',
    'Lifestyle & Consumer Goods',
]

# Create a list of legend handles (filled circles)
legend_handles = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor=colors[i],
           markersize=10, label=categories[i], markeredgecolor='black')
    for i in range(len(categories))
]

# Create the figure for the legend
fig, ax = plt.subplots(figsize=(6, 6))  # Adjust the size as needed
ax.axis('off')  # Turn off the axes for a clean legend

# Add the legend to the figure
legend = ax.legend(
    handles=legend_handles,
    loc='center',
    fontsize=10,
    #title="Categories",
    #title_fontsize=12,
    #frameon=True,
    frameon=False,
    fancybox=True,
    framealpha=0.9,  # Make the frame slightly transparent
    edgecolor='gray',
)

fig_savepath = os.path.join(figroot, 'fig2a_legend.svg')
plt.savefig(fig_savepath, bbox_inches='tight')
print('Figure saved at: ', fig_savepath)



# Function to adjust overlapping nodes
def adjust_positions_iteratively(pos, min_distance=0.05, max_iterations=100):
    """
    Adjusts node positions iteratively to avoid overlaps.
    :param pos: Dictionary of node positions {node: (x, y)}
    :param min_distance: Minimum allowable distance between nodes
    :param max_iterations: Maximum number of iterations for overlap adjustment
    :return: Adjusted positions
    """
    pos_array = np.array(list(pos.values()))  # Convert positions to an array
    nodes = list(pos.keys())  # Keep track of the node order
    n = len(nodes)

    for _ in range(max_iterations):
        adjusted = False  # Track whether adjustments are made
        for i in range(n):
            for j in range(i + 1, n):  # Check each pair only once
                p1 = pos_array[i]
                p2 = pos_array[j]
                dist = np.linalg.norm(p1 - p2)  # Calculate distance between nodes
                if dist < min_distance:  # If nodes are too close
                    adjusted = True
                    # Calculate the adjustment vector
                    offset = (p1 - p2) * (min_distance - dist) / dist
                    pos_array[i] += offset / 2  # Move node i slightly
                    pos_array[j] -= offset / 2  # Move node j slightly

        # If no adjustments were made, break the loop early
        if not adjusted:
            break

    # Update positions back into dictionary
    adjusted_pos = {nodes[i]: tuple(pos_array[i]) for i in range(n)}
    return adjusted_pos

# Set node sizes according to total visits
node_size_array = np.zeros(len(df))
for idx in range(len(df)):
  node_size_array[idx] = int(math.pow(np.array(df.loc[idx, 'visits_normal']), 1/1.5) * 0.1)

# Normalize eigenvector centrality to define radii
centrality_values = np.array(list(measures.values()))
radii = (centrality_values - centrality_values.min()) / (centrality_values.max() - centrality_values.min())
radii = 1 - radii  # Inverse: High centrality -> smaller radius (closer to core)

# Define custom radial positions
pos = {}
angle_step = 2 * math.pi / len(G.nodes)
for i, node in enumerate(G.nodes):
  angle = i * angle_step
  pos[node] = (radii[i] * math.cos(angle), radii[i] * math.sin(angle))

pos = adjust_positions_iteratively(pos, min_distance=0.15, max_iterations=5)

# Visualize the network
plt.figure(figsize=(24, 20))
norm = mpl.colors.Normalize(vmin=np.min(np.array(list(measures.values()))), vmax=np.max(np.array(list(measures.values()))))
nodes = nx.draw_networkx_nodes(
    T, pos,
    node_size=node_size_array, nodelist=measures.keys(),
    node_color=color_list,
    linewidths=3, #4, #linewidths=5, #3,
    edgecolors='k',#edgecolors='slategrey' #'slategray' #'red' #'lightgrey' #'white' #'k'
    )

nx.draw_networkx_edges(
    T, pos, edgelist=G.edges()-T.edges(),
    width=0.8,
    edge_color='lightgrey',
    )

edges, weights = zip(*nx.get_edge_attributes(G,'weight').items())
nx.draw_networkx_edges(
    T, pos,
    width=np.power(np.array((list(weights)))*10, 9) * 3e-8, 
    edge_color='midnightblue', #edge_color=weights, edge_cmap=plt.cm.Greys
    ) # 画边

# Obtain labels for graph nodes
#labels = dict(zip(list(G.nodes), cat_list))
#nx.draw_networkx_labels(G, pos, labels, font_size=9) # 画标签
plt.axis('off') # 去掉坐标刻度


fig_savepath = os.path.join(figroot, 'fig2a.svg')
plt.savefig(fig_savepath, bbox_inches='tight')
print('Figure saved at: ', fig_savepath)

pdb.set_trace()





























































import argparse
import os
import math
from scipy.stats import spearmanr, pearsonr
from adjustText import adjust_text
import pickle
import statsmodels.api as sm
import pdb

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib as mpl
import math

import constants

#####################################################################################
# Functions

# Label each sector as the top sector it belongs (first two digits of NAICS code)
def label_topsector(cat_list):
    # Reverse dictionary
    cat2naics_4digit_dict = {value : key for key, value in constants.naics_4digits_dict.items()}
    cat2naics_3digit_dict = {value : key for key, value in constants.naics_3digits_dict.items()}
    belonged_sector_list = []
    for cat in cat_list:
        if(cat in cat2naics_4digit_dict.keys()):
            sector_naics = int(str(cat2naics_4digit_dict[cat])[:2])
        elif(cat in cat2naics_3digit_dict.keys()):
            sector_naics = int(str(cat2naics_3digit_dict[cat])[:2])
        elif(cat in constants.cat_merge_dict.keys()):
            sub = constants.cat_merge_dict[cat][0]
            if(sub in cat2naics_4digit_dict.keys()):
                sector_naics = int(str(cat2naics_4digit_dict[sub])[:2])
            elif(sub in cat2naics_3digit_dict.keys()):
                sector_naics = int(str(cat2naics_3digit_dict[sub])[:2])
        belonged_sector_list.append(constants.naics_2digits_dict[sector_naics])
    print('Number of top sectors: ', len(set(belonged_sector_list)))
    return belonged_sector_list


#####################################################################################
# Constants 

mergedcat2num_dict = {
    'Management of Companies and Enterprises': 8,
    'Lessors of Real Estate': 2,
    'Lessors of Nonfinancial Intangible Assets (except Copyrighted Works)': 8,
    'Elementary and Secondary Schools': 7,
    'Junior Colleges, Colleges, Universities, and Professional Schools': 7,
    'Technical and Trade Schools': 7,
    'Mining, Quarrying, and Oil and Gas Extraction': 11,
    'Advertising, Public Relations, and Other Services': 8,
    'Monetary Authorities-Central Bank': 10,
    'Depository Credit Intermediation': 10,
    'Nondepository Credit Intermediation': 10,
    'Activities Related to Credit Intermediation': 10,
    'Securities, Commodity Contracts, and Other Financial Investments and Related Activities': 10,
    'Wholesale Electronic Markets and Agents and Brokers': 11,
    'Rooming and Boarding Houses, Dormitories, and Workers\' Camps': 2,
    'Drinking Places (Alcoholic Beverages)': 1,
    'Publishing Industries (except Internet)': 9,
    'Data Processing, Hosting, and Related Services': 9,
    'Other Information Services': 9,
    'Automotive Repair and Maintenance': 10,
    'Commercial and Industrial Machinery and Equipment (except Automotive and Electronic) Repair and Maintenance': 10,
    'Private Households': 2,
    'Offices of Physicians': 3,
    'Offices of Dentists': 3,
    'Offices of Other Health Practitioners': 3,
    'Medical and Diagnostic Laboratories': 8,
    'General Medical and Surgical Hospitals': 3,
    'Nursing Care Facilities (Skilled Nursing Facilities)': 3,
    'Residential Intellectual and Developmental Disability, Mental Health, and Substance Abuse Facilities': 3,
    'Continuing Care Retirement Communities and Other Residential Care Facilities': 3,
    'Individual and Family Services': 3,
    'Community Food and Housing, and Emergency and Other Relief Services': 4,
    'Vocational Rehabilitation Services': 7,
    'Child Day Care Services': 3,
    'Electronics and Appliance Stores': 12,
    'Grocery Stores': 1,
    'Specialty Food Stores': 1,
    'Beer, Wine, and Liquor Stores': 12,
    'Health and Personal Care Stores': 1,
    'Gasoline Stations': 1,
    'Jewelry, Luggage, and Leather Goods Stores': 12,
    'Sporting Goods, Hobby, and Musical Instrument Stores': 12,
    'Book Stores and News Dealers': 12,
    'Office Supplies, Stationery, and Gift Stores': 12,
    'Used Merchandise Stores and Other Miscellaneous Store Retailers': 12,
    'Beer, Wine, and Distilled Alcoholic Beverage Supplies': 11,
    'Grocery and Farm Product Raw Material Supplies': 11,
    'Heavy Industries': 10,
    'Light Industries': 10,
    'Justice, Public Order, Executive, Legislative, and Other General Government Support': 4,
    'Insurance, Funds, and Trusts': 8,
    'General Merchandise Stores': 1,
    'Specialty Hospitals': 3,
    'Management, Scientific, Technical, and Design Services': 8,
    'Personal and Laundry Services': 12,
    'Outpatient Care Centers, Home Health Care Services, and Other Ambulatory Health Care Services': 3,
    'Florists, Lawn and Garden Equipment and Supplies Stores': 12,
    'Restaurants and Other Eating Places': 1,
    'Transportation and Warehousing': 11,
    'Legal and Accounting Services': 8,
    'Religious, Grantmaking, Civic, Professional, and Similar Organizations': 5,
    'Administrative and Support Services': 8,
    'Traveler Arrangement, Reservation and Accommodation': 6,
    'Electronic and Precision Equipment Repair and Maintenance': 12,
    'Personal and Household Goods Repair and Maintenance': 12,
    'Automobile Dealers': 12,
    'Automotive Parts, Accessories, and Tire Stores': 12,
    'Clothing and Shoe Stores': 12,
    'Real Estate Agents and Brokers, and Rental and Leasing Services': 8,
    'Performing Arts Companies and Motion Picture Theaters': 6,
    'Parks, Recreational Camps, Museums, Historical Sites, and Similar Institutions': 6,
    'Construction, Utilities and Waste Management': 11,
    'Furniture and Home Furnishing Stores': 12,
    'Administration of Public Programs, Space Research, National Security and International Affairs': 4,
    'Spectator Sports, Sports Facilities, and Other Recreation Industries': 6,
    'Sound Recording Industries, Broadcasting (except Internet) and Telecommunications': 9,
}


color_palette = [   
    '#F0E442',  # Type 1: Grocery & Daily Essentials (Physiological - Yellow)
    '#CC79A7',  # Type 2: Shelter & Housing (Safety - Soft Pink)
    '#0072B2',  # Type 3: Healthcare & Medical Services (Safety - Calm Blue)
    '#009E73',  # Type 4: Safety & Emergency Services (Safety - Green)
    '#56B4E9',  # Type 5: Religious & Charity (Social - Light Blue)
    '#8255aa',  # Type 6: Leisure & Recreation (Social - Purple)
    '#AA4499',  # Type 7: Education & Training (Esteem - Rich Magenta)
    '#999999',  # Type 8: Professional & Legal Services (Esteem - Neutral Gray)
    '#c3a0dc',  # Type 9: Arts, Culture, & Creativity (Self-Actualization - Lavender)
    '#7F4F24',  # Type 10: Business & Economic Empowerment (Self-Actualization - Earthy Brown)
    '#5B9C5A',  # Type 11: Wholesale & Logistics (Safety - Forest Green)
    '#FF6347',  # Type 12: Lifestyle & Consumer Goods (Self-Actualization - Vibrant Red-Orange)
]



# Load precomputed data
cat_list = np.load('cat_list_for_figure_adjustment.npy')

cat2num_dict = {cat : mergedcat2num_dict[cat] for cat in cat_list}
color_list = [color_palette[cat2num_dict[cat]-1] for cat in cat_list]
print(len(color_list))
print(len(set(color_list)))
print(color_list)

cat2position_dict = dict(zip(cat_list, np.arange(len(cat_list))))

# Load pre-generated data for quick adjustment (from all_in_one_mixing.py)

G = nx.read_weighted_edgelist('G_for_figure_adjustment.weighted.edgelist')
measures = np.load('measures_for_figure_adjustment.npy', allow_pickle=True).item()
pos = np.load('pos_for_figure_adjustment.npy', allow_pickle=True).item()
df = pd.read_csv('df_for_figure_adjustment.csv')
#T = nx.read_weighted_edgelist('T_for_figure_adjustment.weighted.edgelist')
T = nx.read_weighted_edgelist('T_for_figure_adjustment_0.6013363028953229.weighted.edgelist')
#T = nx.read_weighted_edgelist('T_for_figure_adjustment_0.5449700199866756.weighted.edgelist')
#T = G.copy()
cat_list = np.load('cat_list_for_figure_adjustment.npy')

# Correct node labels: from '1','2','3' to 1,2,3
mapping = dict(zip(T, np.arange(len(T.nodes))))
T = nx.relabel_nodes(T, mapping)
mapping = dict(zip(G, np.arange(len(G.nodes))))
G = nx.relabel_nodes(G, mapping)



























#####################################################################################
# Functions

# Calculate absolute number of visits paid to each POI sector, by each CBG
def build_cbg_cat_abs(period):
    if(period=='normal'): cat_cbg_dict_to_use = cat_cbg_dict_normal
    elif(period=='covid'): cat_cbg_dict_to_use = cat_cbg_dict_covid
    elif(period=='reopen'): cat_cbg_dict_to_use = cat_cbg_dict_reopen
    cbg_cat_abs = np.zeros((num_cbgs, num_cats))
    for cbg_idx in range(num_cbgs):
        cbg = cbg_list[cbg_idx]
        for cat_idx in range(num_cats):
            cat = cat_list[cat_idx]
            try:
                cbg_cat_abs[cbg_idx, cat_idx] += cat_cbg_dict_to_use[cat][cbg]
            except:
                continue
    print('period: ', period, ', total visits: ', cbg_cat_abs.sum()) 
    return cbg_cat_abs


def construct_T(G, strong_link_threshold):
    T = nx.maximum_spanning_tree(G) #T = G
    print('len(list(T.edges)): ', len(list(T.edges)))
    for edge in list(G.edges):
        v0 = list(edge)[0]
        v1 = list(edge)[1]
        if(G.get_edge_data(v0,v1)['weight']>=strong_link_threshold):
            T.add_weighted_edges_from([(v0, v1, G.get_edge_data(v0,v1)['weight'])])
    return T

#####################################################################################
# Roots and parameters

root = os.getcwd()
parser = argparse.ArgumentParser()
parser.add_argument('--dataroot', default=os.path.join(root, 'data'),
                    help='Root to retrieve data.')
parser.add_argument('--saveroot', default=os.path.join('/data1/chenlin/sectoral-mobility', 'data'),#os.path.join(root, 'data'),
                    help='Root to save generated data.')
parser.add_argument('--figroot', default=os.path.join(root, 'figures'),
                    help='Root to save generated figure.')        
parser.add_argument('--safegraph_dataroot', default=os.path.join('/data/datasets/SafeGraph_new'),
                    help='Root of safegraph monthly patterns data.')
parser.add_argument('--threemonth_time_range_1', default=['2019-12','2020-01','2020-02'])                    
parser.add_argument('--threemonth_time_range_2', default=['2020-12','2021-01','2021-02'])
parser.add_argument('--threemonth_time_range_3', default=['2021-12','2022-01','2022-02'])
parser.add_argument('--msa', 
                    help='Abbreviation of MSA.')
parser.add_argument('--onlymsa', default=True, #False, action='store_true',
                    help='Only select visitations to CBGs belonging to the MSA.')
parser.add_argument('--centrality_type', default='eigenvector',
                    help='Centrality measure.')
parser.add_argument('--sym', default='max',
                    help='Use max or min to symmetrize the proximity matrix.')
parser.add_argument('--freq', default=True,  #default=TeFalse, action='store_true', #
                    help='If true, use frequency instead of RCA to construct the network.')
parser.add_argument('--visualize_network', default=False, action='store_true',
                    help='If true, visualize the sectoral network.') 
parser.add_argument('--noname', default=False, action='store_true',
                    help='If true, do not label sector names in the figure.')
parser.add_argument('--merge', default=True, #default=False, action='store_true',
                    help='If true, merge sectors according to the scheme in constants.py.')
parser.add_argument('--samesize', default=False, action='store_true',
                    help='If true, draw dots of same size in correlation figures.')     
parser.add_argument('--fixnaics', default=True, #default=False, action='store_true', 
                    help='If true, use poi_cat_dict to fix NAICS inconsistency.')   
parser.add_argument('--visualize_corr_mobility', default=False, action='store_true', 
                    help='If true, visualize correlation between centrality rank and mobility changes.')                                     
parser.add_argument('--visualize_corr_segregation', default=False, action='store_true', 
                    help='If true, visualize correlation between centrality rank and segregation changes.')                                   
parser.add_argument('--num_seg_groups', type=int, default=5, #10,
                    help='Num of CBG groups with different levels of income/minority rates.')                 
parser.add_argument('--reweight_cbg', default=False, action='store_true',
                    help='If true, reweight CBG visitations by the ratio of population and recorded devices.')
parser.add_argument('--agg_method', default='sum',
                    help='Method to aggregate POI mobility to sector level. Can be sum/mean.')
parser.add_argument('--num_samples', type=int, default=10, #100,
                    help='Num of samples to visualize CI for seg/mob regression lines.')
args = parser.parse_args() 

time_string_list = ['201912_202001_202002', '202012_202101_202102', '202112_202201_202202']
county_list = constants.msa2county_dict[constants.msa_abbrev2full_dict[args.msa]]
print(f'MSA: {args.msa}. Included counties: {county_list}')
print('Centrality type: ', args.centrality_type)
assert args.sym in ['min','max','sym']; print('Symmetrization: ', args.sym)
print('Use frequency instead of RCA?', args.freq)
print('Merge sectors?', args.merge)

freq_rca_str = 'freq' if args.freq else 'rca'

namestring, reweightcbg_string, agg_method_string = functions.obtain_name_strings(args)

# Load county FIPS data
county2fips_df = pd.read_csv(os.path.join(args.dataroot, 'US_FIPS_Codes.csv'), header=1, dtype=str)
county2fips_df['FIPS_combined'] = county2fips_df.apply(lambda x : x['FIPS State']+x['FIPS County'], axis=1) # 'Autauga':'01001'
# Map counties of interest to FIPS
county_fips_list = []
for county in county_list:
    county_fips_list.append(county2fips_df[(county2fips_df['State']==constants.state_abbrev2full_dict[county[1]]) & (county2fips_df['County Name']==county[0])]['FIPS_combined'].values[0])
print(county_fips_list)

# Load CBG information
cbg_info_df_loadpath = os.path.join(args.saveroot, f'cbg_info_df_new_{args.msa}.csv') # Use income data (and margins of error) from Safegraph Open Census Data
if(os.path.exists(cbg_info_df_loadpath)):
    cbg_info_df = pd.read_csv(cbg_info_df_loadpath)
    cbg_info_df['census_block_group'] = cbg_info_df['census_block_group'].apply(lambda x : '0'+str(int(float(x))) if len(str(int(float(x))))==11 else str(int(float(x)))) # int to str
else:
    print('Use obtain_cb_info.py to generate cbg_info_df. (Better with \'--renew\')')
    pdb.set_trace()
    
centrality_feat = 'centrality' #'centrality_rank'
corr_method = 'spearman'  #'pearson' #'spearman' 

######################################################################################################
# Generate monthly_df, reduction, recovery

# Check whether df has been generated
if(args.reweight_cbg):
    df_savepath_list = [os.path.join(args.saveroot, f'{time_string_list[i]}_monthly_df_cbgreweighted_{args.msa}.csv.gz') for i in range(len(time_string_list))]       
else:
    df_savepath_list = [os.path.join(args.saveroot, f'{time_string_list[i]}_monthly_df_scaled_{args.msa}.csv.gz') for i in range(len(time_string_list))] 
print('df_savepath_list: \n', df_savepath_list)


# Load or generate sector-CBG dictionary
if(args.reweight_cbg):
    dict_savepath_list = [os.path.join(args.dataroot, f'{time_string_list[i]}_cat_cbg_dict_topcat_cbgreweighted_fixnaics_{agg_method_string}{args.msa}.npy') for i in range(len(time_string_list))] 
else:
    dict_savepath_list = [os.path.join(args.dataroot, f'{time_string_list[i]}_cat_cbg_dict_topcat_scaled_fixnaics_{agg_method_string}{args.msa}.npy') for i in range(len(time_string_list))] 
print('dict_savepath_list: \n', dict_savepath_list)
for dict_savepath_idx in range(len(dict_savepath_list)):
    dict_savepath = dict_savepath_list[dict_savepath_idx]
    cat_cbg_dict = np.load(dict_savepath, allow_pickle=True).item()
  
    # Get rid of POI sectors with 0 visit
    print(len(cat_cbg_dict))
    cats_to_delete = []
    for key, value in cat_cbg_dict.items():
        if((len(value)==0) or (np.array(list(value.values())).sum()==0)):
            cats_to_delete.append(key)
    for key in cats_to_delete:
        del cat_cbg_dict[key]
    print(len(cat_cbg_dict))

    # Filter outside MSA/CZ CBGs
    geolimited_cat_cbg_dict = dict()
    for cat in cat_cbg_dict.keys():
        geolimited_cat_cbg_dict[cat] = dict()
    for cat in cat_cbg_dict.keys():
        this_dict = cat_cbg_dict[cat]
        for cbg in this_dict.keys():
            if(args.onlymsa):
                if(cbg[:5] in county_fips_list):
                    geolimited_cat_cbg_dict[cat][cbg] = this_dict[cbg]
            else:
                geolimited_cat_cbg_dict[cat][cbg] = this_dict[cbg]
    # Override
    cat_cbg_dict = geolimited_cat_cbg_dict

    # Merge sectors 
    if(args.merge):
        mergedcat_cbg_dict = dict()
        # Initialize
        for mergedcat in constants.cat_merge_dict.keys():
            mergedcat_cbg_dict[mergedcat] = dict()
        # Calculate
        for mergedcat in constants.cat_merge_dict.keys():
            for cat in constants.cat_merge_dict[mergedcat]:
                if(cat in cat_cbg_dict.keys()):
                    mergedcat_cbg_dict[mergedcat] = functions.sum_two_dicts(mergedcat_cbg_dict[mergedcat],cat_cbg_dict[cat])
        print(len(mergedcat_cbg_dict))
        # Get rid of 0-visit mergedcat's
        mergedcats_to_delete = []
        for mergedcat in constants.cat_merge_dict.keys():
            if((np.array(list(mergedcat_cbg_dict[mergedcat].values()))).sum()==0):
                mergedcats_to_delete.append(mergedcat)
        for mergedcat in mergedcats_to_delete:
            del mergedcat_cbg_dict[mergedcat]
        print('After removing 0-visit mergedcat\'s: ', len(mergedcat_cbg_dict))
    
    else: # Don't merge sectors
        mergedcat_cbg_dict = cat_cbg_dict

    # Override: from now on, all cat's means mergedcat's
    cat_cbg_dict = mergedcat_cbg_dict

    if(dict_savepath_idx==0):
        cat_cbg_dict_normal = cat_cbg_dict.copy()
    if(dict_savepath_idx==1):
        cat_cbg_dict_covid = cat_cbg_dict.copy()
    if(dict_savepath_idx==2):
        cat_cbg_dict_reopen = cat_cbg_dict.copy()

print(len(set(cat_cbg_dict_normal).intersection(set(cat_cbg_dict_covid)).intersection(set(cat_cbg_dict_reopen))))

# Obtain list of cbgs and poi sectors (cats)
cat_list = [cat for cat in cat_cbg_dict_normal.keys() if ((cat in cat_cbg_dict_covid.keys())&(cat in cat_cbg_dict_reopen.keys()))]
num_cats = len(cat_list); print('num_cats: ', num_cats)
cat_list_path = os.path.join(args.saveroot, f'cat_list_{args.msa}.npy')
if(not os.path.exists(cat_list_path)):
    np.save(cat_list_path, cat_list)
    print('File saved at: ', cat_list_path)
# cbg_list only corresponds to cat_cbg_dict_normal
cbg_list_path = os.path.join(args.saveroot, f'cbg_list_{args.msa}.npy')
if(os.path.exists(cbg_list_path)):
    cbg_list = np.load(cbg_list_path)
    cbg_list = list(cbg_list)
else:
    cbg_list = functions.get_cbg_list(cat_cbg_dict_normal, cat_list) # cat_cbg_dict_normal['Management of Companies and Enterprises']顺序会变
    np.save(cbg_list_path, cbg_list)
    print('File saved at: ', cbg_list_path)
    pdb.set_trace()
num_cbgs = len(cbg_list); print('num_cbgs: ', num_cbgs)

# Sum up
cat_all_abs_dict_normal, cat_all_abs_dict_covid, cat_all_abs_dict_reopen = dict(), dict(), dict()
for cat in cat_list:
    cat_all_abs_dict_normal[cat] = np.array(list(cat_cbg_dict_normal[cat].values())).sum()
    cat_all_abs_dict_covid[cat] = np.array(list(cat_cbg_dict_covid[cat].values())).sum()
    cat_all_abs_dict_reopen[cat] = np.array(list(cat_cbg_dict_reopen[cat].values())).sum()
print('Total visitations: ', np.array(list(cat_all_abs_dict_normal.values())).sum(), np.array(list(cat_all_abs_dict_covid.values())).sum(), np.array(list(cat_all_abs_dict_reopen.values())).sum())

# Calculate cat mobility reductions and recoveries
reduction, recovery = dict(), dict()
for cat_idx in range(num_cats):
    cat = cat_list[cat_idx]
    if(cat_all_abs_dict_normal[cat]!=0):
        reduction[cat] = (cat_all_abs_dict_normal[cat] - cat_all_abs_dict_covid[cat]) / cat_all_abs_dict_normal[cat]
        recovery[cat] = (cat_all_abs_dict_reopen[cat] - cat_all_abs_dict_normal[cat]) / cat_all_abs_dict_normal[cat]


######################################################################################################
# Build network

# Calculate absolute number of visits paid to each POI sector, by each CBG
cbg_cat_abs = build_cbg_cat_abs(period='normal') # Fix the network to be the normal period one

# Get rid of Canada CBGs (begin with 'CA')
drop_idx_list = []
df_contained_cbg_list = list(cbg_info_df['census_block_group'])
drop_list = list(set(cbg_list)-set(df_contained_cbg_list))
for cat in drop_list:
    drop_idx_list.append(cbg_list.index(cat))
print('Canada CBGs, len(drop_list): ', len(drop_list))
cbg_list = [cbg for cbg in cbg_list if(cbg not in drop_list)]
num_cbgs = len(cbg_list)
print('cbg_cat_abs.shape: ', cbg_cat_abs.shape)
cbg_cat_abs = np.delete(cbg_cat_abs, drop_idx_list, axis=0)
print('cbg_cat_abs.shape: ', cbg_cat_abs.shape)

# Count total visits paid by each CBG
start = time.time()
cbg_all_abs = cbg_cat_abs.sum(axis=1)

# Put CBG ids inside a dataframe
cbg_id_df = pd.DataFrame(data=cbg_list, columns=['census_block_group'])
# CBG population, income
cbg_info_df = pd.merge(cbg_id_df, cbg_info_df, on='census_block_group', how='left')
# Reorder CBGs according to their order in cbg_list
cbg_info_df['census_block_group'] = cbg_info_df['census_block_group'].astype('category')
cbg_info_df['census_block_group'].cat.reorder_categories(cbg_list, inplace=True)
cbg_info_df.sort_values('census_block_group', inplace=True)
cbg_info_df['census_block_group'] = cbg_info_df['census_block_group'].astype('category')
cbg_pop = np.array(list(cbg_info_df['population']))
# Divide into quantiles
separators = functions.get_separators(cbg_info_df, args.num_seg_groups, 'median_household_income', 'population', normalized=False)
cbg_info_df['median_household_income_quantile'] = cbg_info_df['median_household_income'].apply(lambda x : functions.assign_group(x, separators))
# Converting list to dictionary
cbg_list = list(cbg_info_df['census_block_group'])



if(args.freq): # Construct visitation frequency-based networks
    # Sector visitations per capita, by each CBG
    cbg_cat_percap = cbg_cat_abs / np.tile(cbg_pop, (num_cats,1)).T
    # Sector visitations per capita, aggregated over all CBGs
    all_pop = np.sum(cbg_pop)
    all_cat_percap = np.sum(cbg_cat_abs, axis=0) / all_pop
    # RCA according to visitations per capita
    cbg_cat_RCA = cbg_cat_percap / np.tile(all_cat_percap, (num_cbgs,1))   
else: # Construct visitation RCA-based networks
    # Count total visits paid by each CBG
    cbg_all_abs = cbg_cat_abs.sum(axis=1)
    # Calculate proportion of visits paid to each POI sector, by each CBG
    cbg_cat_prop = cbg_cat_abs / np.tile(cbg_all_abs, (num_cats,1)).T
    # Calculate proportion of visits paid to each POI sector, aggregated over all CBGs
    all_all_abs = cbg_cat_abs.sum()
    all_cat_prop = np.zeros(num_cats)
    for cat_idx in range(num_cats):
        cat = cat_list[cat_idx]
        all_cat_prop[cat_idx] = np.array(list(cat_cbg_dict_normal[cat].values())).sum() / all_all_abs
    # Calculate RCA of each CBG in visiting each POI sector
    cbg_cat_RCA = cbg_cat_prop / np.tile(all_cat_prop, (num_cbgs,1))   

# Dichotomization
cbg_cat_RCA[cbg_cat_RCA>1] = 1
cbg_cat_RCA[cbg_cat_RCA<1] = 0

# Calculate proximity between POI sectors
cat_proximity = np.zeros((num_cats, num_cats))
for idx_1 in range(num_cats):
    for idx_2 in range(num_cats):
        set_1 = set(np.nonzero(cbg_cat_RCA[:,idx_1])[0])
        set_2 = set(np.nonzero(cbg_cat_RCA[:,idx_2])[0])
        if(len(set_1)!=0):
            con_prop_12 = len(set_1.intersection(set_2)) / len(set_1)
        else:
            con_prop_12 = 0
        if(len(set_2)!=0):
            con_prop_21 = len(set_1.intersection(set_2)) / len(set_2)
        else:
            con_prop_21 = 0
        if(args.sym=='min'):
            cat_proximity[idx_1, idx_2] = min([con_prop_12, con_prop_21])
        elif(args.sym=='max'):
            cat_proximity[idx_1, idx_2] = max([con_prop_12, con_prop_21])
        elif(args.sym=='sym'):
            cat_proximity[idx_1, idx_2] = len(set_1.intersection(set_2)) / (len(set_1)*len(set_2)) * num_cbgs - 1
print('cat_proximity matrix constructed. Used time: ', time.time()-start)

# Label each sector as the top sector it belongs (first two digits of NAICS code)
belonged_sector_list = functions.label_topsector(cat_list)
sectors = list(set(belonged_sector_list))
color_list = [constants.sector2num_dict[sector] for sector in belonged_sector_list]

# Set node sizes according to total visits
node_size_array = np.zeros(len(cat_list))
for cat_idx in range(len(cat_list)):
    cat = cat_list[cat_idx]
    #node_size_array[cat_idx] = int(math.pow(cat_all_abs_dict_normal[cat], 1/3) * 10)
    node_size_array[cat_idx] = int(math.pow(cat_all_abs_dict_normal[cat], 1/2) * 0.3)

# Construct POI sector network (unipartite, unweighted)
G = nx.from_numpy_array(cat_proximity)
# Remove self loops from G (does not affect centrality)
G.remove_edges_from(list(nx.selfloop_edges(G)))

# Set node attribute: total visitation
node_weights = dict(zip(np.arange(len(cat_all_abs_dict_normal.keys())), list(cat_all_abs_dict_normal.values())))
nx.set_node_attributes(G, node_weights, 'weight')

# Obtain labels for graph nodes
labels = dict(zip(list(G.nodes), cat_list))

# Calculate centrality & set figure title
if(args.centrality_type=='degree'):
    G, measures, fig_title = functions.set_centrality(G, args.centrality_type, cat_proximity)
else:
    G, measures, fig_title = functions.set_centrality(G, args.centrality_type)
# Range of centrality
min_centrality = np.round(np.min(np.array(list(measures.values()))), 4)
max_centrality = np.round(np.max(np.array(list(measures.values()))), 4)
print(f'Centrality, min: {min_centrality}, max: {max_centrality}, range: {max_centrality-min_centrality}')

# Check poi sectors with highest/lowest centrality
sorted = list(np.argsort(np.array(list(measures.values()))))
print('\nLowest centrality: ')
for idx in sorted[:30]:
    print(f'\'{cat_list[idx]}\'')
print('\nHighest centrality: ')
for idx in sorted[::-1][:30]:
    print(f'\'{cat_list[idx]}\'')


# Maximum Spanning Tree (MST)
# Remove self loops from adjacency matrix
for i in range(cat_proximity.shape[0]):
    cat_proximity[i][i] = 0 
cat_proximity_triu = np.triu(cat_proximity) # Extract the upper triangle values
strong_link_threshold = np.sort(cat_proximity_triu.reshape(1,-1))[0][::-1][cat_proximity_triu.shape[0]*2]

T = construct_T(G, strong_link_threshold)
print('len(list(T.edges)): ', len(list(T.edges)))
print('spanning tree + heavy edges: nodes = %s, edges = %s' % (T.number_of_nodes(), T.number_of_edges()))
print('strong_link_threshold: ', strong_link_threshold)
print('Average node degree: ', np.array(list(dict(T.degree()).values())).mean())
#nx.write_weighted_edgelist(T, os.path.join(args.dataroot, f'T_for_figure_adjustment_{strong_link_threshold}.weighted.edgelist'))


if(args.visualize_network):
    # Visualization
    plt.figure(figsize=(36,30))
    # Set network layout
    pos = nx.spring_layout(T, k=1/math.sqrt(len(list(T.nodes())))*1.4, seed=1234) # 设置网络布局 #排斥力
    # Normalize node colors
    norm = mpl.colors.Normalize(vmin=np.min(np.array(list(measures.values()))), vmax=np.max(np.array(list(measures.values()))))
    # Draw nodes
    nodes = nx.draw_networkx_nodes(
        T, pos, 
        node_size=node_size_array, nodelist=measures.keys(),
        cmap=plt.cm.Reds, #plt.cm.gist_heat, #plt.cm.hot, #plt.cm.YlOrRd,  #plt.cm.Reds
        node_color=norm(list(measures.values())), #list(measures.values()), #cmap=plt.cm.tab20, node_color=color_list,
        linewidths=5, #3, 
        edgecolors='slategrey' #'slategray' #'red' #'lightgrey' #'white' #'k'
        )
    # Draw other edges
    nx.draw_networkx_edges(
        T, pos, edgelist=G.edges()-T.edges(),
        width=0.8, 
        edge_color='lightgrey', 
        )
    # Draw MST and large-weighted edges
    edges, weights = zip(*nx.get_edge_attributes(T,'weight').items())
    nx.draw_networkx_edges(
        T, pos, 
        width=np.power(np.array((list(weights)))*10, 10) * 3e-8, #5, #1.4, 
        edge_color='midnightblue', #edge_color=weights, edge_cmap=plt.cm.Greys
        ) # 画边
    # Label nodes
    #nx.draw_networkx_labels(G,pos,labels,font_size=8) 
    # Remove axis
    plt.axis('off') 
    # Set color bar
    cb = plt.colorbar(nodes, shrink=0.7, aspect=35)
    cb.set_label(label='Sector Centrality', fontsize=45) #, weight='bold')
    cb.ax.tick_params(labelsize=20)

    # Save figure
    fig_savepath = os.path.join(args.figroot, f'network_mst_topcat_{args.msa}.png')
    plt.savefig(fig_savepath, bbox_inches='tight')
    print('Figure saved at: ', fig_savepath)

    # Output files for quickly adjusting figure in colab (temp) 
    '''
    nx.write_weighted_edgelist(T, os.path.join(args.dataroot, 'T_for_figure_adjustment.weighted.edgelist'))
    nx.write_weighted_edgelist(G, os.path.join(args.dataroot, 'G_for_figure_adjustment.weighted.edgelist'))
    np.save(os.path.join(args.dataroot, 'measures_for_figure_adjustment.npy'), measures)
    np.save(os.path.join(args.dataroot, 'pos_for_figure_adjustment.npy'), pos)
    np.save(os.path.join(args.dataroot, 'cat_list_for_figure_adjustment.npy'), cat_list)
    '''

    pdb.set_trace()


######################################################################################################
# Analyze correlation between centrality rank and mobility reduction / mobility recovery

num2sector = {}
count = 0
for node in G.nodes():
    num2sector[node] = cat_list[count]
    count += 1
# Reverse dict, to map sectors to node numbers
sector2num = dict(zip(num2sector.values(), num2sector.keys()))

# Construct dict to map sectors to centrality measures
centrality = dict()
for key,value in sector2num.items():
    centrality[key] = measures[sector2num[key]]

# len(reduction) is likely to be smaller than len(list(measures.values())), because it only takes the overlapping nonzeros of two time periods.
# If a sector is not included in reduction, delete it from measures
print('len(centrality): ', len(centrality))  
keys_to_delete = []
for key,value in centrality.items():
    if(key not in reduction):
        keys_to_delete.append(key)
for key in keys_to_delete:
    try:
        del centrality[key]
    except:
        continue
print('len(centrality): ', len(centrality))  

final_cat_list = [key for key in list(reduction.keys()) if ((key in list(centrality.keys())) & (key in list(recovery.keys())))]
print('len(final_cat_list): ', len(final_cat_list))
functions.check_corr(final_cat_list, centrality, reduction, recovery)


# Construct df for seaborn
df = pd.DataFrame(columns=['cat', 'centrality', 'reduction', 'recovery', 'sector', 
                           'visits_normal', 'visits_covid', 'visits_reopen'])
for cat_idx in range(len(final_cat_list)):
    cat = final_cat_list[cat_idx]
    df.loc[len(df)] = [cat, centrality[cat], reduction[cat], recovery[cat], belonged_sector_list[cat_idx], 
                       cat_all_abs_dict_normal[cat], cat_all_abs_dict_covid[cat], cat_all_abs_dict_reopen[cat]]
print('len(df): ', len(df))
df['centrality_rank'] = df['centrality'].rank(ascending=False, pct=True)
print('\nMSA: ', args.msa)
print(f'\n{corr_method} correlation between mobility change and {centrality_feat}: ')
print('Reduction: ', np.round(df[centrality_feat].corr(df['reduction'], method=corr_method), 4)) #print(df['centrality_rank'].corr(df['reduction_rank'], method='spearman'))
print('Recovery: ',  np.round(df[centrality_feat].corr(df['recovery'], method=corr_method), 4)) 
# Save centrality rank (to be used in fit_preference_function.py & visualize_sectoral_segregation.py)
file_savepath = os.path.join(args.saveroot, f'cat_summary_df_{args.sym}_{freq_rca_str}_{args.msa}.csv')
if(not(os.path.exists(file_savepath))): 
    df.to_csv(file_savepath, index=False)
print('File saved at: ', file_savepath)


######################################################################################################
# Analyze correlation between centrality rank and mobility resilience area


# Visualization
# Set node sizes according to total visits
node_size_array = np.zeros(len(df))
for idx in range(len(df)):
    #node_size_array[idx] = int(math.pow(np.array(df.loc[idx, 'visits_normal']), 1/2.5) * 10)
    node_size_array[idx] = int(math.pow(np.array(df.loc[idx, 'visits_normal']), 1/1.5) * 0.1)
# Set fig savepath
fig_namestring = namestring
if(args.noname): fig_namestring = fig_namestring + 'noname_' 
if(args.samesize): fig_namestring = fig_namestring + 'samesize_'  
# Set node color
colored = False


######################################################################################################
# Analyze change in population mixing
 
# Generate or load stablepoi_dict (POIs that persist through three periods)
stablepoi_list_path = os.path.join(args.saveroot, f'stablepoi_list_msa_{args.msa}.pkl')
with open(stablepoi_list_path, 'rb') as f:
    stablepoi_list = pickle.load(f)
print('Num of stable pois: ', len(stablepoi_list))


if(args.reweight_cbg):
    poi_segregation_df_path = os.path.join(args.saveroot, f'poi_segregation_df_cbgreweighted_{args.num_seg_groups}_{args.msa}.csv')
else:
    poi_segregation_df_path = os.path.join(args.saveroot, f'poi_segregation_df_{args.num_seg_groups}_{args.msa}.csv')
poi_segregation_df = pd.read_csv(poi_segregation_df_path)

# Calculate changes
poi_segregation_df.dropna(axis=0, how='any', inplace=True)
poi_segregation_df['income_seg_change1'] = (poi_segregation_df['income_seg_covid'] - poi_segregation_df['income_seg_normal']) / poi_segregation_df['income_seg_normal']
poi_segregation_df['income_seg_change2'] = (poi_segregation_df['income_seg_reopen'] - poi_segregation_df['income_seg_normal']) / poi_segregation_df['income_seg_normal']

# Obtain cat for each POI
for cat in list(df['cat']):
    top_categories = constants.cat_merge_dict[cat]
    selected_rows = poi_segregation_df[poi_segregation_df['top_category'].isin(top_categories)]
    poi_segregation_df.loc[selected_rows.index, 'cat'] = cat
    poi_segregation_df.loc[selected_rows.index, 'centrality'] = centrality[cat]
    poi_segregation_df.loc[selected_rows.index, 'centrality_rank'] = df[df['cat']==cat]['centrality_rank'].item()


# Project to sector level
cat_segregation_df = pd.DataFrame(columns=['cat', 
                                           'income_seg_normal','income_seg_covid', 'income_seg_reopen',
                                           ])
minimum_pois_per_cat = 0 #100 #50
valid_cat_list = [cat for cat in list(df['cat']) if len(poi_segregation_df[poi_segregation_df['cat']==cat]) >= minimum_pois_per_cat]
print(f'After selecting cats with at least {minimum_pois_per_cat} POIs, len(valid_cat_list):', len(valid_cat_list))
cat_segregation_df['cat'] = valid_cat_list 

for cat_idx in range(len(cat_list)):
    cat = cat_list[cat_idx]
    top_categories = constants.cat_merge_dict[cat]
    this_df = poi_segregation_df[poi_segregation_df['top_category'].isin(top_categories)]
    this_df = this_df[~np.isinf(this_df['income_seg_change1'])]
    for name in ['normal', 'covid', 'reopen', 'change1', 'change2']:
        cat_segregation_df.loc[cat_idx, f'income_seg_{name}'] = np.mean(this_df[f'income__seg_{name}']) # np.median()
        cat_segregation_df.loc[cat_idx, f'income__seg_{name}_std'] = np.std(this_df[f'income__seg_{name}'])
    

df = pd.merge(df, cat_segregation_df, on='cat')
# Income segregation
print(f'\n{corr_method} correlation between income segregation and {centrality_feat}:')
print('Segregation change @covid:', np.round(df[centrality_feat].astype('float64').corr(df['income_seg_change1'].astype('float64'), method=corr_method), 4)) 


if(args.visualize_corr_segregation):
    fig_savepath_5 = os.path.join(args.figroot, f'{fig_namestring}corr_{args.centrality_type}centralityrank_income_segregationchange1_{args.num_seg_groups}groups_{args.msa}.svg') #png
    visualize_correlation(df, f'income_seg_change1', fig_savepath_5, samesize=args.samesize, colored=colored, centrality_feat=centrality_feat, draw_regression=True, regression_level='sector', poi_df=poi_segregation_df, num_samples=args.num_samples) #draw_regression=False


if(args.visualize_corr_mobility):
    space_string = 'msa'
    onlystablepois_string = '_onlystablepois_'
    combined_dict_normal_path = os.path.join(args.saveroot, f'combined_dict_{space_string}{onlystablepois_string}{reweightcbg_string}{args.msa}.pkl.gz')
    combined_dict_covid_path = os.path.join(args.saveroot, f'combined_dict_covid_{space_string}{onlystablepois_string}{reweightcbg_string}{args.msa}.pkl.gz')
    combined_dict_path_list = [combined_dict_normal_path, combined_dict_covid_path] #, combined_dict_reopen_path
    for period_idx in range(len(combined_dict_path_list)):
        combined_dict_path = combined_dict_path_list[period_idx]
        combined_dict = functions.load_combined_dict(combined_dict_path)       
        if(period_idx==0): combined_dict_normal = combined_dict.copy()
        elif(period_idx==1): combined_dict_covid = combined_dict.copy()
    cbg2poi_od_normal, poi_list = combined_dict_normal['cbg2poi_od'], combined_dict_normal['poi_list']
    cbg2poi_od_covid = combined_dict_covid['cbg2poi_od']
    # Collect information into dataframe
    poi_mobility_df = pd.DataFrame({'placekey': poi_list, 
                                    'visits_normal': cbg2poi_od_normal.sum(axis=0), 
                                    'visits_covid': cbg2poi_od_covid.sum(axis=0)})
    poi_mobility_df['reduction'] = (poi_mobility_df['visits_normal'] - poi_mobility_df['visits_covid']) / poi_mobility_df['visits_normal']
    # Remove infs and nans
    poi_mobility_df[np.isinf(poi_mobility_df['reduction'])] = np.nan
    poi_mobility_df.dropna(axis=0, how='any', inplace=True)    
    # Remove outliers
    poi_mobility_df = poi_mobility_df[poi_mobility_df['visits_normal']>1000]
    poi_mobility_df = pd.merge(poi_mobility_df, poi_segregation_df[['placekey', 'cat', 'centrality', 'centrality_rank']], on='placekey', how='inner')

    fig_savepath_1 = os.path.join(args.figroot, f'{fig_namestring}corr_{args.centrality_type}centralityrank_mobreduction_{args.msa}.svg') #png
    #visualize_correlation(df, f'reduction', fig_savepath_1, samesize=args.samesize, colored=colored, centrality_feat=centrality_feat, draw_regression=True, regression_level='poi', poi_df=poi_mobility_df, num_samples=args.num_samples)
    visualize_correlation(df, f'reduction', fig_savepath_1, samesize=args.samesize, colored=colored, centrality_feat=centrality_feat, draw_regression=True, regression_level='sector', poi_df=poi_mobility_df, num_samples=args.num_samples)

pdb.set_trace()
