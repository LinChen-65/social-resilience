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