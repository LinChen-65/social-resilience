# python visualize_core_peri_visit_distances_multimsa.py 

# pyright: reportMissingImports=false, reportUnboundVariable=false, reportGeneralTypeIssues=false, reportOptionalSubscript=false

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

#####################################################################################
# Functions

def define_box_properties(plot_name, color_code, label):
    for k, v in plot_name.items():
        plt.setp(plot_name.get(k), color=color_code)
    # use plot function to draw a small line to name the legend.
    plt.plot([], c=color_code, label=label)
    plt.legend(fontsize=13)


def calculate_ci_for_median(data, n_bootstraps=1000, confidence_level=0.95):
    confidence_level = confidence_level * 100
    n_bootstraps = 1000 # Number of bootstrap samples
    bootstrapped_medians = np.median(np.random.choice(data, (len(data), n_bootstraps)), axis=0) # Bootstrap process
    interval = np.percentile(bootstrapped_medians, [(100-confidence_level)/2, 100-(100-confidence_level)/2]) # 95% CI
    return interval

#####################################################################################
# Roots and parameters

root = os.getcwd()
parser = argparse.ArgumentParser()
parser.add_argument('--dataroot', default=os.path.join(root, 'data'),
                    help='Root to retrieve data.')
parser.add_argument('--figroot', default=os.path.join(root, 'figures'),
                    help='Root to save generated figure.')                                              
parser.add_argument('--gill_sans_path', default=os.path.join(root, 'gill-sans-mt.ttf'), 
                    help='Path to the Gill Sans font.')
args = parser.parse_args() 

# Create a FontProperties object
gill_sans = FontProperties(fname=args.gill_sans_path) # Downloaded from: https://freefontdownload.org/en/gill-sans-mt.font
# Create new fonts with size
gill_sans_24 = FontProperties(fname=args.gill_sans_path, size=24)
gill_sans_18 = FontProperties(fname=args.gill_sans_path, size=18)
gill_sans_16 = FontProperties(fname=args.gill_sans_path, size=16)
gill_sans_14 = FontProperties(fname=args.gill_sans_path, size=14)

######################################################################################################

msa_list = ['NewYork', 'LosAngeles', 'Chicago', 'Dallas', 'Houston', 'Washington', 'Philadelphia', 'Atlanta', 'Miami', 'Phoenix']
core_peri_dict_savepath_list = [os.path.join(args.dataroot, 'core_peri_visit_dist_10msas_covid_pre_disaster.npy'), os.path.join(args.dataroot, 'core_peri_visit_dist_10msas_covid_in_disaster.npy')]
for core_peri_dict_savepath in core_peri_dict_savepath_list:
    core_peri_dict = np.load(core_peri_dict_savepath, allow_pickle=True).item()
    if('pre_disaster' in core_peri_dict_savepath):
        core_peri_dict_pre_disaster = {key:value for key,value in core_peri_dict.items()}
    elif('in_disaster' in core_peri_dict_savepath):
        core_peri_dict_in_disaster = {key:value for key,value in core_peri_dict.items()}

    core_medians = [np.median(core_peri_dict[msa][0]) for msa in msa_list]
    core_ci = [calculate_ci_for_median(core_peri_dict[msa][0]) for msa in msa_list]
    core_margin_error = [(core_ci[i][1] - core_ci[i][0]) / 2 for i in range(len(msa_list))]
    peri_medians = [np.median(core_peri_dict[msa][1]) for msa in msa_list]
    peri_ci = [calculate_ci_for_median(core_peri_dict[msa][1]) for msa in msa_list]
    peri_margin_error = [(peri_ci[i][1] - peri_ci[i][0]) / 2 for i in range(len(msa_list))]
    if('pre_disaster' in core_peri_dict_savepath):
        core_medians_pre_disaster = core_medians.copy()
        core_margin_error_pre_disaster = core_margin_error.copy()
        peri_medians_pre_disaster = peri_medians.copy()
        peri_margin_error_pre_disaster = peri_margin_error.copy()
    elif('in_disaster' in core_peri_dict_savepath):
        core_medians_in_disaster = core_medians.copy()
        core_margin_error_in_disaster = core_margin_error.copy()
        peri_medians_in_disaster = peri_medians.copy()
        peri_margin_error_in_disaster = peri_margin_error.copy()


# Visualization
plt.figure(figsize=(14, 6))
x = np.arange(len(msa_list))  # the label locations
bar_width = 0.35
bar1 = plt.bar(x - bar_width/2, peri_medians_pre_disaster, bar_width, yerr=peri_margin_error_pre_disaster, color='cornflowerblue', alpha=0.8, edgecolor='black',capsize=5, label='Peripheral POIs, pre-disaster') # color='royalblue', alpha=0.4,
bar2 = plt.bar(x - bar_width/2, core_medians_pre_disaster, bar_width, yerr=core_margin_error_pre_disaster, color='salmon', alpha=0.8, edgecolor='black',capsize=5, label='Core POIs, pre-disaster') #hatch='/',  #color='firebrick', alpha=0.4, 
bar3 = plt.bar(x + bar_width/2, peri_medians_in_disaster, bar_width, yerr=peri_margin_error_in_disaster, color='royalblue', edgecolor='black',capsize=5, label='Peripheral POIs, in-disaster') #, alpha=0.8
bar4 = plt.bar(x + bar_width/2, core_medians_in_disaster, bar_width, yerr=core_margin_error_in_disaster, color='firebrick', alpha=0.8, edgecolor='black',capsize=5, label='Core POIs, in-disaster') #hatch='/', 
plt.xticks(x, msa_list, fontsize=21, rotation=20, ha='right', fontproperties=gill_sans)
plt.yticks(fontsize=16, fontproperties=gill_sans)
plt.ylabel('Median Visitation Distance (km)', fontsize=24, fontproperties=gill_sans)
fig_savepath = os.path.join(args.figroot, f'fig4e.svg')  #png
plt.savefig(fig_savepath, bbox_inches='tight')
print('Figure saved at: ', fig_savepath)

# Create a new figure for the legend
legend_fig = plt.figure(figsize=(10, 2))  # Adjust size for a single row legend
plt.legend(handles=[bar1, bar2, bar3, bar4], labels=['Peripheral Venues, pre-disaster', 'Core Venues, pre-disaster', 'Peripheral Venues, in-disaster', 'Core Venues, in-disaster'],fontsize=14, ncol=4, loc='center') #['Peripheral Places, pre-disaster', 'Core Places, pre-disaster', 'Peripheral Places, in-disaster', 'Core Places, in-disaster']  # Set ncol to the number of labels
plt.axis('off')  # Turn off the axis
legend_savepath = os.path.join(args.figroot, 'fig4_efgh_legend.svg') #png
plt.savefig(legend_savepath, bbox_inches='tight')
print('Legend figure saved at: ', legend_savepath)
