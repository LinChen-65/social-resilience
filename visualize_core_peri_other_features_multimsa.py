# python visualize_core_peri_other_features_multimsa.py

# pyright: reportMissingImports=false, reportUnboundVariable=false, reportGeneralTypeIssues=false, reportOptionalSubscript=false

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

#####################################################################################
# Functions

def calculate_ci_for_median(data, n_bootstraps=1000, confidence_level=0.95):
    confidence_level = confidence_level * 100
    n_bootstraps = 1000 # Number of bootstrap samples
    bootstrapped_medians = np.median(np.random.choice(data, (len(data), n_bootstraps)), axis=0) # Bootstrap process
    interval = np.percentile(bootstrapped_medians, [(100-confidence_level)/2, 100-(100-confidence_level)/2]) # 95% CI
    return interval
    

def calculate_single_period_bar(data_dict, period):
    plt.figure(figsize=(14, 6))
    core_medians = [np.median(data_dict[msa][f'core_{period}']) for msa in msa_list]
    core_ci = [calculate_ci_for_median(data_dict[msa][f'core_{period}']) for msa in msa_list]
    core_margin_error = [(core_ci[i][1] - core_ci[i][0]) / 2 for i in range(len(msa_list))]
    peri_medians = [np.median(data_dict[msa][f'peri_{period}']) for msa in msa_list]
    peri_ci = [calculate_ci_for_median(data_dict[msa][f'peri_{period}']) for msa in msa_list]
    peri_margin_error = [(peri_ci[i][1] - peri_ci[i][0]) / 2 for i in range(len(msa_list))]
    return core_medians, core_margin_error, peri_medians, peri_margin_error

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
# Load data

msa_list = ['NewYork', 'LosAngeles', 'Chicago', 'Dallas', 'Houston', 'Washington', 'Philadelphia', 'Atlanta', 'Miami', 'Phoenix'] 

covered_cbgs_dict_path = os.path.join(args.saveroot, f'core_peri_covered_cbgs_dict_covid_10msa.npy')
median_dwell_dict_path = os.path.join(args.saveroot, f'core_peri_median_dwell_dict_covid_10msa.npy')
hourly_popularity_dict_path = os.path.join(args.saveroot, f'core_peri_hourly_popularity_dict_covid_10msa.npy')

covered_cbgs_dict = np.load(covered_cbgs_dict_path, allow_pickle=True).item()
median_dwell_dict = np.load(median_dwell_dict_path, allow_pickle=True).item()
hourly_popularity_dict = np.load(hourly_popularity_dict_path, allow_pickle=True).item()

######################################################################################################
# Visualization

#######################################################
# Visualization, hourly popularity

# Each period
for period in ['pre_disaster', 'in_disaster']:
    core_medians, core_margin_error, peri_medians, peri_margin_error = calculate_single_period_bar(hourly_popularity_dict, period)
    if(period=='pre_disaster'):
        core_medians_pre_disaster, core_margin_error_pre_disaster = core_medians.copy(), core_margin_error.copy()
        peri_medians_pre_disaster, peri_margin_error_pre_disaster = peri_medians.copy(), peri_margin_error.copy()
    elif(period=='in_disaster'):
        core_medians_in_disaster, core_margin_error_in_disaster = core_medians.copy(), core_margin_error.copy()
        peri_medians_in_disaster, peri_margin_error_in_disaster = peri_medians.copy(), peri_margin_error.copy()


# Both period
plt.figure(figsize=(14, 6))
x = np.arange(len(msa_list))  # the label locations
bar_width = 0.35
plt.bar(x - bar_width/2, peri_medians_pre_disaster, bar_width, yerr=peri_margin_error_pre_disaster, color='cornflowerblue', alpha=0.8, edgecolor='black',capsize=5, label='Peripheral POIs, pre-disaster', zorder=10) #color='royalblue', alpha=0.4,
plt.bar(x - bar_width/2, core_medians_pre_disaster, bar_width, yerr=core_margin_error_pre_disaster, color='salmon', alpha=0.8, edgecolor='black',capsize=5, label='Core POIs, pre-disaster') #hatch='/',  #color='firebrick', alpha=0.4,
plt.bar(x + bar_width/2, peri_medians_in_disaster, bar_width, yerr=peri_margin_error_in_disaster, color='royalblue', edgecolor='black',capsize=5, label='Peripheral POIs, in-disaster', zorder=10) #, alpha=0.8
plt.bar(x + bar_width/2, core_medians_in_disaster, bar_width, yerr=core_margin_error_in_disaster, color='firebrick', alpha=0.8, edgecolor='black',capsize=5, label='Core POIs, in-disaster') #hatch='/', 
plt.xticks(x, msa_list, fontsize=21, rotation=20, ha='right', fontproperties=gill_sans)
plt.yticks(fontsize=16, fontproperties=gill_sans)
plt.ylabel('Entropy of hourly popularity', fontsize=24, fontproperties=gill_sans)
#plt.legend(fontsize=14)
fig_savepath = os.path.join(args.figroot, f'fig4h.svg')  #png
plt.savefig(fig_savepath, bbox_inches='tight')
print('Figure saved at: ', fig_savepath)


#######################################################
# Visualization, median dwell: bar plot (median+ci)

# Each period
for period in ['pre_disaster', 'in_disaster']:
    core_medians, core_margin_error, peri_medians, peri_margin_error = calculate_single_period_bar(median_dwell_dict, period)
    if(period=='pre_disaster'):
        core_medians_pre_disaster, core_margin_error_pre_disaster = core_medians.copy(), core_margin_error.copy()
        peri_medians_pre_disaster, peri_margin_error_pre_disaster = peri_medians.copy(), peri_margin_error.copy()
    elif(period=='in_disaster'):
        core_medians_in_disaster, core_margin_error_in_disaster = core_medians.copy(), core_margin_error.copy()
        peri_medians_in_disaster, peri_margin_error_in_disaster = peri_medians.copy(), peri_margin_error.copy()

# Both period
plt.figure(figsize=(14, 6))
x = np.arange(len(msa_list))  # the label locations
bar_width = 0.35
plt.bar(x - bar_width/2, peri_medians_pre_disaster, bar_width, yerr=peri_margin_error_pre_disaster, color='cornflowerblue', alpha=0.8, edgecolor='black',capsize=5, label='Peripheral POIs, pre-disaster') #color='royalblue', alpha=0.4, 
plt.bar(x - bar_width/2, core_medians_pre_disaster, bar_width, yerr=core_margin_error_pre_disaster, color='salmon', alpha=0.8, edgecolor='black',capsize=5, label='Core POIs, pre-disaster', zorder=10) #hatch='/',  #color='firebrick', alpha=0.4, 
plt.bar(x + bar_width/2, peri_medians_in_disaster, bar_width, yerr=peri_margin_error_in_disaster, color='royalblue', edgecolor='black',capsize=5, label='Peripheral POIs, in-disaster') #, alpha=0.8
plt.bar(x + bar_width/2, core_medians_in_disaster, bar_width, yerr=core_margin_error_in_disaster, color='firebrick', alpha=0.8, edgecolor='black',capsize=5, label='Core POIs, in-disaster', zorder=10) #hatch='/', 
plt.xticks(x, msa_list, fontsize=21, rotation=20, ha='right', fontproperties=gill_sans)
plt.yticks(fontsize=16, fontproperties=gill_sans)
plt.ylabel('Median dwell time (min)', fontsize=24, fontproperties=gill_sans)
#plt.legend(fontsize=14)
fig_savepath = os.path.join(args.figroot, f'fig4f.svg') #png
plt.savefig(fig_savepath, bbox_inches='tight')
print('Figure saved at: ', fig_savepath)


#######################################################
# Visualization, covered cbgs: bar plot (median+ci)

# Each period
for period in ['pre_disaster', 'in_disaster']:
    core_medians, core_margin_error, peri_medians, peri_margin_error = calculate_single_period_bar(covered_cbgs_dict, period)
    if(period=='pre_disaster'):
        core_medians_pre_disaster, core_margin_error_pre_disaster = core_medians.copy(), core_margin_error.copy()
        peri_medians_pre_disaster, peri_margin_error_pre_disaster = peri_medians.copy(), peri_margin_error.copy()
    elif(period=='in_disaster'):
        core_medians_in_disaster, core_margin_error_in_disaster = core_medians.copy(), core_margin_error.copy()
        peri_medians_in_disaster, peri_margin_error_in_disaster = peri_medians.copy(), peri_margin_error.copy()

# Both periods
plt.figure(figsize=(14, 6))
x = np.arange(len(msa_list))  # the label locations
bar_width = 0.35
plt.bar(x - bar_width/2, peri_medians_pre_disaster, bar_width, yerr=peri_margin_error_pre_disaster, color='cornflowerblue', alpha=0.8, edgecolor='black',capsize=5, label='Peripheral POIs, pre-disaster', zorder=10) #color='royalblue', alpha=0.4,
plt.bar(x - bar_width/2, core_medians_pre_disaster, bar_width, yerr=core_margin_error_pre_disaster, color='salmon', alpha=0.8, edgecolor='black',capsize=5, label='Core POIs, pre-disaster') #hatch='/',  #color='firebrick', alpha=0.4, 
plt.bar(x + bar_width/2, peri_medians_in_disaster, bar_width, yerr=peri_margin_error_in_disaster, color='royalblue', edgecolor='black',capsize=5, label='Peripheral POIs, in-disaster', zorder=10) #alpha=0.8, 
plt.bar(x + bar_width/2, core_medians_in_disaster, bar_width, yerr=core_margin_error_in_disaster, color='firebrick', alpha=0.8, edgecolor='black',capsize=5, label='Core POIs, in-disaster') #hatch='/', 
plt.xticks(x, msa_list, fontsize=21, rotation=20, ha='right', fontproperties=gill_sans)
plt.yticks(fontsize=16, fontproperties=gill_sans)
plt.ylabel('Median of covered CBGs', fontsize=24, fontproperties=gill_sans)
#plt.legend(fontsize=14)
fig_savepath = os.path.join(args.figroot, f'fig4g.svg') #png
plt.savefig(fig_savepath, bbox_inches='tight')
print('Figure saved at: ', fig_savepath)
