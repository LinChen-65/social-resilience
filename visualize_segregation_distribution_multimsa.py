# python visualize_segregation_distribution_multimsa.py 

# pyright: reportMissingImports=false, reportUnboundVariable=false, reportGeneralTypeIssues=false, reportOptionalSubscript=false

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import seaborn as sns
import constants

#####################################################################################
# Functions

def draw_violin_for_corr(data, fig_savepath, orient='vertical'):
    if(orient=='vertical'):
        plt.figure(figsize=(4,6))
        sns.violinplot(data=data, inner="point", color="lightcoral")
        plt.scatter(np.zeros(len(data)), data, color='red', s=100, edgecolor='black', alpha=0.7) # Overlay individual points with larger size and different color
        plt.xticks([0], [''], fontsize=17)
        plt.ylim(0,1)
        plt.ylabel('Correlation with Average Pattern', fontsize=20)
    elif(orient=='horizontal'):
        plt.figure(figsize=(6,3))
        sns.violinplot(data=data, inner="point", color="lightcoral", orient='h')
        plt.scatter(data, np.zeros(len(data)), color='red', s=100, edgecolor='black', alpha=0.7) 
        plt.yticks([0], [''], fontsize=16)
        plt.xticks(fontsize=16)
        plt.xlim(0,1)
        plt.xlabel('Correlation with Average Pattern', fontsize=20)
    plt.savefig(fig_savepath, bbox_inches='tight')
    print('Figure saved at: ', fig_savepath)


#####################################################################################
# Roots and parameters

root = os.getcwd()
parser = argparse.ArgumentParser()
parser.add_argument('--dataroot', default=os.path.join(root, 'data'),
                    help='Root to retrieve data.')
parser.add_argument('--figroot', default=os.path.join(root, 'figures'),
                    help='Root to save generated figure.')                                 
parser.add_argument('--head_tail_percentage', type=int, default=30,
                    help='Percentage of seg/mob change curves to be regarded as head/tail.')                    
args = parser.parse_args() 


######################################################################################################

# Load data
msa_list = ['NewYork', 'LosAngeles', 'Chicago', 'Dallas', 'Houston', 'Washington', 'Philadelphia', 'Atlanta', 'Miami', 'Phoenix'] 
sector_seg_change_dict_savepath = os.path.join(args.dataroot, 'sector_seg_change_dict_10msas_covid_new.npy') 
sector_mob_change_dict_savepath = os.path.join(args.dataroot, 'sector_mob_change_dict_10msas_covid_new.npy') 
sector_seg_change_dict = np.load(sector_seg_change_dict_savepath, allow_pickle=True).item()
sector_mob_change_dict = np.load(sector_mob_change_dict_savepath, allow_pickle=True).item()


# Visualization: Deviation from average pattern across MSAs
# Calculate average pattern
cat_list = list(sector_seg_change_dict[msa_list[0]].keys())
seg_avg_list, mob_avg_list, seg_std_list, mob_std_list, seg_median_list, mob_median_list = [], [], [], [], [], []
for cat in cat_list:
    seg_result_list, mob_result_list = [], []
    for msa in msa_list:
        seg_result_list.append(sector_seg_change_dict[msa][cat])
        mob_result_list.append(sector_mob_change_dict[msa][cat])
    seg_avg_list.append(np.mean(seg_result_list))
    mob_avg_list.append(np.mean(mob_result_list))
    seg_median_list.append(np.median(seg_result_list))
    mob_median_list.append(np.median(mob_result_list))
    seg_std_list.append(np.std(seg_result_list))
    mob_std_list.append(np.std(mob_result_list))
avg_df = pd.DataFrame({
    'cat': cat_list, 
    'seg_avg': seg_avg_list, 'mob_avg': mob_avg_list, 
    'seg_std': seg_std_list, 'mob_std': mob_std_list, 
    'seg_median': seg_median_list, 'mob_median': mob_median_list
})
# Calculate correlation with segregation average pattern
metric = 'avg' #'median' # 
seg_corr_list = []
seg_sorted_df = avg_df.sort_values(by=f'seg_{metric}')
seg_ref_order = list(seg_sorted_df['cat'])
for msa in msa_list:
    avg_pattern = list(seg_sorted_df[f'seg_{metric}'])
    msa_pattern = list({cat: sector_seg_change_dict[msa][cat] for cat in seg_ref_order}.values())
    seg_corr_list.append(spearmanr(avg_pattern, msa_pattern).correlation) #.statistic
# Calculate correlation with mobility average pattern
mob_corr_list = []
mob_sorted_df = avg_df.sort_values(by=f'mob_{metric}')
mob_ref_order = list(mob_sorted_df['cat'])
for msa in msa_list:
    avg_pattern = list(mob_sorted_df[f'mob_{metric}'])
    msa_pattern = list({cat: sector_mob_change_dict[msa][cat] for cat in mob_ref_order}.values())
    mob_corr_list.append(spearmanr(avg_pattern, msa_pattern).correlation) #.statistic


# Visualize correlation with average segregation pattern
plt.figure(figsize=(14, 6))
x = np.arange(len(seg_sorted_df))
seg_sorted_df.reset_index(drop=False, inplace=True)
# First: plot the connecting line (behind the points)
plt.plot(x, seg_sorted_df[f'seg_{metric}'], color='grey', zorder=1)
# Then: plot each dot individually with its own color
for xi, yi in zip(x, seg_sorted_df[f'seg_{metric}']):
    plt.plot(xi, yi, marker='o', markersize=6, color=constants.color_palette[constants.mergedcat2num_dict[seg_sorted_df.loc[xi, 'cat']]-1], linestyle='None', zorder=2)
for msa in msa_list:
    msa_pattern = list({cat: sector_seg_change_dict[msa][cat] for cat in seg_ref_order}.values())
    plt.plot(x, msa_pattern, marker='o', markersize=5, color='grey', alpha=0.2) 
plt.xticks(x, seg_sorted_df['cat'], rotation=-90)
plt.yticks(fontsize=13)
plt.ylabel('Places with Severe Segregation Increase', fontsize=17) 
fig_savepath = os.path.join(args.figroot, 'fig1d1.svg')  
plt.savefig(fig_savepath, bbox_inches='tight')
print('Figure saved at: ', fig_savepath)
# Draw violin plot
fig_savepath = os.path.join(args.figroot, 'fig1d2.svg') 
draw_violin_for_corr(seg_corr_list, fig_savepath, 'horizontal')

# Visualize correlation with average mobility pattern
plt.figure(figsize=(14, 6))
x = np.arange(len(mob_sorted_df))
mob_sorted_df.reset_index(drop=False, inplace=True)
# First: plot the connecting line (behind the points)
plt.plot(x, mob_sorted_df[f'mob_{metric}'], color='grey', zorder=1)
# Then: plot each dot individually with its own color
for xi, yi in zip(x, mob_sorted_df[f'mob_{metric}']):
    plt.plot(xi, yi, marker='o', markersize=6, color=constants.color_palette[constants.mergedcat2num_dict[mob_sorted_df.loc[xi, 'cat']]-1], linestyle='None', zorder=2)
for msa in msa_list:
    msa_pattern = list({cat: sector_mob_change_dict[msa][cat] for cat in mob_ref_order}.values())
    plt.plot(x, msa_pattern, marker='o', markersize=5, color='grey', alpha=0.2) 
plt.xticks(x, mob_sorted_df['cat'], rotation=-90)
plt.yticks(fontsize=13)
plt.ylabel('Places with Severe Mobility Reduction', fontsize=17) 
fig_savepath = os.path.join(args.figroot, f'fig1e1.svg') 
plt.savefig(fig_savepath, bbox_inches='tight')
print('Figure saved at: ', fig_savepath)
# Draw violin plot
fig_savepath = os.path.join(args.figroot, f'fig1e2.svg') 
draw_violin_for_corr(mob_corr_list, fig_savepath, 'horizontal')