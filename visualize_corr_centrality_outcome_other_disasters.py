# python visualize_corr_centrality_outcome_other_disasters.py 

# pyright: reportMissingImports=false, reportUnboundVariable=false, reportGeneralTypeIssues=false, reportOptionalSubscript=false

import argparse
import os
import numpy as np
import pandas as pd
pd.options.mode.chained_assignment = None  # default='warn'
import math
import matplotlib.pyplot as plt
import statsmodels.api as sm

#####################################################################################
# Functions

def visualize_correlation(df, var, fig_savepath, node_size_array, centrality_feat, poi_df, num_samples=10):
    var2alias_dict = {
        'mob_reduction': 'Mobility reduction',
        'income_seg_change1': 'Segregation increase', #'Income segregation change during disaster'
    } 
    alias = var2alias_dict[var]
    plt.figure(figsize=(30,15))
    x = list(df[centrality_feat])
    y = list(df[var]) #y = list(df['reduction'])

    plt.scatter(x, y, s=node_size_array, edgecolor='slategray', c='lightgray') #edgecolor='k', c='slategray'
    regression_line_color = 'firebrick' #'r'
    if(centrality_feat=='centrality_rank'):
        plt.xlabel('Centrality rank', fontsize=60)
    else: 
        plt.xlabel('Centrality', fontsize=60)
    plt.ylabel(alias, fontsize=60)
    plt.xticks(fontsize=50)
    plt.yticks(fontsize=50)

    b, a = np.polyfit(x, y, deg=1)
    if(centrality_feat=='centrality_rank'):
        xseq = np.linspace(0, 1, num=100)
    elif(centrality_feat=='centrality'):
        xseq = np.linspace(np.array(x).min(), np.array(x).max(), num=100)
    
    poi_df[var] = poi_df[var].replace([np.inf, -np.inf], np.nan)
    poi_df.dropna(subset=['centrality', var], inplace=True)
    sampled_b_list, sampled_k_list = [], []
    for idx in range(num_samples):
        sampled_df = pd.DataFrame({'cat': list(df['cat']), centrality_feat: list(df[centrality_feat])})
        for cat_idx, cat in enumerate(list(df['cat'])):
            this_df = poi_df[poi_df['cat']==cat]
            if(var=='mob_reduction'): 
                visits_normal = this_df.sample(n=int(0.9*len(this_df)), random_state=idx)['visits_pre_disaster'].sum()
                visits_covid = this_df.sample(n=int(0.9*len(this_df)), random_state=idx)['visits_in_disaster'].sum()
                sampled_df.loc[cat_idx, 'mob_reduction'] = (visits_normal - visits_covid) / visits_normal
            elif(var=='income_seg_change1'):
                sampled_df.loc[cat_idx, var] =  this_df.sample(n=int(0.9*len(this_df)), random_state=idx)[var].mean()
            else:
                print(f'{var}, code not updated. Please check.')

        x, y = list(sampled_df[centrality_feat]), list(sampled_df[var])
        X = sm.add_constant(x)  
        model = sm.OLS(y, X).fit()
        b, k = model.params
        sampled_b_list.append(b)
        sampled_k_list.append(k)
    mean_k, mean_b = np.mean(sampled_k_list), np.mean(sampled_b_list) 
    std_err_k, std_err_b = np.std(sampled_k_list) / np.sqrt(len(sampled_k_list)), np.std(sampled_b_list) / np.sqrt(len(sampled_b_list))
    critical_value = 1.96
    margin_error_k, margin_error_b = critical_value * std_err_k, critical_value * std_err_b
    ci_k, ci_b = (mean_k - margin_error_k, mean_k + margin_error_k), (mean_b - margin_error_b, mean_b + margin_error_b)
    if(centrality_feat=='centrality_rank'):
        xseq = np.linspace(0, 1, num=100)
    elif(centrality_feat=='centrality'):
        xseq = np.linspace(np.array(x).min(), np.array(x).max(), num=100)
    lower_bound = np.array([ci_k[0] * xi + ci_b[0] for xi in xseq])
    upper_bound = np.array([ci_k[1] * xi + ci_b[1] for xi in xseq])
    plt.plot(xseq, mean_b + mean_k * xseq, c=regression_line_color, linestyle='--', linewidth=8) #linewidth=5
    plt.fill_between(xseq, lower_bound, upper_bound, color=regression_line_color, alpha=0.2, zorder=1)
    plt.savefig(fig_savepath, bbox_inches='tight')
    print('Fig saved at: ', fig_savepath)

#####################################################################################
# Roots and parameters

root = os.getcwd()
parser = argparse.ArgumentParser()
parser.add_argument('--dataroot', default=os.path.join(root, 'data'),
                    help='Root to retrieve data.')        
parser.add_argument('--figroot', default=os.path.join(root, 'figures'),
                    help='Root to save generated figure.')                     
parser.add_argument('--centrality_type', default='eigenvector',
                    help='Centrality measure.')                                 
parser.add_argument('--num_samples', type=int, default=10, #100,
                    help='Num of samples to visualize CI for seg/mob regression lines.')                    
args = parser.parse_args() 

centrality_feat = 'centrality' #'centrality_rank' #
corr_method = 'spearman'  #'pearson' #

msa_code = 40140
msa_name = 'Riverside'
disaster = 'wildfire_california_2018_batch2'
print('Disaster name: ', disaster)

# Load data
df = pd.read_csv(os.path.join(args.dataroot, f'correlation_vis_df_{msa_code}_{disaster}.csv'))
poi_mobility_df = pd.read_csv(os.path.join(args.dataroot, f'correlation_vis_poi_mobility_df_{msa_code}_{disaster}.csv'))
poi_segregation_df = pd.read_csv(os.path.join(args.dataroot, f'correlation_vis_poi_segregation_df_{msa_code}_{disaster}.csv'))

node_size_array = np.zeros(len(df))
for idx in range(len(df)):
    node_size_array[idx] = int(math.pow(np.array(df.loc[idx, 'visits_pre_disaster']), 1/2.5) * 10)

# visualize_corr_segregation
fig_savepath = os.path.join(args.figroot, 'fig2d.svg') 
visualize_correlation(df, f'income_seg_change1', fig_savepath, node_size_array, centrality_feat=centrality_feat, poi_df=poi_segregation_df, num_samples=args.num_samples) 

# visualize_corr_mobility
df.rename(columns={'reduction': 'mob_reduction'}, inplace=True)
fig_savepath = os.path.join(args.figroot, 'fig2e.svg') 
visualize_correlation(df, 'mob_reduction', fig_savepath, node_size_array, centrality_feat=centrality_feat, poi_df=poi_mobility_df, num_samples=args.num_samples)



msa_code = 33100
msa_name = 'Miami'
disaster = 'hurricane_eta_2020'
print('Disaster name: ', disaster)

# Load data
df = pd.read_csv(os.path.join(args.dataroot, f'correlation_vis_df_{msa_code}_{disaster}.csv'))
poi_mobility_df = pd.read_csv(os.path.join(args.dataroot, f'correlation_vis_poi_mobility_df_{msa_code}_{disaster}.csv'))
poi_segregation_df = pd.read_csv(os.path.join(args.dataroot, f'correlation_vis_poi_segregation_df_{msa_code}_{disaster}.csv'))

node_size_array = np.zeros(len(df))
for idx in range(len(df)):
    node_size_array[idx] = int(math.pow(np.array(df.loc[idx, 'visits_pre_disaster']), 1/2.5) * 10)

# visualize_corr_segregation
fig_savepath = os.path.join(args.figroot, 'fig2f.svg') 
visualize_correlation(df, f'income_seg_change1', fig_savepath, node_size_array, centrality_feat=centrality_feat, poi_df=poi_segregation_df, num_samples=args.num_samples) 

# visualize_corr_mobility
df.rename(columns={'reduction': 'mob_reduction'}, inplace=True)
fig_savepath = os.path.join(args.figroot, 'fig2g.svg') 
visualize_correlation(df, 'mob_reduction', fig_savepath, node_size_array, centrality_feat=centrality_feat, poi_df=poi_mobility_df, num_samples=args.num_samples)
