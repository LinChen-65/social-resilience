# python visualize_segregation_distribution_multimsa.py  --head_tail_percentage 30 

# pyright: reportMissingImports=false, reportUnboundVariable=false, reportGeneralTypeIssues=false, reportOptionalSubscript=false

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt

#####################################################################################
# Functions

def draw_cdf(msa_list, cdf_list, xlabel, ncol, fig_savepath, desired, sort=False):
    if(sort): # Sort the curves based on the y value at x=0 (decending order)
        zero_list = [cdf_list[i][2] for i in range(len(cdf_list))]
        # Combine the lists into a list of tuples
        combined = list(zip(zero_list, msa_list, cdf_list))
        # Sort by the first element (zero_list) in descending order
        combined_sorted = sorted(combined, key=lambda x: x[0], reverse=True)
        # Unzip the sorted tuples back into separate lists
        sorted_zero_list, sorted_msa_list, sorted_cdf_list = zip(*combined_sorted)
        # Convert back to lists
        zero_list = list(sorted_zero_list)
        msa_list = list(sorted_msa_list)
        cdf_list = list(sorted_cdf_list)
    plt.figure(figsize=(14,4))
    cmap = plt.get_cmap('tab20')  # Get the colormap
    all_zeros = []
    for i in range(len(msa_list)):
        x, y, zero = cdf_list[i][0], cdf_list[i][1], cdf_list[i][2]
        color = cmap(i % 20)  # Use modulo to cycle through the colormap
        plt.plot(x, y, label=msa_list[i], color=color)
        if(i==0 or i==len(msa_list)-1):
            plt.scatter(0, zero, marker='^', c='r', s=25, zorder=5, alpha=1) 
        all_zeros.append(zero)
    # Adding dotted lines pointing vertically and horizontally to the point's x and y coordinates
    plt.axvline(0, color='grey', linestyle='--')
    plt.axhline(np.array(all_zeros).min(), color='grey', linestyle='--')
    plt.axhline(np.array(all_zeros).max(), color='grey', linestyle='--')
    # Fill the area where x < 0
    if(desired=='smaller'):
        plt.fill_betweenx(np.linspace(0, 1, 100), -1, 0, color='lightcoral', alpha=0.5)
        plt.xlim(left=-1)
    elif(desired=='greater'):
        plt.fill_betweenx(np.linspace(0, 1, 100), 0, 1, color='lightcoral', alpha=0.5)
        plt.xlim(right=1)
    plt.ylim(0, 1)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    plt.xlabel(xlabel, fontsize=21)
    plt.ylabel('Cumulative Probability', fontsize=17)
    plt.legend(ncol=ncol, fontsize=15, handlelength=0, handletextpad=0, fancybox=0, labelcolor='linecolor')
    # Save figure
    plt.savefig(fig_savepath, bbox_inches='tight')
    print('Figure saved at: ', fig_savepath)

    if(sort):
        return msa_list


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
seg_cdf_dict_savepath = os.path.join(args.dataroot, 'seg_cdf_dict_10msas_covid.npy') 
mob_cdf_dict_savepath = os.path.join(args.dataroot, 'mob_cdf_dict_10msas_covid.npy') 
sector_seg_change_dict_savepath = os.path.join(args.dataroot, 'sector_seg_change_dict_10msas_covid_new.npy') 
sector_mob_change_dict_savepath = os.path.join(args.dataroot, 'sector_mob_change_dict_10msas_covid_new.npy') 

seg_cdf_dict = np.load(seg_cdf_dict_savepath, allow_pickle=True).item()
mob_cdf_dict = np.load(mob_cdf_dict_savepath, allow_pickle=True).item()
seg_cdf_list = [seg_cdf_dict[msa] for msa in msa_list]
mob_cdf_list = [mob_cdf_dict[msa] for msa in msa_list]
sector_seg_change_dict = np.load(sector_seg_change_dict_savepath, allow_pickle=True).item()
sector_mob_change_dict = np.load(sector_mob_change_dict_savepath, allow_pickle=True).item()


# disaster_idx=7, 'wildfire_california_2018_batch2'
msa_code_list_wildfire = [31080, 41860, 40140, 41740]
msa_name_list_wildfire = ['Wildfire: ' + msa for msa in ['Los Angeles', 'San Francisco', 'Riverside', 'San Diego']]
seg_cdf_dict_wildfire = np.load(os.path.join(args.dataroot, f'seg_cdf_dict_4msas_wildfire_california_2018_batch2.npy'), allow_pickle=True).item()
mob_cdf_dict_wildfire = np.load(os.path.join(args.dataroot, f'mob_cdf_dict_4msas_wildfire_california_2018_batch2.npy'), allow_pickle=True).item()
seg_cdf_list_wildfire = [seg_cdf_dict_wildfire[msa] for msa in msa_code_list_wildfire]
mob_cdf_list_wildfire = [mob_cdf_dict_wildfire[msa] for msa in msa_code_list_wildfire]
sector_seg_change_dict_wildfire = np.load(os.path.join(args.dataroot, f'sector_seg_change_dict_4msas_wildfire_california_2018_batch2.npy'), allow_pickle=True).item()
sector_mob_change_dict_wildfire = np.load(os.path.join(args.dataroot, f'sector_mob_change_dict_4msas_wildfire_california_2018_batch2.npy'), allow_pickle=True).item()
sector_seg_change_dict_wildfire = dict(zip(msa_name_list_wildfire, list(sector_seg_change_dict_wildfire.values())))
sector_mob_change_dict_wildfire = dict(zip(msa_name_list_wildfire, list(sector_mob_change_dict_wildfire.values())))

# disaster_idx=10, 'hurricane_eta_2020'
msa_code_list_hurricane = [33100, 45300, 36740]
msa_name_list_hurricane = ['Hurricane: ' + msa for msa in ['Miami', 'Tampa', 'Orlando']]
seg_cdf_dict_hurricane = np.load(os.path.join(args.dataroot, f'seg_cdf_dict_3msas_hurricane_eta_2020.npy'), allow_pickle=True).item()
mob_cdf_dict_hurricane = np.load(os.path.join(args.dataroot, f'mob_cdf_dict_3msas_hurricane_eta_2020.npy'), allow_pickle=True).item()
seg_cdf_list_hurricane = [seg_cdf_dict_hurricane[msa] for msa in msa_code_list_hurricane]
mob_cdf_list_hurricane = [mob_cdf_dict_hurricane[msa] for msa in msa_code_list_hurricane]
sector_seg_change_dict_hurricane = np.load(os.path.join(args.dataroot, f'sector_seg_change_dict_3msas_hurricane_eta_2020.npy'), allow_pickle=True).item()
sector_mob_change_dict_hurricane = np.load(os.path.join(args.dataroot, f'sector_mob_change_dict_3msas_hurricane_eta_2020.npy'), allow_pickle=True).item()
sector_seg_change_dict_hurricane = dict(zip(msa_name_list_hurricane, list(sector_seg_change_dict_hurricane.values())))
sector_mob_change_dict_hurricane = dict(zip(msa_name_list_hurricane, list(sector_mob_change_dict_hurricane.values())))

# Merge data 
msa_list = ['COVID: ' + msa for msa in msa_list]
msa_list_combined = msa_list + msa_name_list_wildfire + msa_name_list_hurricane
seg_cdf_list_combined = seg_cdf_list + seg_cdf_list_wildfire + seg_cdf_list_hurricane
mob_cdf_list_combined = mob_cdf_list + mob_cdf_list_wildfire + mob_cdf_list_hurricane
sector_seg_change_dict = {'COVID: '+key: value for key,value in sector_seg_change_dict.items()}
sector_mob_change_dict = {'COVID: '+key: value for key,value in sector_mob_change_dict.items()}
sector_seg_change_dict_combined = {**sector_seg_change_dict, **sector_seg_change_dict_wildfire, **sector_seg_change_dict_hurricane}
sector_mob_change_dict_combined = {**sector_mob_change_dict, **sector_mob_change_dict_wildfire, **sector_mob_change_dict_hurricane}


# Visualization: CDF
# Segregation change
xlabel = 'Relative Segregation Increase with respect to Pre-disaster'
fig_savepath = os.path.join(args.figroot, f'fig1b.svg') 
sorted_msa_list_seg = draw_cdf(msa_list_combined, seg_cdf_list_combined, xlabel, 2, fig_savepath, desired='smaller', sort=True)
# Mobility change
xlabel = 'Relative Mobility Reduction with respect to Pre-disaster'
fig_savepath = os.path.join(args.figroot, f'fig1c.svg') 
sorted_msa_list_mob = draw_cdf(msa_list_combined, mob_cdf_list_combined, xlabel, 2, fig_savepath, desired='greater', sort=True)
