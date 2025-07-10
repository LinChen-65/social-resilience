# python regression.py 

# pyright: reportMissingImports=false, reportUnboundVariable=false, reportGeneralTypeIssues=false, reportOptionalSubscript=false

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
from dominance_analysis import Dominance
from matplotlib.font_manager import FontProperties

#####################################################################################
# Functions

def regression(df, X_cols, y_col, standardize_X=False, standardize_y=False, verbose=False):
    copy_df = df.copy()
    if(standardize_X): # Standardize the features
        for col in X_cols:
            scaler = StandardScaler()
            copy_df[col] = scaler.fit_transform(np.array(copy_df[col]).reshape(-1,1))
    X, y = copy_df[X_cols], copy_df[y_col]
    X = sm.add_constant(X)
    if(standardize_y):
        y_standardized = (y - np.mean(y)) / np.std(y)
        y = y_standardized
    model = sm.OLS(y, X).fit()
    if(verbose):
        print(model.summary())
    
    # Predictions
    y_pred = model.predict(X)

    # Metrics
    MAE = np.mean(np.abs(y - y_pred))  # Mean Absolute Error
    RMSE = np.sqrt(np.mean((y - y_pred) ** 2))  # Root Mean Squared Error
    print(f"{y_col} ~ {X_cols}.\nR_squared: {model.rsquared:.4f}. Adj. R_squared: {model.rsquared_adj:.4f}. MAE: {MAE:.4f}.  RMSE: {RMSE:.4f}.") #  MAPE: {MAPE:.4f}%.

    return model

#####################################################################################
# Roots and parameters

root = os.getcwd()
parser = argparse.ArgumentParser()
parser.add_argument('--dataroot', default=os.path.join(root, 'data'),
                    help='Root to retrieve data.')
parser.add_argument('--figroot', default=os.path.join(root, 'figures'),
                    help='Root to save generated figure.')                    
parser.add_argument('--num_seg_groups', type=int, default=5, 
                    help='Num of CBG groups with different levels of income/minority rates.')                 
parser.add_argument('--surrounding_radius', type=int, default=500, 
                    help='Radius to calculate POI bridge index.')
parser.add_argument('--gill_sans_path', default='gill-sans-mt.ttf', 
                    help='Path to the Gill Sans font.')
args = parser.parse_args() 


# Create a FontProperties object
gill_sans = FontProperties(fname=args.gill_sans_path) # Downloaded from: https://freefontdownload.org/en/gill-sans-mt.font
# Create new fonts with size
gill_sans_24 = FontProperties(fname=args.gill_sans_path, size=24)
gill_sans_18 = FontProperties(fname=args.gill_sans_path, size=18)
gill_sans_16 = FontProperties(fname=args.gill_sans_path, size=16)
gill_sans_14 = FontProperties(fname=args.gill_sans_path, size=14)


r2_segchange_model1_list = []
r2_segchange_model2_list = []
r2_segchange_model3_list = []
r2_segchange_model4_list = []

r2_mobchange_model1_list = []
r2_mobchange_model2_list = []
r2_mobchange_model3_list = []
r2_mobchange_model4_list = []


msa_list = ['Atlanta', 'Chicago', 'Dallas', 'Houston', 'LosAngeles', 'Miami', 'NewYork', 'Philadelphia', 'Phoenix', 'Washington']
for msa in msa_list: 
    cat_segregation_df = pd.read_csv(os.path.join(args.dataroot, f'regression_vis_cat_segregation_df_{msa}_covid.csv'))

    y_col = 'income_seg_change1' 
    print('Regression target: ', y_col)
    standardize_X = True
    standardize_y = False #True
    verbose = True
    model1 = regression(cat_segregation_df, ['income_seg_normal'], f'{y_col}', standardize_X=standardize_X, standardize_y=standardize_y, verbose=verbose)
    model2 = regression(cat_segregation_df, ['income_seg_normal', 'mob_normal'], f'{y_col}', standardize_X=standardize_X, standardize_y=standardize_y, verbose=verbose)
    model3 = regression(cat_segregation_df, ['income_seg_normal', 'mob_normal', 'bridge_index'], f'{y_col}', standardize_X=standardize_X, standardize_y=standardize_y, verbose=verbose)
    model4 = regression(cat_segregation_df, ['income_seg_normal', 'mob_normal', 'bridge_index', 'centrality'], f'{y_col}', standardize_X=standardize_X, standardize_y=standardize_y, verbose=verbose)
    if(msa=='Philadelphia'): # Dominance analysis for the full model
        dominance_regression = Dominance(data=cat_segregation_df[['income_seg_normal', 'mob_normal', 'bridge_index', 'centrality', f'{y_col}']],target=f'{y_col}',objective=1)
        incr_variable_rsquare = dominance_regression.incremental_rsquare()
        dom_df = dominance_regression.dominance_stats()
        dom_df.reset_index(drop=False, inplace=True)
        # Visualize the percentage relative importance of features
        colors = ['#225b91', '#4884af', '#78aac8', '#b3cede'] 
        plt.figure(figsize=(8, 6))
        plt.pie(dom_df['Percentage Relative Importance'], labels=['Centrality', 'Pre-disaster\nmobility', 'Pre-disaster\nsegregation', 'Bridge\nindex'], autopct='%1.1f%%', startangle=0, counterclock=True, textprops={'fontsize': 14}, colors=colors)
        plt.axis('equal')  # Equal aspect ratio ensures that pie chart is a circle.
        fig_savepath = os.path.join(args.figroot, f'fig3a2.svg')  #png
        plt.savefig(fig_savepath, bbox_inches='tight')
        print('Figure saved at: ', fig_savepath)
    r2_segchange_model1_list.append(model1.rsquared.round(4))
    r2_segchange_model2_list.append(model2.rsquared.round(4))
    r2_segchange_model3_list.append(model3.rsquared.round(4))
    r2_segchange_model4_list.append(model4.rsquared.round(4))

    y_col = 'mob_change1'
    print('Regression target: ', y_col)
    standardize_X = True
    standardize_y = False #True
    verbose = True
    model1 = regression(cat_segregation_df, ['mob_normal'], f'{y_col}', standardize_X=standardize_X, standardize_y=standardize_y, verbose=verbose)
    model2 = regression(cat_segregation_df, ['income_seg_normal', 'mob_normal'], f'{y_col}', standardize_X=standardize_X, standardize_y=standardize_y, verbose=verbose)
    model3 = regression(cat_segregation_df, ['income_seg_normal', 'mob_normal', 'bridge_index'], f'{y_col}', standardize_X=standardize_X, standardize_y=standardize_y, verbose=verbose)
    model4 = regression(cat_segregation_df, ['income_seg_normal', 'mob_normal', 'bridge_index', 'centrality'], f'{y_col}', standardize_X=standardize_X, standardize_y=standardize_y, verbose=verbose)
    if(msa=='Philadelphia'):  # Dominance analysis for the full model
        dominance_regression = Dominance(data=cat_segregation_df[['income_seg_normal', 'mob_normal', 'bridge_index', 'centrality', f'{y_col}']],target=f'{y_col}',objective=1)
        incr_variable_rsquare = dominance_regression.incremental_rsquare()
        dom_df = dominance_regression.dominance_stats()
        dom_df.reset_index(drop=False, inplace=True)
        # Visualize the percentage relative importance of features
        plt.figure(figsize=(8, 6))
        plt.pie(dom_df['Percentage Relative Importance'], labels=['Centrality', 'Bridge\nindex', 'Pre-disaster\nmobility', 'Pre-disaster\nsegregation'], autopct='%1.1f%%', startangle=0, counterclock=True, textprops={'fontsize': 14}, colors=colors)
        plt.axis('equal')  # Equal aspect ratio ensures that pie chart is a circle.
        fig_savepath = os.path.join(args.figroot, f'fig3b2.svg') #png
        plt.savefig(fig_savepath, bbox_inches='tight')
        print('Figure saved at: ', fig_savepath)
    r2_mobchange_model1_list.append(model1.rsquared.round(4))
    r2_mobchange_model2_list.append(model2.rsquared.round(4))
    r2_mobchange_model3_list.append(model3.rsquared.round(4))
    r2_mobchange_model4_list.append(model4.rsquared.round(4))


x = np.arange(len(r2_mobchange_model1_list)) * 5
color_list = ['#b3cede', '#78aac8', '#4884af', '#225b91']

plt.figure(figsize=(12,6))
plt.grid(True, linestyle='--', axis='y', zorder=0)
plt.bar(x, r2_segchange_model1_list, label='Model 1', color=color_list[0], zorder=10)
plt.bar(x+1, r2_segchange_model2_list, label='Model 2', color=color_list[1], zorder=10)
plt.bar(x+2, r2_segchange_model3_list, label='Model 3', color=color_list[2], zorder=10)
plt.bar(x+3, r2_segchange_model4_list, label='Model 4', color=color_list[3], zorder=10)
plt.legend(prop=gill_sans_16)
plt.xticks(x+1.5, msa_list, rotation=30, ha='right', fontsize=20, fontproperties=gill_sans) #, fontdict={'fontname': 'Gill Sans'}
plt.yticks(fontsize=15, fontproperties=gill_sans) #, fontname='Gill Sans'
plt.ylabel('R-squared', fontsize=20, fontproperties=gill_sans) #, fontdict={'fontname': 'Gill Sans'}
fig_savepath = os.path.join(args.figroot, 'fig3a1.svg') #png
plt.savefig(fig_savepath, bbox_inches='tight')
print('Figure saved at: ', fig_savepath)

plt.figure(figsize=(12,6))
plt.grid(True, linestyle='--', axis='y', zorder=0)
plt.bar(x, r2_mobchange_model1_list, label='Model 1', color=color_list[0], zorder=10)
plt.bar(x+1, r2_mobchange_model2_list, label='Model 2', color=color_list[1], zorder=10)
plt.bar(x+2, r2_mobchange_model3_list, label='Model 3', color=color_list[2], zorder=10)
plt.bar(x+3, r2_mobchange_model4_list, label='Model 4', color=color_list[3], zorder=10)
plt.legend(prop=gill_sans_16) #fontsize=18, 
plt.xticks(x+1.5, msa_list, rotation=30, ha='right', fontsize=20, fontproperties=gill_sans) #, fontdict={'fontname': 'Gill Sans'}
plt.yticks(fontsize=15, fontproperties=gill_sans) #, fontname='Gill Sans'
plt.ylabel('R-squared', fontsize=20, fontproperties=gill_sans) #, fontdict={'fontname': 'Gill Sans'}
fig_savepath = os.path.join(args.figroot, 'fig3b1.svg') #png
plt.savefig(fig_savepath, bbox_inches='tight')
print('Figure saved at: ', fig_savepath)