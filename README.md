# Code for ''Urban mobility network centrality predicts social resilience''

## Environment
```
python==3.7.0
argparse==1.1
numpy==1.21.5
pandas==1.1.5
matplotlib==3.5.3
geopandas==0.10.2
statsmodels==0.13.5
sklearn==1.0.2
scipy==1.7.3
seaborn==0.12.2
networkx==2.6.3
```
The code has been tested on the same version. Using `pip` to install all the dependencies normally takes no more than 5 minutes.

## Figure 1
```
# Figure 1b,1c
python visualize_segregation_change.py

# Figure 1d,1e
python visualize_segregation_distribution_multimsa.py
```

## Figure 2
```
# Figure 2a
python visualize_network.py

# Figure 2b,2c
python visualize_corr_centrality_outcome.py --msa Philadelphia 

# Figure 2d,2e,2f,2g
python visualize_corr_centrality_outcome_other_disasters.py 
```


