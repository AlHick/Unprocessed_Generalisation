import os 
import pandas as pd 
from sklearn import metrics 
from scipy.stats import bootstrap
import numpy as np

root = 'Path/to/csv/output'


for file in os.listdir(root): 
    read_file = os.path.join(root,file)
    # print(read_file)
    data_df = pd.read_csv(read_file)
    #print(data_df)
    result = metrics.roc_auc_score(data_df['targets'], data_df['1'])
    scores = []
    for i in range(1000):
        df_bootstrap_sample = data_df.sample(n = len(data_df), replace = True)
        score = metrics.roc_auc_score(df_bootstrap_sample['targets'], df_bootstrap_sample['1'])
        scores.append(score)
    print(read_file, np.percentile(scores,2.5), result, np.percentile(scores,97.5)) 
    
