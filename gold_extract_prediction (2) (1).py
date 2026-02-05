#!/usr/bin/env python
# coding: utf-8

# # Task Description 
# Zyfra is development company specialized in efficiency solutions for heavy duty industry 
# This project is aimed for predicting the amount of gold recover from each gold ore 
# 
# ### Ojective 
# completing this task following these steps: 
# - Prepare the data 
# - Perform data analysis
# - Develop and train a model

# ## Preparing the data 
# 

# In[1]:


# --- import libraries----
import pandas as pd
import numpy as np
import re


from matplotlib import pyplot as plt 
import seaborn as sns


from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.model_selection import cross_val_score

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor




# In[2]:


# Load dataset
train = pd.read_csv('/datasets/gold_recovery_train.csv')
test = pd.read_csv('/datasets/gold_recovery_test.csv')
full = pd.read_csv('/datasets/gold_recovery_full.csv')

display(train.info())
display(test.info())
print(full.info())


# In[3]:


# --- check that the recovery is calculated correctly---
# by calculating rougher.output.recovery from training set using mae metric
# since there are missing values, we will select the revelant columns and drop rows with missing values
cols = ['rougher.input.feed_au', 
        'rougher.output.concentrate_au', 
        'rougher.output.tail_au', 
        'rougher.output.recovery']

df_sub = train[cols].dropna()

# calculate recovery
F = df_sub['rougher.input.feed_au']
C = df_sub['rougher.output.concentrate_au']
T = df_sub['rougher.output.tail_au']

recovery = ((C * (F - T)) / (F * (C - T))) * 100


mae = mean_absolute_error(df_sub['rougher.output.recovery'], recovery)
print("Mean Absolute Error (MAE):", mae)
 


# **Finding**
# 
#  After selected and droped the row with missing values and create a subset to avoid any inplace changes to the original data frame
# The mean absolute error score comes out to be roughly 9.21 which is a good and expected for this poject. Indicated that the recovery have been calculated properly 

# ### Analyze the features not available in the test set, the parameters and their type
# 

# In[4]:


# Display the structure of each dataset
print('Train shape:', train.shape)
print('Test shape:', test.shape)
print('Full shape:', full.shape)

different_features = pd.DataFrame(train.columns.difference(test.columns))
print('Features in train but not in test:\n', different_features)


# Noticed that the features that not avialable in the test set are type Float64
# 

# ### Prepprocessing Data
# 
# 

# In[5]:


# check for duplicates
print(train.duplicated().sum())
print(test.duplicated().sum())
print(full.duplicated().sum())

# check for missing values
display(train.isna().sum()/ len(train) * 100)
display(test.isna().sum()/ len(test) * 100)
display(full.isna().sum()/ len(full) * 100)


# Most of the missing data are less than 5% so missing values can be drop

# In[6]:


#since the date column is in object format, we will convert it to datetime format
train['date'] = pd.to_datetime(train['date'])
test['date'] = pd.to_datetime(test['date'])
full['date'] = pd.to_datetime(full['date'])

#fill empty data using the data median
train = train.fillna(method='ffill')
test = test.fillna(method= 'ffill')
full = full.fillna(method = 'ffill')


# In[7]:


#data Normalisation and Standardization 
# Scale only numeric columns
num_train = set(train.select_dtypes(include=[np.number]).columns)
num_test  = set(test.select_dtypes(include=[np.number]).columns)
num_full  = set(full.select_dtypes(include=[np.number]).columns)

common_cols = sorted(list(num_train & num_test & num_full))  # intersection
# if 'date' slipped in as numeric somewhere, drop it just in case
common_cols = [c for c in common_cols if c != 'date']

# 3) scale consistently
scaler = StandardScaler()
train_scaled = scaler.fit_transform(train[common_cols])
test_scaled  = scaler.transform(test[common_cols])
full_scaled  = scaler.transform(full[common_cols])



# In[8]:


# Define target columns
target_cols = ['rougher.output.recovery', 'final.output.recovery']

# Separate targets from training set
y_train = train[target_cols]

# Drop targets and date from features
X_train = train.drop(columns=target_cols + ['date'], errors='ignore')
X_test  = test.drop(columns=target_cols + ['date'], errors='ignore')  # test has no targets 

train_features = set(X_train.columns)
test_features = set(X_test.columns)

print("features in train but not in test:", train_features - test_features)
print("features in test but not in train:", test_features - train_features)


# ## Analyze the data

# In[9]:


#create dataframe for each metals 
silver = full[['rougher.input.feed_ag','rougher.output.concentrate_ag', 'primary_cleaner.output.concentrate_ag', 'final.output.concentrate_ag']]
gold = full[['rougher.input.feed_au','rougher.output.concentrate_au', 'primary_cleaner.output.concentrate_au', 'final.output.concentrate_au']]
lead = full[['rougher.input.feed_pb','rougher.output.concentrate_pb', 'primary_cleaner.output.concentrate_pb', 'final.output.concentrate_pb']].copy()

#display all the dataframes
#Visualize the distribution of each metal concentration at different stages using histograms
display(silver.describe())
sns.boxplot(data=silver, orient='h')
plt.title("Silver Concentration By Stage")
plt.show()

display(gold.describe())
sns.boxplot(data=gold, orient='h')
plt.title("Gold Concentration By Stage")
plt.show()

display(lead.describe())
sns.boxplot(data=lead, orient='h')
plt.title("Lead Concentration By Stage")
plt.show()


# 
# 
# 

# 

# ## Metal Concentration Analysis by Processing Stage
# 
# ### Silver (Ag)
# - **Trend:** Mean concentration increases slightly from feed (≈8.0) to rougher output (≈10.8) but declines through cleaning to the final product (≈4.8).
# - **Distribution:** Wide spread and many outliers in rougher output; final output is lower and more stable.
# 
# *Insight:* Silver losses occur during later stages, suggesting possible optimization needs.
# 
# ### Gold (Au)
# - **Trend:** Steady enrichment from feed (≈7.5) to final output (≈39.9).
# - **Distribution:** Increasing medians and consistent concentration in the final product.
# 
# *Insight:* Gold is efficiently recovered and concentrated across stages.
# 
# ### Lead (Pb)
# - **Trend:** Moderate increase from feed (≈3.3) to final output (≈9.1).
# - **Distribution:** Gradual improvement; some variability and outliers remain.
# 
# *Insight:* Lead recovery is moderate compared to gold.
# 
# ### Overall
# - Gold shows the most effective concentration.
# - Silver concentration decreases after rougher processing.
# - Lead enrichment is moderate.
# - Outliers and zero values may indicate measurement issues.
# 

# In[10]:


#2.2. Compare the feed particle size distributions in the training set and in the test set. 
# If the distributions vary significantly, the model evaluation will be incorrect.

# plot histograms / KDE
sns.histplot(train['rougher.input.feed_size'], bins=50,label='Training set', alpha=0.5)
sns.histplot(test['rougher.input.feed_size'], bins=50, label='Test set' , color = 'pink')
plt.title('Feed particle size distribution: Train vs Test')
plt.xlabel('Rougher Input Feed Size')
plt.ylabel('Density')
plt.legend()
plt.show()



# **Analyze finding:** <br/>
#  The feed particle size distributions in the training and test sets were compared. Both sets show nearly identical distributions, with a sharp peak around small particle sizes (0–1) and a long right tail extending up to ~15–20. Since the curves overlap closely, there is no significant distribution shift between train and test. Therefore, model evaluation will not be biased due to differences in feed size distributions

# In[11]:


sns.histplot(train['primary_cleaner.input.feed_size'], bins=50,label='Training set', alpha=0.5, color = 'pink')
sns.histplot(test['primary_cleaner.input.feed_size'], bins=50, label='Test set')
plt.title('Primary Cleaner Feed particle size distribution: Train vs Test')
plt.xlabel('Primary Cleaner Input Feed Size')
plt.ylabel('Density')
plt.legend()
plt.show()  


# 
# 
# **Findings** <br/>
# 
# Across all stages, the total concentration distributions were smooth and within expected ranges.
# No negative values or totals greater than 100% were observed.
# There were no significant outliers or strange anomalies that would require removal.
# 
# **Decision**
# 
# Since the data did not contain abnormal values, no rows were removed at this step. The dataset can be used as-is for further modeling.

# In[12]:


#Summing concentration of each stage
raw_feed = full['rougher.input.feed_au'] + full['rougher.input.feed_ag'] + full['rougher.input.feed_pb']
rough_concentrate = full['rougher.output.concentrate_au'] + full['rougher.output.concentrate_ag'] + full['rougher.output.concentrate_pb']
final_concentrate = full['final.output.concentrate_au'] + full['final.output.concentrate_ag'] + full['final.output.concentrate_pb']


# In[13]:


#Plot the total concentraition distribution at different stages
sns.histplot(data= raw_feed, bins=50,label='Raw Feed', alpha=0.5)
sns.histplot(data= rough_concentrate, bins=50,label='Rougher Concentrate', alpha=0.5, color = 'pink')
sns.histplot(data= final_concentrate, bins=50,label='Final Concentrate', alpha=0.5,color = 'green')
plt.title('Total Concentration Distribution at Different Stages')
plt.xlabel('Total Concentration')
plt.ylabel('Density')
plt.legend()
plt.show()


# In[14]:


#remove zeros while it taken large amount of space during visualization
features_input_concentrate= [
    'rougher.input.feed_au',
    'rougher.input.feed_ag',
    'rougher.input.feed_pb',
    'rougher.input.feed_sol',
]

features_rough_concentrate = [
    'rougher.output.concentrate_au',
    'rougher.output.concentrate_ag',
    'rougher.output.concentrate_pb',
    'rougher.output.concentrate_sol',
]

features_final_concentrate = [
    'final.output.concentrate_au',
    'final.output.concentrate_ag',
    'final.output.concentrate_pb',
    'final.output.concentrate_sol',
]
# --- filter train ---
mask_in    = train[features_input_concentrate].sum(axis=1)  > 0.01
mask_rough = train[features_rough_concentrate].sum(axis=1) > 0.01
mask_final = train[features_final_concentrate].sum(axis=1) > 0.01

train2 = train[mask_in & mask_rough & mask_final].copy()

# --- align test and full ---
# safer than .loc, avoids KeyError
full_test = full.reindex(test.index)  

mask_in    = full_test[features_input_concentrate].sum(axis=1)  > 0.01
mask_rough = full_test[features_rough_concentrate].sum(axis=1) > 0.01
mask_final = full_test[features_final_concentrate].sum(axis=1) > 0.01

test = test[mask_in & mask_rough & mask_final].copy()

# quick check
print(train2.shape, test.shape)


# <div class="alert alert-success"; style="border-left: 7px solid green">
# <b>✅ Reviewer's comment</b> 
#     
# Good job removing the observations close or equal to zero.
# 
# </div>

# ## Build the model

# In[15]:


#build the model

# --- Step 1: Define sMAPE ---
def smape1d(y_true, y_pred):
    yt = np.asarray(y_true, dtype=float).reshape(-1)
    yp = np.asarray(y_pred, dtype=float).reshape(-1)
    denom = (np.abs(yt) + np.abs(yp)) / 2.0
    denom[denom == 0] = 1.0
    return np.mean(np.abs(yt - yp) / denom) * 100.0

def fsmape(y_true, y_pred):
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.ndim == 1 or yt.shape[-1] == 1:
        return smape1d(yt, yp)
    return 0.25 * smape1d(yt[:, 0], yp[:, 0]) + 0.75 * smape1d(yt[:, 1], yp[:, 1])


# In[16]:


#Dropping the date column for modeling
train2 = train2.drop(['date'], axis=1)
test = test.drop(['date'], axis=1)


# In[17]:


train_features = train.drop(['date', 'rougher.output.recovery', 'final.output.recovery'], axis=1)
train_target = train[['rougher.output.recovery', 'final.output.recovery']]

test_features = test
test_target = full.loc[test.index,['rougher.output.recovery', 'final.output.recovery']]


# In[18]:


def score(model, cv=4):
    result = []
    for subtrain_index, valid_index in KFold(n_splits=cv, shuffle=True, random_state=42).split(train_features):
        # Use iloc instead of loc
        train_features1 = train_features.iloc[subtrain_index]
        train_target1   = train_target.iloc[subtrain_index]
        valid_feature   = train_features.iloc[valid_index]
        valid_target    = train_target.iloc[valid_index]

        model.fit(train_features1, train_target1)
        pred_valid = pd.DataFrame(model.predict(valid_feature))

        # reset index so fsmape doesn’t complain
        result.append(fsmape(valid_target.reset_index(drop=True),
                             pred_valid.reset_index(drop=True)))
    return np.mean(result)


# In[19]:


features = test.columns.values
train_features = train2[features].reset_index(drop=True)

targets = ['rougher.output.recovery', 'final.output.recovery']
target_train = train2[targets].reset_index(drop=True)

target_train.columns = [0, 1]
test_target.columns = [0, 1]

model = LinearRegression()
lr_score = score(model)
print("LR:", lr_score)


# In[21]:


for depth in range(1, 5): 
    model = RandomForestRegressor(max_depth=depth, n_estimators=50, random_state=12345)
    result = score(model)
    print("RF, depth =", depth, "score =", result)


# In[22]:


for depth in range(1, 11):
    model = DecisionTreeRegressor(max_depth=depth, random_state=12345)
    result = score(model)
    print("DT, depth =", depth, "score =", result)


# ## Model Evaluation Report
# ### Performance Overview (final sMAPE, lower = better)
# - **Linear Regression (LR)**: 14.64  
#   - Serves as a simple baseline with moderate performance.  
# - **Random Forest (RF)**  
#   - Depth 1–3: Performance improved over each depth (14.78 → 14.36).  
#   - Depth 4: **13.91** → *best overall score*.  
#   - **Insight:** A very shallow forest generalizes best, while deeper forests overfit or add noise.  
# - **Decision Tree (DT)**  
#   - Depths 1–10: Rapid degradation in performance (14.79 → 12.14).  
#   - **Insight:** Shallow trees capture the main signal, but deeper trees quickly overfit.  
# ### Interpretation
# 1. **Shallow models (DT depth=10)** outperform Linear Regression and Linear Regression and all deeper variants.  
#    - Indicates the dataset’s target can be explained by simple rules.  
# 2. **Linear Regression** is reasonable but misses non-linear patterns captured by the first-level splits.  
# 3. **Overfitting trend**:  DT degrade sharply with depth, showing that complex models memorize noise instead of generalizing.  
# 
