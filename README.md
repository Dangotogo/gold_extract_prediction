# Gold Recovery Prediction
## Project Overview

This project predicts gold recovery efficiency at different stages of the gold purification process using industrial production data. The task involves validating data correctness, analyzing metal concentrations, and training machine learning models to predict recovery values.

### Data

The project uses three datasets:

gold_recovery_train.csv — training data

gold_recovery_test.csv — test data (no targets)

gold_recovery_full.csv — full source dataset

Data is indexed by date and time. Some features are unavailable in the test set because they are calculated later in the process.

### Project Steps
1. Data Preparation

Load and inspect all datasets

Verify rougher.output.recovery calculations using MAE

Identify features missing from the test set

Preprocess data and handle missing values

2. Data Analysis

Analyze changes in Au, Ag, and Pb concentrations across purification stages

Compare particle size distributions in train and test sets

Detect and remove abnormal total concentration values

3. Modeling

Implement sMAPE as the evaluation metric

Train and compare multiple models using cross-validation

Select the best model and evaluate it on the test set

### Evaluation Metric

Model performance is evaluated using Symmetric Mean Absolute Percentage Error (sMAPE).

### Result

The final model achieves the best performance based on cross-validation and test evaluation using sMAPE.
