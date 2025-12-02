import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

METRICS = ["accuracy", "cer", "norm_ed"]
METRIC_LABELS = ["WER%", "CER%", "NormED"]
TEST_LIST = ["AHTR_SaintGall_gt", "G-AHTR_barewords_SaintGall_gt", "AHTR_SaintGall_cDDM_adamw", "G-AHTR_barewords_SaintGall_cDDM_adamw"]
CUSTOM_LABELS = ['AHTR_gt', 'G-AHTR_gt', 'AHTR_cDDM', 'G-AHTR_cDDM']

# Create mapping from test_result to custom label
label_mapping = dict(zip(TEST_LIST, CUSTOM_LABELS))

# Collect data for all metrics
all_dfs = []
for metric in METRICS:
    dfs = []
    for test_result in TEST_LIST:
        csv_path = os.path.join("result_tables", metric, f"{test_result}.csv")
        df = pd.read_csv(csv_path, header=None, usecols=[0], names=[metric])
        df['model'] = label_mapping[test_result]  # use custom label
        df['metric'] = metric
        dfs.append(df)
    
    # Combine into long-form DataFrame for this metric
    df_long = pd.concat(dfs, ignore_index=True)
    
    # Apply transformations
    if metric == "accuracy":
        df_long[metric] = 100 - df_long[metric]
    elif metric == "cer":
        df_long[metric] = df_long[metric] * 100
    # norm_ed: no transformation
    
    all_dfs.append(df_long)

# Create joint plot with 3 subplots
fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=False)

for idx, (metric, df_long) in enumerate(zip(METRICS, all_dfs)):
    sns.boxplot(data=df_long, x='model', y=metric, ax=axes[idx], order=CUSTOM_LABELS)
    axes[idx].set_title(f"{METRIC_LABELS[idx]} Box Plot", fontsize=24)
    axes[idx].set_ylabel('')  # Remove y label
    axes[idx].tick_params(axis='x', labelrotation=20, labelsize=20)
    axes[idx].tick_params(axis='y', labelsize=18)
    axes[idx].set_xlabel('')  # Remove x label

plt.tight_layout()
plt.savefig(f"result_plot/SaintGall_joint_metrics.pdf")
plt.show()
plt.close()