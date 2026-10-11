import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import subprocess
import os
import sys

# Read the CSV
df = pd.read_csv('algorithm_comparison.csv')

# Calculate percentage improvements (how much better Progressive is compared to Standard)
df['MAE_improvement_pct'] = ((df['Standard_MAE'] - df['Progressive_MAE']) / df['Standard_MAE']) * 100
df['RMSE_improvement_pct'] = ((df['Standard_RMSE'] - df['Progressive_RMSE']) / df['Standard_RMSE']) * 100

# Create figure with two subplots
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

# Sort alphabetically by dataset name
df_sorted_mae = df.sort_values('Dataset', ascending=True)
df_sorted_rmse = df.sort_values('Dataset', ascending=True)

# Colors - all should be positive improvement (Progressive is better)
colors_mae = ['#2ecc71' if x > 0 else '#e74c3c' for x in df_sorted_mae['MAE_improvement_pct']]
colors_rmse = ['#2ecc71' if x > 0 else '#e74c3c' for x in df_sorted_rmse['RMSE_improvement_pct']]

# Plot MAE improvement
ax1.barh(range(len(df_sorted_mae)), df_sorted_mae['MAE_improvement_pct'], color=colors_mae, alpha=0.8)
ax1.set_yticks(range(len(df_sorted_mae)))
ax1.set_yticklabels([name.replace('_', ' ') for name in df_sorted_mae['Dataset']], fontsize=10)
ax1.set_xlabel('Improvement (%)', fontsize=11, fontweight='bold')
ax1.set_title('MAE: Progressive vs Standard - Percentage Improvement', fontsize=12, fontweight='bold')
ax1.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
ax1.grid(axis='x', alpha=0.3)

# Add value labels on bars
for i, (idx, row) in enumerate(df_sorted_mae.iterrows()):
    ax1.text(row['MAE_improvement_pct'] + 0.1, i, f"{row['MAE_improvement_pct']:.2f}%", 
             va='center', fontsize=9)

# Plot RMSE improvement
ax2.barh(range(len(df_sorted_rmse)), df_sorted_rmse['RMSE_improvement_pct'], color=colors_rmse, alpha=0.8)
ax2.set_yticks(range(len(df_sorted_rmse)))
ax2.set_yticklabels([name.replace('_', ' ') for name in df_sorted_rmse['Dataset']], fontsize=10)
ax2.set_xlabel('Improvement (%)', fontsize=11, fontweight='bold')
ax2.set_title('RMSE: Progressive vs Standard - Percentage Improvement', fontsize=12, fontweight='bold')
ax2.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
ax2.grid(axis='x', alpha=0.3)

# Add value labels on bars
for i, (idx, row) in enumerate(df_sorted_rmse.iterrows()):
    ax2.text(row['RMSE_improvement_pct'] + 0.5, i, f"{row['RMSE_improvement_pct']:.2f}%", 
             va='center', fontsize=9)

plt.tight_layout()
plt.savefig('algorithm_comparison_percentile.png', dpi=300, bbox_inches='tight')
print("Chart saved as 'algorithm_comparison_percentile.png'")

# Also print summary statistics
print("\n" + "="*60)
print("PERCENTAGE IMPROVEMENT SUMMARY (Progressive vs Standard)")
print("="*60)
print(f"\nMAE Improvement:")
print(f"  Average: {df['MAE_improvement_pct'].mean():.2f}%")
print(f"  Min: {df['MAE_improvement_pct'].min():.2f}% ({df.loc[df['MAE_improvement_pct'].idxmin(), 'Dataset']})")
print(f"  Max: {df['MAE_improvement_pct'].max():.2f}% ({df.loc[df['MAE_improvement_pct'].idxmax(), 'Dataset']})")

print(f"\nRMSE Improvement:")
print(f"  Average: {df['RMSE_improvement_pct'].mean():.2f}%")
print(f"  Min: {df['RMSE_improvement_pct'].min():.2f}% ({df.loc[df['RMSE_improvement_pct'].idxmin(), 'Dataset']})")
print(f"  Max: {df['RMSE_improvement_pct'].max():.2f}% ({df.loc[df['RMSE_improvement_pct'].idxmax(), 'Dataset']})")
