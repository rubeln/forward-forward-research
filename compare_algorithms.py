#!/usr/bin/env python3
"""
Compare metrics between standard forward once regression and progressive residual regression.
"""

import csv
import os
from pathlib import Path

# Directories containing the results
standard_dir = Path("/data/sfsf/private_workspace/forward-forward-research/regression_datasets/results_comparison_optimized_LR")
progressive_dir = Path("/data/sfsf/private_workspace/forward-forward-research/ff_progressive_residual_regression/results_comparison_optimized_LR")

# Get all CSV files from progressive dir (these exist in both)
progressive_files = sorted([f for f in progressive_dir.glob("*.csv")])

results = []

for prog_file in progressive_files:
    filename = prog_file.name
    standard_file = standard_dir / filename
    
    if not standard_file.exists():
        print(f"Skipping {filename} - not found in standard regression")
        continue
    
    # Read both files
    standard_data = {}
    with open(standard_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['index'] == 'mean':
                standard_data = row
                break
    
    progressive_data = {}
    with open(prog_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['index'] == 'mean':
                progressive_data = row
                break
    
    if not standard_data or not progressive_data:
        print(f"Skipping {filename} - missing mean row")
        continue
    
    # Extract mean values
    standard_mae = float(standard_data['MAE'])
    standard_mse = float(standard_data['MSE'])
    
    progressive_mae = float(progressive_data['MAE'])
    progressive_mse = float(progressive_data['MSE'])
    
    # Determine which is better (lower is better for both MAE and MSE)
    mae_winner = "Progressive" if progressive_mae < standard_mae else "Standard"
    mse_winner = "Progressive" if progressive_mse < standard_mse else "Standard"
    
    # Overall winner (more wins)
    if (mae_winner == "Progressive" and mse_winner == "Progressive"):
        overall_winner = "Progressive"
    elif (mae_winner == "Standard" and mse_winner == "Standard"):
        overall_winner = "Standard"
    else:
        overall_winner = "Tie"
    
    # Extract dataset name from filename
    dataset_name = filename.replace("_metrics_forward_once.csv", "")
    
    results.append({
        "Dataset": dataset_name,
        "Standard_MAE": standard_mae,
        "Progressive_MAE": progressive_mae,
        "MAE_Winner": mae_winner,
        "MAE_Diff": abs(standard_mae - progressive_mae),
        "Standard_MSE": standard_mse,
        "Progressive_MSE": progressive_mse,
        "MSE_Winner": mse_winner,
        "MSE_Diff": abs(standard_mse - progressive_mse),
        "Overall_Winner": overall_winner,
    })

# Calculate summary statistics
standard_mae_wins = sum(1 for r in results if r["MAE_Winner"] == "Standard")
progressive_mae_wins = sum(1 for r in results if r["MAE_Winner"] == "Progressive")
mae_ties = sum(1 for r in results if r["MAE_Winner"] == "Tie")

standard_mse_wins = sum(1 for r in results if r["MSE_Winner"] == "Standard")
progressive_mse_wins = sum(1 for r in results if r["MSE_Winner"] == "Progressive")
mse_ties = sum(1 for r in results if r["MSE_Winner"] == "Tie")

standard_overall_wins = sum(1 for r in results if r["Overall_Winner"] == "Standard")
progressive_overall_wins = sum(1 for r in results if r["Overall_Winner"] == "Progressive")
overall_ties = sum(1 for r in results if r["Overall_Winner"] == "Tie")

# Save results
output_file = Path("/data/sfsf/private_workspace/forward-forward-research/algorithm_comparison.csv")
with open(output_file, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=[
        "Dataset", "Standard_MAE", "Progressive_MAE", "MAE_Winner", "MAE_Diff",
        "Standard_MSE", "Progressive_MSE", "MSE_Winner", "MSE_Diff", "Overall_Winner"
    ])
    writer.writeheader()
    for result in results:
        writer.writerow(result)
print(f"\nDetailed comparison saved to: {output_file}")

# Save summary
summary_file = Path("/data/sfsf/private_workspace/forward-forward-research/algorithm_comparison_summary.csv")
summary_data = [
    ["Metric", "Standard Wins", "Progressive Wins", "Ties"],
    ["MAE", standard_mae_wins, progressive_mae_wins, mae_ties],
    ["MSE", standard_mse_wins, progressive_mse_wins, mse_ties],
    ["Overall", standard_overall_wins, progressive_overall_wins, overall_ties],
]
with open(summary_file, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerows(summary_data)
print(f"Summary saved to: {summary_file}\n")

# Print results
print("=" * 100)
print("ALGORITHM COMPARISON: Standard Forward Once vs Progressive Residual Regression")
print("=" * 100)
print("\nDetailed Results (Lower MAE/MSE is better):\n")
print(f"{'Dataset':<50} {'MAE Winner':<15} {'MSE Winner':<15} {'Overall Winner':<15}")
print("-" * 100)
for result in results:
    print(f"{result['Dataset']:<50} {result['MAE_Winner']:<15} {result['MSE_Winner']:<15} {result['Overall_Winner']:<15}")

print("\n" + "=" * 100)
print("SUMMARY")
print("=" * 100)
print(f"\nMAE Metric:")
print(f"  - Standard algorithm wins: {standard_mae_wins} datasets")
print(f"  - Progressive algorithm wins: {progressive_mae_wins} datasets")
print(f"  - Ties: {mae_ties} datasets")

print(f"\nMSE Metric:")
print(f"  - Standard algorithm wins: {standard_mse_wins} datasets")
print(f"  - Progressive algorithm wins: {progressive_mse_wins} datasets")
print(f"  - Ties: {mse_ties} datasets")

print(f"\nOverall:")
print(f"  - Standard algorithm wins overall: {standard_overall_wins} datasets")
print(f"  - Progressive algorithm wins overall: {progressive_overall_wins} datasets")
print(f"  - Ties: {overall_ties} datasets")

# Determine overall winner
if progressive_overall_wins > standard_overall_wins:
    print(f"\n🏆 OVERALL WINNER: Progressive Residual Regression ({progressive_overall_wins} datasets)")
elif standard_overall_wins > progressive_overall_wins:
    print(f"\n🏆 OVERALL WINNER: Standard Forward Once Regression ({standard_overall_wins} datasets)")
else:
    print(f"\n🏆 RESULT: Tied ({overall_ties} ties)")
