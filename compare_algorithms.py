#!/usr/bin/env python3
"""
Compare metrics between standard forward once regression and progressive residual regression.
"""

import argparse
import csv
import os
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--mode", default="forward_once",
                    help="algorithm suffix of the metrics files to compare, "
                         "e.g. forward_once, adam, forward_forward (default: forward_once)")
args = parser.parse_args()
mode = args.mode
# The progressive directory stores its forward-once results under the "forward_forward" suffix
progressive_mode = "forward_forward" if mode == "forward_once" else mode

# Directories containing the results
# standard_dir = Path("regression_datasets/results_comparison_optimized_LR")
# standard_dir = Path("ff_distance_aware_neg_sampling/results")
# progressive_dir = Path("ff_res_distance_aware_neg_sampling/results")
# progressive_dir = Path("f_once_progressive_residual_regression/results_comparison_optimized_LR")
standard_dir = Path("ff_residual_goodness_landscape/results")
progressive_dir = Path("f_once_local_residual_cascade/results_comparison")


# Get all CSV files from progressive dir (these exist in both)
progressive_files = sorted(progressive_dir.glob(f"*_metrics_{progressive_mode}.csv"))

results = []

for prog_file in progressive_files:
    filename = prog_file.name
    standard_file = standard_dir / filename.replace(f"_metrics_{progressive_mode}.csv", f"_metrics_{mode}.csv")
    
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
    standard_rmse = float(standard_data['RMSE'])
    
    progressive_mae = float(progressive_data['MAE'])
    progressive_rmse = float(progressive_data['RMSE'])
    
    # Determine which is better (lower is better for both MAE and RMSE)
    mae_winner = "Progressive" if progressive_mae < standard_mae else "Standard"
    rmse_winner = "Progressive" if progressive_rmse < standard_rmse else "Standard"
    
    # Overall winner (more wins)
    if (mae_winner == "Progressive" and rmse_winner == "Progressive"):
        overall_winner = "Progressive"
    elif (mae_winner == "Standard" and rmse_winner == "Standard"):
        overall_winner = "Standard"
    else:
        overall_winner = "Tie"
    
    # Extract dataset name from filename
    dataset_name = filename.replace(f"_metrics_{progressive_mode}.csv", "")
    
    results.append({
        "Dataset": dataset_name,
        "Standard_MAE": standard_mae,
        "Progressive_MAE": progressive_mae,
        "MAE_Winner": mae_winner,
        "MAE_Diff": abs(standard_mae - progressive_mae),
        "Standard_RMSE": standard_rmse,
        "Progressive_RMSE": progressive_rmse,
        "RMSE_Winner": rmse_winner,
        "RMSE_Diff": abs(standard_rmse - progressive_rmse),
        "Overall_Winner": overall_winner,
    })

# Calculate summary statistics
standard_mae_wins = sum(1 for r in results if r["MAE_Winner"] == "Standard")
progressive_mae_wins = sum(1 for r in results if r["MAE_Winner"] == "Progressive")
mae_ties = sum(1 for r in results if r["MAE_Winner"] == "Tie")

standard_rmse_wins = sum(1 for r in results if r["RMSE_Winner"] == "Standard")
progressive_rmse_wins = sum(1 for r in results if r["RMSE_Winner"] == "Progressive")
rmse_ties = sum(1 for r in results if r["RMSE_Winner"] == "Tie")

standard_overall_wins = sum(1 for r in results if r["Overall_Winner"] == "Standard")
progressive_overall_wins = sum(1 for r in results if r["Overall_Winner"] == "Progressive")
overall_ties = sum(1 for r in results if r["Overall_Winner"] == "Tie")

# Save results
output_file = Path("algorithm_comparison.csv")
with open(output_file, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=[
        "Dataset", "Standard_MAE", "Progressive_MAE", "MAE_Winner", "MAE_Diff",
        "Standard_RMSE", "Progressive_RMSE", "RMSE_Winner", "RMSE_Diff", "Overall_Winner"
    ])
    writer.writeheader()
    for result in results:
        writer.writerow(result)
print(f"\nDetailed comparison saved to: {output_file}")

# Save summary
summary_file = Path("algorithm_comparison_summary.csv")
summary_data = [
    ["Metric", "Standard Wins", "Progressive Wins", "Ties"],
    ["MAE", standard_mae_wins, progressive_mae_wins, mae_ties],
    ["RMSE", standard_rmse_wins, progressive_rmse_wins, rmse_ties],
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
print("\nDetailed Results (Lower MAE/RMSE is better):\n")
print(f"{'Dataset':<50} {'MAE Winner':<15} {'RMSE Winner':<15} {'Overall Winner':<15}")
print("-" * 100)
for result in results:
    print(f"{result['Dataset']:<50} {result['MAE_Winner']:<15} {result['RMSE_Winner']:<15} {result['Overall_Winner']:<15}")

print("\n" + "=" * 100)
print("SUMMARY")
print("=" * 100)
print(f"\nMAE Metric:")
print(f"  - Standard algorithm wins: {standard_mae_wins} datasets")
print(f"  - Progressive algorithm wins: {progressive_mae_wins} datasets")
print(f"  - Ties: {mae_ties} datasets")

print(f"\nRMSE Metric:")
print(f"  - Standard algorithm wins: {standard_rmse_wins} datasets")
print(f"  - Progressive algorithm wins: {progressive_rmse_wins} datasets")
print(f"  - Ties: {rmse_ties} datasets")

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
