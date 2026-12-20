import argparse
import os

import numpy as np
import pandas as pd
import torch as th
import yaml
from sklearn.preprocessing import MinMaxScaler

from legacy.prior_research.ff_playground.src.utils import networkmodel
from legacy.prior_research.ff_playground.src.utils.datasets import get_approach_name, get_output_names, load_raw_dataset


def get_target_scale(original_dataset_path):
    """Refit MinMaxScaler on original dataset to recover target min/max for denormalization."""
    data = load_raw_dataset(original_dataset_path)
    scaler = MinMaxScaler()
    scaler.fit(data.values)
    target_min = scaler.data_min_[-1]
    target_max = scaler.data_max_[-1]
    return target_min, target_max


def denormalize(values, target_min, target_max):
    """Invert MinMaxScaler normalization for the target column."""
    return [v * (target_max - target_min) + target_min for v in values]


def loadModel(path, **config):
    """ load weights for model
             """
    model = networkmodel.SiameseNetworkNew(**config)
    model.load_state_dict(th.load(path, map_location=th.device('cpu')))
    return model


def loadData(**config):
    """ load labeled data for difference prediction
        load unlabeled data whose label is to be estimated
    """
    path_labeled_data = os.path.join(config['dataset_path'], "train_labeled_norm.csv")
    path_test_data = os.path.join(config['dataset_path'], "test_norm.csv")

    labeled_data = pd.read_csv(path_labeled_data,
                               na_values='?', comment='\t',
                               sep=',', header=0)
    labeled_data = labeled_data.set_index("index")

    test_data = pd.read_csv(path_test_data,
                            na_values='?', comment='\t',
                            sep=',', header=0)
    test_data = test_data.set_index("index")

    return labeled_data, test_data.sample(frac=1)


def createPairs(testdata, labeled_data, index, label_l):
    """ create pairs between each labeled sample and the unlabeled sample whose label is to be estimated
                     """
    element1 = testdata.iloc[index]
    length = len(labeled_data)
    pair_1 = []
    pair_2 = []
    list_of_labels = []
    
    # Get the target column name (last column)
    target_column = label_l.columns[-1]

    for i in range(length):
        pair_1.append(element1)
        pair_2.append(labeled_data.iloc[i])
        list_of_labels.append(label_l.iloc[i][target_column])
    return pair_1, pair_2, list_of_labels



def predictionFinalValue(differences_1, differences_2, value):
    """ average prediction for each pair (a,b) and (b,a)
                         """
    voting_list = []
    for i, e in enumerate(value):
        voting_list.extend(0.5 * differences_1[i] - 0.5 * differences_2[i] + e)
    return [x for x in voting_list if np.isfinite(x)]


def predict(model, labeledData, testData, label_l, index):
    """ predict difference for each pair in both orders
        average the regression value prediction for the unlabeled over all labeled samples
                             """
    input1, input2, list_of_labels = createPairs(testData, labeledData, index, label_l)
    input_tensor_1 = th.from_numpy(np.asarray(input1))
    input_tensor_2 = th.from_numpy(np.asarray(input2))

    output = model(input_tensor_1, input_tensor_2)
    output_2 = model(input_tensor_2, input_tensor_1)
    output = output.detach().numpy()
    output_2 = output_2.detach().numpy()
    a = predictionFinalValue(output, output_2, list_of_labels)
    if len(a) == 0:
        return -1
    final_value = np.mean(a)
    return final_value


def metrics(real_output, prediction, error, error_counter):
    from sklearn.metrics import mean_squared_error, mean_absolute_error
    print(error_counter)
    print(f'Root Mean Squared Error: {mean_squared_error(real_output, prediction)}')
    print(f'Mean Absolute Error: {mean_absolute_error(real_output, prediction)}')
    return mean_absolute_error(real_output, prediction), mean_squared_error(real_output, prediction)


def main(args):
    with open(args.filename, 'r') as file:
        try:
            config = yaml.safe_load(file)
        except yaml.YAMLError as exc:
            print(exc)

        load_path = os.path.join(config['logging_params']['save_dir'], "results", config['logging_params']['approach'],
                                 str(config['logging_params']['name']), "last_model.pth")

        model = loadModel(load_path, **config['model_params'])

        labeled_data, test_data = loadData(**config["dataset_params"])

        label_l = labeled_data.copy()
        # Get the target column name (last column)
        target_column = labeled_data.columns[-1]
        labeledData = labeled_data.drop(columns=[target_column])
        label = test_data.copy()
        testData = test_data.drop(columns=[target_column])

        real_output = []
        predicted_output = []
        error = []
        error_counter = 0
        # Get the target column name (last column)
        target_column = label.columns[-1]
        for index in range(1, 200):
            real_value = label.iloc[index][target_column]
            prediction = predict(model, labeledData, testData, label_l, index)
            if prediction == -1:
                error_counter += 1
                continue
            real_output.append(real_value)
            predicted_output.append(prediction)
            error.append(np.abs(real_value - prediction))

        if len(real_output) == 0:
            print(f"All {error_counter} predictions failed (model produced NaN/Inf for every sample). "
                  f"The model may not be trained yet or has numerical instability.")
            return float('nan'), float('nan'), pd.DataFrame(columns=['real', 'predicted', 'error'])

        # Denormalize to original scale if original dataset path is provided
        original_dataset_path = config.get('dataset_params', {}).get('original_dataset_path')
        if original_dataset_path:
            target_min, target_max = get_target_scale(original_dataset_path)
            real_output = denormalize(real_output, target_min, target_max)
            predicted_output = denormalize(predicted_output, target_min, target_max)
            error = [abs(r - p) for r, p in zip(real_output, predicted_output)]

        mae, rsme = metrics(real_output, predicted_output, error, error_counter)
        
        # Save predictions to CSV
        df_predictions = pd.DataFrame({
            'real': real_output,
            'predicted': predicted_output,
            'error': error
        })
        
        return mae, rsme, df_predictions


## main.py now trains both modes automatically into separate directories
## (Saves/results/<approach>/<mode>/<num_labeled>/<split>/), so predict.py evaluates both of
## them in one run instead of taking a --mode command line argument.
MODES = ['backprop', 'forward_forward']


def add_arguments():
    ap = argparse.ArgumentParser(prog='Beta VAE', description='Beta VAE')
    ap.add_argument('--config', '-c', dest="config", metavar='FILE',
                    help='path to the config file, used to derive --approach when it is not given',
                    default='../config.yml')
    ap.add_argument('--save_dir', dest="save_dir", metavar='DIR',
                    help='root directory used for saving models (matches logging_params.save_dir)',
                    default='Saves/')
    ap.add_argument('--approach', dest="approach", metavar='NAME',
                    help='approach name used for saving models (matches logging_params.approach); '
                         'defaults to the dataset set in dataset_params.original_dataset_path in --config. '
                         'For multi-output datasets (e.g. energy_efficiency) all outputs are evaluated '
                         'automatically (one approach per output) when this is left unset.',
                    default=None)
    ap.add_argument('--num_labeled', dest="num_labeled", metavar='N',
                    help='number of labeled samples used for training',
                    default='200')
    ap.add_argument('--split', dest="split", metavar='N',
                    help='dataset split index used for training',
                    default='0')

    args = ap.parse_args()
    return args


class _RunArgs:
    """Small holder so main() can be called the same way as before, with just a filename."""

    def __init__(self, filename):
        self.filename = filename


if __name__ == '__main__':
    cli_args = add_arguments()

    # If --approach was given explicitly, evaluate just that one approach (old behavior).
    # Otherwise derive it from --config's dataset_params.original_dataset_path, looping over
    # every output for multi-output datasets the same way main.py trains them.
    if cli_args.approach is not None:
        approaches = [cli_args.approach]
    else:
        with open(cli_args.config, 'r') as file:
            base_config = yaml.safe_load(file)
        source = base_config['dataset_params']['original_dataset_path']
        approaches = [get_approach_name(source, output_name) for output_name in get_output_names(source)]

    for approach in approaches:
        results_dir = os.path.join("Saves", "results_comparison", approach,
                                   cli_args.num_labeled, cli_args.split)
        os.makedirs(results_dir, exist_ok=True)

        summary_rows = []

        for mode in MODES:
            config_path = os.path.join(cli_args.save_dir, "results", approach, mode,
                                       cli_args.num_labeled, cli_args.split, "parameters.yaml")
            if not os.path.exists(config_path):
                print(f"[{mode}] Skipped: no trained model found at {config_path}")
                continue

            run_args = _RunArgs(config_path)

            list_mae = []
            list_rsme = []
            all_predictions = []

            for i in range(5):
                mae, rmse, predictions_df = main(run_args)
                if np.isnan(mae):
                    print(f"[{mode}] Run {i} skipped: no valid predictions.")
                    continue
                list_mae.append(mae)
                list_rsme.append(rmse)

                # Add run index to predictions dataframe
                predictions_df['run'] = i
                all_predictions.append(predictions_df)

            if len(list_mae) == 0:
                print(f"[{mode}] All 5 runs failed (model produced NaN/Inf predictions). "
                     f"Saving empty result files so the failure is visible instead of silently skipping.")
                metrics_path = os.path.join(results_dir, f'metrics_{mode}.csv')
                pd.DataFrame(columns=['MAE', 'MSE']).to_csv(metrics_path, index=True, index_label="index")

                predictions_path = os.path.join(results_dir, f'predictions_{mode}.csv')
                pd.DataFrame(columns=['real', 'predicted', 'error', 'run']).to_csv(
                    predictions_path, index=True, index_label="index")

                summary_rows.append({'mode': mode, 'MAE_mean': float('nan'), 'MSE_mean': float('nan')})
                continue

            # Save individual run metrics
            df = pd.DataFrame(list(zip(list_mae, list_rsme)), columns=['MAE', 'MSE'])
            metrics_path = os.path.join(results_dir, f'metrics_{mode}.csv')
            df.to_csv(metrics_path, index=True, index_label="index")
            print(f"[{mode}] Metrics saved to {metrics_path}")

            # Save all predictions combined
            predictions_combined = pd.concat(all_predictions, ignore_index=True)
            predictions_path = os.path.join(results_dir, f'predictions_{mode}.csv')
            predictions_combined.to_csv(predictions_path, index=True, index_label="index")
            print(f"[{mode}] Predictions saved to {predictions_path}")

            summary_rows.append({'mode': mode, 'MAE_mean': df['MAE'].mean(), 'MSE_mean': df['MSE'].mean()})

        if summary_rows:
            summary_df = pd.DataFrame(summary_rows)
            summary_path = os.path.join(results_dir, 'comparison_summary.csv')
            summary_df.to_csv(summary_path, index=False)
            print(f"Comparison summary saved to {summary_path}")
            print(summary_df)
