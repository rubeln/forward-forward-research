import argparse
import os

import numpy as np
import pandas as pd
import torch as th
import yaml
from sklearn.preprocessing import MinMaxScaler

import networkmodel


def get_target_scale(original_dataset_path):
    """Refit MinMaxScaler on original dataset to recover target min/max for denormalization."""
    data = pd.read_csv(original_dataset_path, na_values='?', comment='\t', sep=',', header=0)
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

        load_path = os.path.join(config['logging_params']['save_dir'], config['logging_params']['approach'],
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


def add_arguments(path='Saves/Superconductivity/20/0/parameters.yaml'):
    ap = argparse.ArgumentParser(prog='Beta VAE', description='Beta VAE')
    ap.add_argument('--config', '-c',
                    dest="filename",
                    metavar='FILE',
                    help='path to the config file',
                    default=path)
    ap.add_argument('--mode', '-m',
                    dest="mode",
                    choices=['backprop', 'forward_forward'],
                    help='training mode used to produce the model (backprop or forward_forward)',
                    default='backprop')

    args = ap.parse_args()
    return args


if __name__ == '__main__':
    args = add_arguments('Saves/Superconductivity/50/0/parameters.yaml')
    list_mae = []
    list_rsme = []
    all_predictions = []

    # Select output filenames based on training mode
    suffix = '_ff' if args.mode == 'forward_forward' else ''
    metrics_filename = f'metrics{suffix}.csv'
    predictions_filename = f'predictions{suffix}.csv'

    for i in range(5):
        path = args.filename
        # path = "Saves/Approach3_representive_set_exp/100cluster/parameters.yaml"
        mae, rmse, predictions_df = main(args)
        if np.isnan(mae):
            print(f"Run {i} skipped: no valid predictions.")
            continue
        list_mae.append(mae)
        list_rsme.append(rmse)
        
        # Add run index to predictions dataframe
        predictions_df['run'] = i
        all_predictions.append(predictions_df)

    # Save individual run metrics
    df = pd.DataFrame(list(zip(list_mae, list_rsme)),
                      columns=['MAE', 'MSE'])
    df.to_csv(os.path.join("Saves/results/100/", metrics_filename), index=True, index_label="index")
    print(f"Metrics saved to Saves/results/100/{metrics_filename}")

    # Save all predictions combined (only if file doesn't exist)
    predictions_path = os.path.join("Saves/results/100/", predictions_filename)
    predictions_combined = pd.concat(all_predictions, ignore_index=True)
    predictions_combined.to_csv(predictions_path, index=True, index_label="index")
    print(f"Predictions saved to {predictions_path}")
