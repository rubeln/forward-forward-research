import argparse
import os

import numpy as np
import pandas as pd
import torch as th
import yaml

import networkmodel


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
    a_not_negative = [x for x in voting_list if x >= 0]
    a = np.histogram(a_not_negative)
    return a_not_negative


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
        for index in range(1, 100):
            real_value = label.iloc[index][target_column]
            prediction = predict(model, labeledData, testData, label_l, index)
            if prediction == -1:
                error_counter += 1
                continue
            real_output.append(real_value)
            predicted_output.append(prediction)
            error.append(np.abs(real_value - prediction))
        mae, rsme = metrics(real_output, predicted_output, error, error_counter)
        
        # Save predictions to CSV
        df_predictions = pd.DataFrame({
            'real': real_output,
            'predicted': predicted_output,
            'error': error
        })
        
        return mae, rsme, df_predictions


def add_arguments(path='Saves/Superconductivity/20/4/parameters.yaml'):
    ap = argparse.ArgumentParser(prog='Beta VAE', description='Beta VAE')
    ap.add_argument('--config', '-c',
                    dest="filename",
                    metavar='FILE',
                    help='path to the config file',
                    default=path)

    args = ap.parse_args()
    return args


if __name__ == '__main__':
    args = add_arguments()
    list_mae = []
    list_rsme = []
    all_predictions = []
    
    for i in range(5):
        path = args.filename
        # path = "Saves/Approach3_representive_set_exp/100cluster/parameters.yaml"
        mae, rmse, predictions_df = main(args)
        list_mae.append(mae)
        list_rsme.append(rmse)
        
        # Add run index to predictions dataframe
        predictions_df['run'] = i
        all_predictions.append(predictions_df)

    # Save individual run metrics
    df = pd.DataFrame(list(zip(list_mae, list_rsme)),
                      columns=['MAE', 'RSME'])
    df.to_csv(os.path.join("Saves/results/100/", "metrics.csv"), index=True, index_label="index")
    
    # Save all predictions combined (only if file doesn't exist)
    predictions_path = os.path.join("Saves/results/100/", "predictions.csv")
    if not os.path.exists(predictions_path):
        predictions_combined = pd.concat(all_predictions, ignore_index=True)
        predictions_combined.to_csv(predictions_path, index=True, index_label="index")
        print(f"Predictions saved to {predictions_path}")
    else:
        print(f"Predictions file already exists at {predictions_path}. Skipping...")
