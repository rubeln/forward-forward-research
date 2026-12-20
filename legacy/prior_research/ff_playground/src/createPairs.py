import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from legacy.prior_research.ff_playground.src.utils.datasets import get_output_names, load_raw_dataset

np.set_printoptions(precision=3, suppress=True)
import random
# Make numpy printouts easier to read.
np.set_printoptions(precision=3, suppress=True)
import itertools
import argparse



def pop_random(lst):
    """get random item from list"""
    idx = random.randrange(0, len(lst))
    return lst.pop(idx)


def createLabeledPairs(X_train):
    """Create Pairs between the labeled and unlabeled samples"""
    pairs_label = []
    lst = X_train.index.values.tolist()
    
    # Get the name of the target column (last column)
    target_column = X_train.columns[-1]

    ### each sample in one pair only
    #while len(lst) > 0:
    #    rand1 = pop_random(lst)
    #    rand2 = pop_random(lst)
    #    distance = X_train.loc[rand1].critical_temp - X_train.loc[rand2].critical_temp
    #    pair_1 = (rand1, rand2, distance)
    #    pair_2 = (rand2, rand1, -distance)
    #    pairs_label.append(pair_1)
    #    pairs_label.append(pair_2)

    # each sample paired with every other sample
    for rand1, rand2 in itertools.combinations_with_replacement(lst, 2):
      if rand1 == rand2:
          continue
      distance = X_train.loc[rand1][target_column] - X_train.loc[rand2][target_column]
      pair_1 = (rand1,rand2, distance)
      pair_2 = (rand2,rand1, -distance)
      pairs_label.append(pair_1)
      pairs_label.append(pair_2)

    return pairs_label

def main(args):
    # Multi-output datasets (e.g. energy_efficiency) provide more than one target
    # column; each output is prepared into its own subtree so both can be trained as
    # separate single-output networks, mirroring
    # fo_basic/forward_once_regression_multiple_optimized_LR.py's per-output
    # handling. Single-output datasets/CSV paths just get (None,) and behave as before.
    for output_name in get_output_names(args.filename):
        ## read and scale data and save for training
        data_labeled = load_raw_dataset(args.filename, output_name=output_name)

        columns = data_labeled.columns
        columnscale = columns[:-1]


        # standard scaler
        # std_scaler = StandardScaler()
        # data_labeled[columnscale] = std_scaler.fit_transform(data_labeled[columnscale])

        # minmax scaler; fit and transform all columns including target
        min_max_scaler = MinMaxScaler()
        data_labeled[columns] = min_max_scaler.fit_transform(data_labeled[columns])

        base_start_path = "dataset_double_random_different_num_labeled_multiple"
        start_path = os.path.join(base_start_path, output_name) if output_name else base_start_path

        ### i: number of labeled samples, j: number of random splits oer number of labeled samples
        for i in [5,10,20,50,100,200]:
            for j in range(5):
                directory_name = "{}".format(i)
                directory_name_2 = "{}".format(j)
                if not os.path.exists(os.path.join(start_path, directory_name,directory_name_2)):
                    os.makedirs(os.path.join(start_path, directory_name,directory_name_2))
                base_path = os.path.join(start_path, directory_name,directory_name_2)


                train_labeled = data_labeled.sample(i) # i random items to be returned
                rest = data_labeled.drop(train_labeled.index) # remove chosen columns from sample

                # Adjust sample sizes based on dataset size
                eval_size = min(50, len(rest) // 2)  # Use 50 or half of remaining, whichever is smaller
                evaluation = rest.sample(eval_size)
                rest_labeled = rest.drop(evaluation.index)

                # Use up to 250 unlabeled samples, or whatever is available
                unlabeled_size = min(250, len(rest_labeled))
                train_unlabeled = rest_labeled.sample(unlabeled_size)
                test_labeled =  rest_labeled.drop(train_unlabeled.index)


                path_train_labeled = "train_labeled_norm.csv"
                path_test_labeled = "test_norm.csv"
                path_train_unlabeled = "train_unlabeled_norm.csv"
                path_evaluation = "evaluation.csv"

                train_labeled.to_csv(os.path.join(base_path, path_train_labeled), index=True, index_label= "index")
                test_labeled.to_csv(os.path.join(base_path, path_test_labeled), index=True, index_label= "index")
                train_unlabeled.to_csv(os.path.join(base_path, path_train_unlabeled), index=True, index_label="index")
                evaluation.to_csv(os.path.join(base_path, path_evaluation), index=True, index_label="index")

                # Create labeled pairs; each sample paired with every other sample; Distance included
                pairs_labeled = np.asarray(createLabeledPairs(train_labeled))
                pairs_evaluation= np.asarray(createLabeledPairs(evaluation))

                path_pairs_labeled = "pairs_norm.csv"
                path_evaluation_pairs = "pairs_eval_norm.csv"
                df = pd.DataFrame.from_records(
                    pairs_labeled, columns=['Sample1', "Sample2", 'Difference'])
                df.to_csv(os.path.join(base_path, path_pairs_labeled), index = False, index_label= "index")

                df_eval = pd.DataFrame.from_records(
                    pairs_evaluation, columns=['Sample1', "Sample2", 'Difference'])
                df_eval.to_csv(os.path.join(base_path, path_evaluation_pairs), index=False, index_label="index")


def add_arguments():
    ap = argparse.ArgumentParser(prog='SSR', description='SSR')
    ap.add_argument('--csv_path', '-p', dest="filename", metavar='FILE',
                    help="path to a csv file, or one of the built-in dataset keys "
                         "('fetch_california_housing', 'diabetes', 'superconductivity', "
                         "'concrete', 'airfoil', 'wine_quality', 'bike_sharing', 'auto_mpg', "
                         "'appliances_energy', 'machine_tool_wear', 'energy_efficiency') "
                         "to load that dataset via sklearn/UCI instead of a CSV. "
                         "'energy_efficiency' is multi-output (Heating_Load, Cooling_Load) and "
                         "prepares a separate dataset tree per output automatically.",
                    default="fetch_california_housing")

    args = ap.parse_args()
    return args


if __name__ == "__main__":
    args = add_arguments()
    main(args)

print("finished")