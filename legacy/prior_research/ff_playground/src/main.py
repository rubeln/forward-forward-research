import datetime
import sys
import argparse
import yaml
import os
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from legacy.prior_research.ff_playground.src.utils.networkmodel import *
from legacy.prior_research.ff_playground.src.utils.training_modes import *
from torch.utils.data import DataLoader
from legacy.prior_research.ff_playground.src.utils.datasets import get_approach_name, get_output_names
from legacy.prior_research.ff_playground.src.utils.dataset_lr import get_dataset_lr


def get_dataLoaders(neuralnet=None, number_posneg=5, **config, ):
    """ Return Dataloader

        A *longer* description with some **RST**.

        Args:
            model: current state of the neural network.
            int: number of positives and negatives samples per anchor.
            config: Config with paths to csv files.
        Returns:
            Dataloader: Dataloader for tuples, triplets and validation
         """

    ## dataset for the first part of the training with tuples; prepped from createPairs.py
    siamese_dataset = SiameseDataset(os.path.join(config['dataset_path'], "pairs_norm.csv"),
                                     os.path.join(config['dataset_path'], "train_labeled_norm.csv"))
    ## dataset for validation; prepped from createPairs.py
    siamese_dataset_val = SiameseDataset(os.path.join(config['dataset_path'], "pairs_eval_norm.csv"),
                                         os.path.join(config['dataset_path'], "evaluation.csv"))

    ## dataset for the first part of the training with tuples; prepped from createPairs.py
    triplet_dataset = TripletDataset(os.path.join(config['dataset_path'], "train_labeled_norm.csv"),
                                     os.path.join(config['dataset_path'], "train_unlabeled_norm.csv"),
                                     neuralnet=neuralnet, number_posneg=number_posneg)

    train_dataloader_tuples = DataLoader(siamese_dataset, shuffle=True, num_workers=8, batch_size=64)
    val_dataloader = DataLoader(siamese_dataset_val, shuffle=True, num_workers=0, batch_size=64)
    train_dataloader_triplet = DataLoader(triplet_dataset, shuffle=True, num_workers=0, batch_size=8)

    return train_dataloader_tuples, train_dataloader_triplet, val_dataloader,


## Every configuration is now trained once per mode so the two algorithms can be compared directly.
MODES = ['forward_forward']


def train_one_mode(mode, i, j, config):
    """Train the Siamese network with a single mode ('backprop' or 'forward_forward')
    for one (num_labeled_samples, split) combination and save the model into a
    mode-specific directory. Returns the per-epoch loss histories for comparison plots.
    """

    ## save path is now split by mode so backprop and forward_forward models never collide;
    ## nested under a "results" folder, mirroring predict.py's Saves/results_comparison/ layout
    save_path = os.path.join(config['logging_params']['save_dir'], "results", config['logging_params']['approach'],
                             mode, str(i), str(j))
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # For Reproducibility - reset the seed for every mode so both start from the same
    # initial weights and see the same data order, making the comparison fair.
    torch.manual_seed(config['logging_params']['manual_seed'])
    np.random.seed(config['logging_params']['manual_seed'])

    # Get cpu or gpu device for training.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # print("Using {} device".format(device))

    model = SiameseNetworkNew(**config['model_params']).to(device)

    if config['exp_params']["optimizer"] == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=config['exp_params']["LR"])
    elif config['exp_params']["optimizer"] == "SGD":
        optimizer = torch.optim.SGD(model.parameters(), lr=config['exp_params']["LR"], momentum=0.9)
    elif config['exp_params']["optimizer"] == "AdamW":
        optimizer = torch.optim.AdamW(model.parameters(), lr=config['exp_params']["LR"])
    else:
        sys.exit("Optimizer not implemented")

    train_dataloader_tuples, train_dataloader_triplet, val_dataloader = get_dataLoaders(model,
                                                                                        config['exp_params'][
                                                                                            "num_posneg"],
                                                                                        **config[
                                                                                            'dataset_params'])

    list_mse = []
    list_triplet = []
    list_eval = []
    cur_min_val_error = float(1e8)
    lr_fo = config['exp_params'].get('lr_fo', 0.8e-3)
    lr_out = config['exp_params'].get('lr_out', 0.8e-2)

    triplet_dir = os.path.join(save_path, "triplets")
    if not os.path.exists(triplet_dir):
        os.makedirs(triplet_dir)

    for t in range(config['exp_params']['epochs']):

        print(f'[{mode}] Epoch {t + 1}')
        model.train()
        loss_mse = train(train_dataloader_tuples, model, optimizer, device, mode=mode,
                         lr_fo=lr_fo, lr_out=lr_out)
        loss_triplet, df = train_triplet(train_dataloader_triplet, model, optimizer, device,
                                         config['exp_params']["num_posneg"], mode=mode,
                                         lr_fo=lr_fo, lr_out=lr_out)
        model.eval()
        loss_val = validate(val_dataloader, model, device)

        list_mse.append(loss_mse)
        list_triplet.append(loss_triplet)
        list_eval.append(loss_val)

        df.to_csv(os.path.join(triplet_dir, str(t) + ".csv"), index=True, index_label="index")

        # In backprop mode the best model is chosen by the training MSE loss instead of
        # the evaluation MSE; other modes keep using the evaluation MSE as before.
        best_model_metric = loss_val # ORbest_model_metric = loss_mse if mode == 'backprop' else loss_val

        if best_model_metric < cur_min_val_error:
            torch.save(model.state_dict(), os.path.join(save_path, "best_model.pth"))
            cur_min_val_error = best_model_metric
            print('New best model saved!')

    df = pd.DataFrame(list(zip(list_mse, list_triplet, list_eval)), columns=['MSE', 'Triplet', "Eval MSE"])

    df.to_csv(os.path.join(save_path, "loss.csv"), index=True, index_label="index")

    # ── Loss plot for this mode alone (comparable to forward_once_california.py) ──
    epochs_axis = list(range(1, len(list_mse) + 1))
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle(
        f"Siamese Network – MSE Loss ({config['logging_params']['approach']}, mode={mode}, "
        f"split {j}, {i} labeled samples)",
        fontsize=13, fontweight="bold"
    )
    ax.plot(epochs_axis, list_mse,
            color="#3a86ff", linewidth=1.8, label="Train MSE (tuples)")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("MSE Loss", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    if len(list_mse) > 0:
        ax.annotate(
            f"Train MSE final: {list_mse[-1]:.4f}",
            xy=(epochs_axis[-1], list_mse[-1]),
            xytext=(max(1, epochs_axis[-1] * 0.55), max(list_mse) * 0.7),
            fontsize=9,
            arrowprops=dict(arrowstyle="->", color="gray"),
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.9),
        )
    plt.tight_layout()
    fig.savefig(os.path.join(save_path, "loss_history.png"), dpi=150)
    fig.savefig(os.path.join(save_path, "loss_history.pdf"))
    plt.close()
    print(f"Loss plot saved to {save_path}/loss_history.png")

    # Saves the model
    config['logging_params']['mode'] = mode
    config['logging_params']['name'] = os.path.join(mode, str(i), str(j))
    config['logging_params']['date'] = str(datetime.datetime.now()).split('.')[0]
    torch.save(model.state_dict(), os.path.join(save_path, "last_model.pth"))
    file = open(os.path.join(save_path, "parameters.yaml"), "w")
    yaml.dump(config, file)
    file.close()
    print(f"Saved PyTorch Model State to {save_path}/last_model.pth")
    print("Done!")

    return {'MSE': list_mse, 'Triplet': list_triplet, 'Eval MSE': list_eval}


def plot_mode_comparison(histories, config, i, j):
    """Plot MSE loss, triplet loss and MSE evaluation for all trained modes on one figure
    so the modes can be compared directly.
    """
    comparison_path = os.path.join(config['logging_params']['save_dir'], "results", config['logging_params']['approach'],
                                   "comparison", str(i), str(j))
    if not os.path.exists(comparison_path):
        os.makedirs(comparison_path)

    colors = {'backprop': '#3a86ff', 'forward_forward': '#ff5a5f'}
    metrics = ['MSE', 'Triplet', 'Eval MSE']

    fig, axes = plt.subplots(len(metrics), 1, figsize=(10, 12), sharex=True)
    fig.suptitle(
        f"Backprop vs. Forward-Forward ({config['logging_params']['approach']}, "
        f"split {j}, {i} labeled samples)",
        fontsize=13, fontweight="bold"
    )

    for ax, metric in zip(axes, metrics):
        for mode in MODES:
            values = histories[mode][metric]
            epochs_axis = list(range(1, len(values) + 1))
            ax.plot(epochs_axis, values, color=colors.get(mode), linewidth=1.8, label=mode)
        ax.set_ylabel(metric, fontsize=11)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Epoch", fontsize=11)
    plt.tight_layout()
    fig.savefig(os.path.join(comparison_path, "loss_comparison.png"), dpi=150)
    fig.savefig(os.path.join(comparison_path, "loss_comparison.pdf"))
    plt.close()
    print(f"Comparison plot saved to {comparison_path}/loss_comparison.png")

    # Combined csv with all metrics for both modes for further analysis.
    combined = {}
    for mode in MODES:
        for metric in metrics:
            combined[f"{mode}_{metric}"] = histories[mode][metric]
    pd.DataFrame(combined).to_csv(os.path.join(comparison_path, "loss_comparison.csv"),
                                  index=True, index_label="index")


def main(args):
    # Load configuration file
    with open(args.filename, 'r') as file:
        try:
            config = yaml.safe_load(file)
        except yaml.YAMLError as exc:
            print(exc)

    source = config["dataset_params"]["original_dataset_path"]

    # Multi-output datasets (e.g. energy_efficiency) are trained as separate
    # single-output networks per output, mirroring
    # fo_basic/forward_once_regression_multiple_optimized_LR.py's per-output
    # handling. Single-output datasets just get (None,) and behave as before.
    for output_name in get_output_names(source):
        # Derive the "Saves/<approach>/..." directory name from the dataset (and output,
        # for multi-output datasets) in use instead of relying on a manually kept-in-sync
        # logging_params.approach value in config.yml.
        config["logging_params"]["approach"] = get_approach_name(source, output_name)

        # Forward-Forward's lr_fo/lr_out are tuned per dataset (see grid_search_lr.py),
        # so they're auto-selected here instead of relying on a one-size-fits-all value
        # in config.yml's exp_params -- same auto-derivation pattern as approach/in_channels.
        config["exp_params"]["lr_fo"], config["exp_params"]["lr_out"] = get_dataset_lr(source)

        # createPairs.py prepares each output into its own subtree, so the dataset path
        # must include the same output_name subdirectory to line up.
        base_dataset_path = "dataset_double_random_different_num_labeled_multiple"
        if output_name is not None:
            base_dataset_path = os.path.join(base_dataset_path, output_name)

        for i in config["dataset_params"]["num_labeled_samples"]:
            for j in range(config["dataset_params"]["num_splits"]):

                ## create dataset path
                config["dataset_params"]["number"] = str(i)
                config["dataset_params"]["dataset_path"] = os.path.join(base_dataset_path, str(i), str(j))

                # Number of input features varies by dataset, so it is read from the prepared
                # data instead of relying on a hand-set model_params.in_channels in config.yml.
                train_labeled_path = os.path.join(config["dataset_params"]["dataset_path"], "train_labeled_norm.csv")
                columns = pd.read_csv(train_labeled_path, nrows=0).columns
                config["model_params"]["in_channels"] = len(columns) - 2  # minus "index" and target columns

                ## train with backpropagation first, then with the forward-forward algorithm,
                ## each saved into its own directory so the resulting models stay distinct.
                histories = {}
                for mode in MODES:
                    histories[mode] = train_one_mode(mode, i, j, config)

                plot_mode_comparison(histories, config, i, j)


def add_arguments():
    ap = argparse.ArgumentParser(prog='SSR', description='SSR')
    ap.add_argument('--config', '-c', dest="filename", metavar='FILE', help='path to the config file',
                    default='../config.yml')

    args = ap.parse_args()
    return args


if __name__ == '__main__':
    args = add_arguments()
    main(args)
