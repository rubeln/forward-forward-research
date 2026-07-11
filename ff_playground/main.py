import datetime
import sys
import argparse
import yaml
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from networkmodel import *
from training_modes import *
from torch.utils.data import DataLoader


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


def main(args):
    # Load configuration file
    with open(args.filename, 'r') as file:
        try:
            config = yaml.safe_load(file)
        except yaml.YAMLError as exc:
            print(exc)

    for i in config["dataset_params"]["num_labeled_samples"]:
        for j in range(config["dataset_params"]["num_splits"]):

            ## create dataset path and name of directory for logging
            config["dataset_params"]["number"] = str(i)
            # Use the base path from the original config to avoid cumulative path building
            base_dataset_path = "dataset_double_random_different_num_labeled_multiple"
            config["dataset_params"]["dataset_path"] = os.path.join(base_dataset_path, str(i), str(j))
            config["logging_params"]["name"] = str(i) + "/" + str(j)

            ## create save path for trained model
            save_path = os.path.join(config['logging_params']['save_dir'], config['logging_params']['approach'],
                                     config['logging_params']['name'])
            if not os.path.exists(save_path):
                os.makedirs(save_path)

            # For Reproducibility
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

            for t in range(config['exp_params']['epochs']):

                print(f'Epoch {t + 1}')
                model.train()
                loss_mse = train(train_dataloader_tuples, model, optimizer, device, mode=args.mode,
                                 lr_fo=lr_fo, lr_out=lr_out)
                loss_triplet, df = train_triplet(train_dataloader_triplet, model, optimizer, device,
                                                 config['exp_params']["num_posneg"], mode=args.mode,
                                                 lr_fo=lr_fo, lr_out=lr_out)
                model.eval()
                loss_val = validate(val_dataloader, model, device)

                list_mse.append(loss_mse)
                list_triplet.append(loss_triplet)
                list_eval.append(loss_val)

                df.to_csv(os.path.join("triplets", str(t) + ".csv"), index=True, index_label="index")

                if loss_val < cur_min_val_error:
                    torch.save(model.state_dict(), os.path.join(save_path, "best_model.pth"))
                    cur_min_val_error = loss_val
                    print('New best model saved!')

            df = pd.DataFrame(list(zip(list_mse, list_triplet, list_eval)), columns=['MSE', 'Triplet', "Eval MSE"])

            df.to_csv(os.path.join(save_path, "loss.csv"), index=True, index_label="index")

            # ── Loss plot (comparable to forward_once_california.py) ──────────
            epochs_axis = list(range(1, len(list_mse) + 1))
            fig, ax = plt.subplots(figsize=(10, 5))
            fig.suptitle(
                f"Siamese Network – MSE Loss ({config['logging_params']['approach']}, "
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
            config['logging_params']['date'] = str(datetime.datetime.now()).split('.')[0]
            torch.save(model.state_dict(), os.path.join(save_path, "last_model.pth"))
            file = open(os.path.join(save_path, "parameters.yaml"), "w")
            yaml.dump(config, file)
            file.close()
            print("Saved PyTorch Model State to last_model.pth")
            print("Done!")


def add_arguments():
    ap = argparse.ArgumentParser(prog='SSR', description='SSR')
    ap.add_argument('--config', '-c', dest="filename", metavar='FILE', help='path to the config file',
                    default='configs/config.yml')
    ap.add_argument('--mode', '-m',
                    dest="mode",
                    choices=['backprop', 'forward_forward'],
                    help='training mode: backprop (default) or forward_forward',
                    default='backprop')

    args = ap.parse_args()
    return args


if __name__ == '__main__':
    args = add_arguments()
    main(args)
