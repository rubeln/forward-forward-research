# import the necessary libraries
import numpy as np
import pandas as pd
import torch as th
import torch.nn as nn
import torch.nn.functional as F


class L2Normalize(nn.Module):
    """Per-sample L2 normalization layer.

    Mirrors the normalization used by both training_modes.py's forward-forward update and
    regression_datasets/forward_once_regression_multiple_optimized_LR.py's ForwardOnceRegressor,
    which renormalizes activations after every hidden layer (not just the raw input) to keep
    activation scale bounded across depth. Having it as a real layer inside fc1 means backprop,
    forward-forward, validate() and predict.py all see the exact same normalized activations
    instead of only the manual forward-forward update path normalizing its input.
    """

    def forward(self, x):
        return F.normalize(x, p=2, dim=1)


# create a siamese network
class SiameseNetworkNew(nn.Module):
    """Siamese Network class
    with model architecture and forward pass"""

    def __init__(self, **config):
        super(SiameseNetworkNew, self).__init__()

        # Setting up the Sequential of CNN Layers
        # L2Normalize is inserted before the first Linear (normalize raw input) and again
        # after the ReLU (renormalize the hidden activation before it feeds the embedding
        # layer), matching the reference implementation's per-layer renormalization.
        self.fc1 = nn.Sequential(
            L2Normalize(),
            nn.Linear(config['in_channels'], config['number_of_neurons']),
            nn.ReLU(inplace=True),
            L2Normalize(),
            nn.Linear(config['number_of_neurons'], config['number_of_neurons']))

        self.fc2 = nn.Sequential(
            nn.Linear(config['number_of_neurons'] * 2, 1))

    def forward_once(self, x):
        # Forward pass
        output = self.fc1(x)
        return output

    def forward_second(self, x):
        return self.fc2(x)

    def forward(self, input1, input2, getting_intermediate=False):
        if not getting_intermediate:
            # forward pass of input 0
            output1 = self.forward_once(input1.float())
            # forward pass of input 2
            output2 = self.forward_once(input2.float())
            concat = th.cat((output1, output2), 1)  ## oder 0? das andere hat anscheinend eine andere Drehung?
            output = self.forward_second(concat)
            return output.float()
        else:
            # forward pass of input 0
            output1 = self.forward_once(input1.float())
            # forward pass of input 2
            output2 = self.forward_once(input2.float())
            return output1, output2


class SiameseDataset():
    """
    A class to represent Siamese Dataset

    ...

    Attributes
    ----------
    labeled_data : str
        path of labeled samples
    labels : str
        path of csv with pairs of labeled samples and their differences

    Methods
    -------
    __getitem__(self, index):
        return sample_1, samples_2, difference
     """


    def __init__(self, training_csv=None, training_dir=None, transform=None):
        # used to prepare the labels and images path
        self.labeled_data = pd.read_csv(training_dir,
                                        na_values='?', comment='\t',
                                        sep=',', header=0)
        self.labels = pd.read_csv(training_csv,
                                  na_values='?', comment='\t',
                                  sep=',', header=0)

    def __getitem__(self, index):
        # labeled_data = self.labeled_data.drop(columns = "index")
        # Drop the target column (last column) to get features only
        target_column = self.labeled_data.columns[-1]
        labeled_data = self.labeled_data.drop(columns=[target_column])
        labeled_data = labeled_data.set_index("index")

        element1, element2 = self.labels.loc[index]["Sample1"], self.labels.loc[index]["Sample2"]
        data0 = np.asarray(labeled_data.loc[element1]).astype(float)
        data1 = np.asarray(labeled_data.loc[element2]).astype(float)
        label = self.labels.loc[index]["Difference"]

        return data0, data1, label

    def __len__(self):
        return len(self.labels)


class TripletDataset():
    """
        A class to represent Triplet Dataset

        ...

        Attributes
        ----------
        training_labeled : str
            path of labeled samples for anchor
        training_unlabeled : str
            path of unlabeled samples for positives/negatives
        neuralnet : torch.model
            trained model
        number_posneg : int
           number of samples for positives/negatives

        Methods
        -------
        __getitem__(self, index):
            return positive, negative, anchor, indices positives, indices positives
        """

    def __init__(self, training_labeled=None, training_unlabeled=None, neuralnet=None, number_posneg=5):
        # used to prepare the labels and images path
        self.labeled_data = pd.read_csv(training_labeled,
                                        na_values='?', comment='\t',
                                        sep=',', header=0)
        self.unlabeled_data = pd.read_csv(training_unlabeled,
                                          na_values='?', comment='\t',
                                          sep=',', header=0)
        self.net = neuralnet
        self.numberposneg = number_posneg

    def __getitem__(self, index):

        ### extract triplets
        ld = self.labeled_data
        # Get the target column name (last column)
        target_column = self.labeled_data.columns[-1]
        labeled_data = self.labeled_data.drop(columns=["index", target_column])
        # labeled_data = labeled_data.set_index("index")
        ud = self.unlabeled_data
        ud = ud.set_index("index")
        unlabeled_data = self.unlabeled_data.drop(columns=[target_column])
        unlabeled_data = unlabeled_data.set_index("index")

        labeled_sample = labeled_data.loc[index]
        list_of_indices = unlabeled_data.index.values.tolist()
        list_of_distances = []
        
        # Get the number of features dynamically
        num_features = len(labeled_sample)

        device = th.device('cuda:0' if th.cuda.is_available() else 'cpu')
        self.net.eval()
        for i in list_of_indices:
            with th.no_grad():
                # __call__ magic method automatically calls forward of SiameseNetworkNew
                output_1, output_2 = self.net(
                    th.reshape(th.from_numpy(labeled_sample.to_numpy().astype(float)), (1, num_features)).to(device),
                    th.reshape(th.from_numpy(unlabeled_data.loc[i].to_numpy().astype(float)), (1, num_features)).to(device),
                    getting_intermediate=True)
                difference = F.pairwise_distance(output_1, output_2)
            list_of_distances.extend([difference.cpu().detach().numpy()[0]])

        a = np.argsort(list_of_distances)

        from sklearn.cluster import KMeans
        from sklearn.metrics import pairwise_distances_argmin_min

        ## use True if clustering 5 most representive samples out of the 30 closest/farthest
        number_for_clustering = 30
        use_clusetering = False
        if use_clusetering:
            index_positives = a[0:number_for_clustering]
            index_negatives = a[-number_for_clustering:]
            positives_30 = unlabeled_data.iloc[a[0:self.numberposneg]].to_numpy().astype(float)
            negatives_30 = unlabeled_data.iloc[-self.numberposneg:].to_numpy().astype(float)

            kmeans_pos = KMeans(n_clusters=5, random_state=0).fit(positives_30)
            closest_pos, _ = pairwise_distances_argmin_min(kmeans_pos.cluster_centers_, positives_30)
            kmeans_neg = KMeans(n_clusters=5, random_state=0).fit(negatives_30)
            closest_neg, _ = pairwise_distances_argmin_min(kmeans_neg.cluster_centers_, negatives_30)

            positive = positives_30[closest_pos]
            indices_pos = index_positives[closest_pos]
            indices_neg = index_negatives[closest_neg]
            negative = negatives_30[closest_neg]
        else:
            indices_pos = a[0: self.numberposneg]
            indices_neg = a[-self.numberposneg:]
            positive = unlabeled_data.iloc[indices_pos].to_numpy().astype(float)
            negative = unlabeled_data.iloc[indices_neg].to_numpy().astype(float)
            anchor = np.tile(labeled_sample.to_numpy().astype(float), (5, 1))

        indices_neg.sort()
        indices_pos.sort()

        # Get the target column value (last column)
        target_column = ld.columns[-1]
        return anchor, positive, negative, ld.iloc[index][target_column], index, indices_pos, indices_neg

    def __len__(self):
        return len(self.labeled_data)
