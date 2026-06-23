import torch as th
import torch.nn.functional as F


class ContrastiveLoss(th.nn.Module):
    """Contrastive loss function"""

    def __init__(self, margin=2.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, output1, output2, label):
        euclidean_distance = F.pairwise_distance(output1, output2)
        loss = th.mean(1 / 2 * (1-label) * th.pow(euclidean_distance, 2) +
                          1 / 2 * (label) * th.pow(th.clamp(self.margin - euclidean_distance, min=0.0), 2))


        return loss


class RankedListLoss(th.nn.Module):
    """Ranked List Loss from https://arxiv.org/pdf/1903.03238.pdf"""

    def __init__(self, margin =2.0, boundary = 5, Tp = -0.5, Tn = -0.5):
        super(RankedListLoss, self).__init__()
        self.margin = margin # 35
        self.boundary = boundary # 40
        self.Tp = Tp
        self.Tn = Tn

    def forward(self, distance_positive, distance_negative, label):
        #self.boundary = 0.8*th.max(145-label, th.abs(0-label))
        #self.margin = self.boundary - 0
        distance_positive = th.abs(distance_positive)
        distance_negative = th.abs(distance_negative)

        weight_negativ = th.exp(self.Tn* (self.boundary-distance_negative))
        weight_positiv = th.exp(self.Tp* (distance_positive-(self.boundary-self.margin)))
        positive_pairs = F.relu(distance_positive-(self.boundary-self.margin))
        negative_pairs = F.relu(self.boundary-distance_negative)
        loss_positive = th.sum((weight_positiv/th.sum(weight_positiv))*positive_pairs)
        loss_negative = th.sum((weight_negativ / th.sum(weight_negativ)) * negative_pairs)
        loss = th.mean(1 / 2 * loss_positive +
                          1 / 2 * loss_negative)
        return loss

class MSE(th.nn.Module):
    """
    Mean Squared Error loss
    Takes embeddings of an anchor sample, a positive sample and a negative sample
    """
    def __init__(self, margin=2.0):
        super(MSE, self).__init__()
        self.margin = margin
    def forward(self, input, output):
        return th.mean((input - output) ** 2)


class MAE(th.nn.Module):
    """
        Mean Absolute Error loss
        Takes embeddings of an anchor sample, a positive sample and a negative sample
        """
    def __init__(self, margin=2.0):
        super(MAE, self).__init__()
        self.margin = margin
    def forward(self, input, output):
        return th.mean((th.abs(input - output)))

class TripletLoss(th.nn.Module):
    """
    Triplet loss
    Takes embeddings of an anchor sample, a positive sample and a negative sample
    """

    def __init__(self, margin):
        super(TripletLoss, self).__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative, size_average=True):
        distance_positive = F.pairwise_distance(anchor, positive)
        distance_negative = F.pairwise_distance(anchor, negative)
        losses = F.relu(distance_positive - distance_negative + self.margin)
        return losses.mean() if size_average else losses.sum()
