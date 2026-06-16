import pandas as pd
import torch
import torch as th

print(torch.__version__)



import torch

def validate(dataloader, model, device):
    """ Validation of the current state of the neural network

            Args:
                dataloader: current state of the neural network.
                model: number of positives and negatives samples per anchor.
                device: cuda or cpu
            Returns:
                float: MSE Loss
             """
    size = len(dataloader.dataset)

    loss_func_mse = th.nn.MSELoss(reduction="mean")
    mse = 0
    with torch.no_grad():
        for i, data in enumerate(dataloader, 0):
            img0, img1, label = data
            img0, img1, label = img0.to(device), img1.to(device), label.to(device)
            output = model(img0, img1)
            loss = loss_func_mse(output.float(), torch.unsqueeze(label, dim=1).float())
            mse += loss.item()

    print(f"MSE Loss Evaluation: {mse}")
    return mse

def train(dataloader, model, optimizer, device):
    """ Training function for tuples

                Args:
                    dataloader: current state of the neural network.
                    model: number of positives and negatives samples per anchor.
                    optimizer: selected optimizer
                    device: cuda or cpu
                Returns:
                    float: MSE Loss
                 """
    size = len(dataloader.dataset)

    loss_func_mse = th.nn.MSELoss(reduction="mean")
    mse = 0

    for i, data in enumerate(dataloader, 0):
        img0, img1, label = data
        img0, img1, label = img0.to(device), img1.to(device), label.to(device)
        optimizer.zero_grad()
        output = model(img0, img1)
        loss = loss_func_mse(output.float(), torch.unsqueeze(label, dim=1).float())
        loss.backward()
        optimizer.step()
        mse += loss.item()

    print(f"MSE Loss: {mse}")
    return mse

def train_triplet(dataloader, model, optimizer, device, posneg = 5):
    """ Training function for triplets

                    Args:
                        dataloader: current state of the neural network.
                        model: number of positives and negatives samples per anchor.
                        optimizer: selected optimizer
                        device: cuda or cpu
                        int posneg: number of positives/ negatives per anchor
                    Returns:
                        float: Ranked List Loss
                     """
    size = len(dataloader.dataset)

    import contrastive
    loss_func_triplet = contrastive.RankedListLoss(margin=100)
    rankedlistloss = 0
    list_indices = []
    list_positives = []
    list_negatives = []

    for i, data in enumerate(dataloader, 0):
        multi = posneg
        img_a, img_p, img_n ,label, index, positives, negatives = data
        # Get the number of features from the last dimension of the data shape
        num_features = img_a.shape[-1]
        img_a, img_p, img_n= th.reshape(img_a, (multi * img_a.shape[0], num_features)), th.reshape(img_p, (
        multi * img_p.shape[0], num_features)), th.reshape(img_n, (multi * img_n.shape[0], num_features))
        img_a, img_p, img_n = img_a.to(device), img_p.to(device), img_n.to(device)
        optimizer.zero_grad()
        output_p = model(img_a, img_p)
        output_n = model(img_a, img_n)
        triplet_loss = loss_func_triplet(output_p, output_n, label)
        triplet_loss.backward()
        optimizer.step()
        rankedlistloss += triplet_loss.item()
        list_indices.extend(index.detach().numpy())
        list_positives.extend(positives.detach().numpy())
        list_negatives.extend(negatives.detach().numpy())


    print(f"TripletLoss Loss: {rankedlistloss}")

    ## save sample indices which where choosen for positives and negatives for the given anchor
    df = pd.DataFrame(list(zip(list_indices, list_positives, list_negatives)),
                      columns=['indices', 'positives', "negatives"])
    df.sort_values('indices', inplace= True)


    return rankedlistloss, df








