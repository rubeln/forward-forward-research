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

def train_forward_forward(dataloader, model, device, lr_fo=0.8e-3, lr_out=0.8e-2, grad_clip=1.0):
    """ Training function for tuples using the Forward-Forward algorithm (no backpropagation).

    For each hidden layer the goodness-based weight update is applied:
        goodness  g  = sum(h^2)
        delta        = e * 2 * h * relu'(z)
        W           -= lr_fo * outer(h_in, delta)   (averaged over batch)
        b           -= lr_fo * delta

    The output layer uses the delta rule:
        W_out -= lr_out * e * h_last
        b_out -= lr_out * e

    Inputs are L2-normalised before the forward pass (as in forward_once_california.py).

                Args:
                    dataloader: DataLoader yielding (img0, img1, label) tuples.
                    model: SiameseNetworkNew instance.
                    device: 'cuda' or 'cpu'.
                    lr_fo: Learning rate for hidden-layer goodness updates.
                    lr_out: Learning rate for output-layer delta updates.
                    grad_clip: Maximum per-sample gradient norm for clipping.
                Returns:
                    float: MSE Loss
                 """

    def _goodness_update(W, b, h_in, h_out, z, e, has_relu):
        """Goodness-based update for one linear layer (batched, in-place)."""
        if has_relu:
            rmask = (z > 0).float()
            delta = e * 2.0 * h_out * rmask      # [batch, fan_out]
        else:
            delta = e * 2.0 * h_out              # [batch, fan_out]
        # Per-sample gradient clipping
        dnorm = th.norm(delta, dim=1, keepdim=True)
        scale = th.clamp(grad_clip / (dnorm + 1e-8), max=1.0)
        delta = delta * scale
        # Mean update over batch  (W shape is [out, in], so delta.T @ h_in gives [out, in])
        W.data -= lr_fo * (delta.T @ h_in) / h_in.shape[0]
        b.data -= lr_fo * delta.mean(dim=0)

    loss_func_mse = th.nn.MSELoss(reduction="mean")
    mse = 0

    for i, data in enumerate(dataloader, 0):
        img0, img1, label = data
        img0, img1 = img0.to(device).float(), img1.to(device).float()
        label = label.to(device).float()

        with torch.no_grad():
            # L2-normalise inputs (mirrors forward_once_california.py)
            x0 = th.nn.functional.normalize(img0, p=2, dim=1)  # [batch, features]
            x1 = th.nn.functional.normalize(img1, p=2, dim=1)

            # --- Forward pass through shared fc1 for both inputs ---
            z0_1 = model.fc1[0](x0)   # pre-ReLU:  [batch, 100]
            h0_1 = model.fc1[1](z0_1)  # post-ReLU: [batch, 100]
            h0_2 = model.fc1[2](h0_1)  # 2nd linear: [batch, 100]

            z1_1 = model.fc1[0](x1)
            h1_1 = model.fc1[1](z1_1)
            h1_2 = model.fc1[2](h1_1)

            # --- Output layer ---
            concat = th.cat((h0_2, h1_2), dim=1)  # [batch, 200]
            output = model.fc2[0](concat)           # [batch, 1]

            label_col = label.unsqueeze(1)           # [batch, 1]
            e = output - label_col                   # prediction error [batch, 1]
            mse += loss_func_mse(output, label_col).item()

            # === Forward-Forward weight updates (manual, no autograd) ===

            # Output layer fc2[0]: delta rule
            e_clipped = th.clamp(e, -grad_clip, grad_clip)
            model.fc2[0].weight.data -= lr_out * (e_clipped.T @ concat) / img0.shape[0]
            model.fc2[0].bias.data   -= lr_out * e_clipped.mean(dim=0)

            # fc1[2] (second linear, no ReLU after): goodness update for both inputs
            _goodness_update(model.fc1[2].weight, model.fc1[2].bias,
                             h0_1, h0_2, z=None, e=e, has_relu=False)
            _goodness_update(model.fc1[2].weight, model.fc1[2].bias,
                             h1_1, h1_2, z=None, e=e, has_relu=False)

            # fc1[0] (first linear + ReLU): goodness update for both inputs
            _goodness_update(model.fc1[0].weight, model.fc1[0].bias,
                             x0, h0_1, z=z0_1, e=e, has_relu=True)
            _goodness_update(model.fc1[0].weight, model.fc1[0].bias,
                             x1, h1_1, z=z1_1, e=e, has_relu=True)

    print(f"MSE Loss (Forward-Forward): {mse}")
    return mse


def train(dataloader, model, optimizer, device, mode='backprop', lr_fo=0.8e-3, lr_out=0.8e-2, grad_clip=1.0):
    """ Training function for tuples

                Args:
                    dataloader: current state of the neural network.
                    model: number of positives and negatives samples per anchor.
                    optimizer: selected optimizer (unused when mode='forward_forward').
                    device: cuda or cpu
                    mode: 'backprop' (default) or 'forward_forward'
                    lr_fo: learning rate for hidden-layer goodness updates (Forward-Forward only).
                    lr_out: learning rate for output-layer delta updates (Forward-Forward only).
                    grad_clip: max per-sample gradient norm for clipping (Forward-Forward only).
                Returns:
                    float: MSE Loss
                 """
    if mode == 'forward_forward':
        return train_forward_forward(dataloader, model, device,
                                     lr_fo=lr_fo, lr_out=lr_out, grad_clip=grad_clip)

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
    loss_func_triplet = contrastive.RankedListLoss(margin=0.001, boundary=0.1)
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








