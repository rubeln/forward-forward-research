import pandas as pd
import torch as th

from legacy.prior_research.ff_playground.src.utils import contrastive


def _apply_forward_forward_update(model, img0, img1, label, device, lr_fo=0.8e-3, lr_out=0.8e-2, grad_clip=1.0):
    """Apply one Forward-Forward-style update for a pair of inputs and a target label."""

    def _goodness_update(W, b, h_in, h_out, z, e, has_relu):
        if has_relu:
            rmask = (z > 0).float()
            delta = e * 2.0 * h_out * rmask
        else:
            delta = e * 2.0 * h_out
        dnorm = th.norm(delta, dim=1, keepdim=True)
        scale = th.clamp(grad_clip / (dnorm + 1e-8), max=1.0)
        delta = delta * scale
        W.data -= lr_fo * (delta.T @ h_in) / h_in.shape[0]
        b.data -= lr_fo * delta.mean(dim=0)


    img0 = img0.to(device).float()
    img1 = img1.to(device).float()
    label = label.to(device).float()

    # fc1 layout: [0] L2Normalize (input), [1] Linear, [2] ReLU,
    #             [3] L2Normalize (hidden), [4] Linear (embedding, no activation).
    # Renormalizing after the ReLU (not just the raw input) keeps activation scale bounded
    # across depth, matching fo_basic/forward_once_regression_multiple_optimized_LR.py's
    # bias_norm() renormalization after every hidden layer. Going through model.fc1[...] directly
    # (instead of model.forward_once()) keeps this manual replica in sync with the real module so
    # backprop, forward-forward, validate() and predict.py all see identical normalization.
    with th.no_grad():
        x0 = model.fc1[0](img0)
        z0_1 = model.fc1[1](x0)
        h0_1 = model.fc1[2](z0_1)
        h0_1n = model.fc1[3](h0_1)
        h0_2 = model.fc1[4](h0_1n)

        x1 = model.fc1[0](img1)
        z1_1 = model.fc1[1](x1)
        h1_1 = model.fc1[2](z1_1)
        h1_1n = model.fc1[3](h1_1)
        h1_2 = model.fc1[4](h1_1n)

        concat = th.cat((h0_2, h1_2), dim=1)
        output = model.fc2[0](concat)

        label_col = label.unsqueeze(1)
        e = output - label_col
        mse = th.nn.functional.mse_loss(output, label_col).item()

        e_clipped = th.clamp(e, -grad_clip, grad_clip)
        model.fc2[0].weight.data -= lr_out * (e_clipped.T @ concat) / img0.shape[0]
        model.fc2[0].bias.data -= lr_out * e_clipped.mean(dim=0)

        _goodness_update(model.fc1[4].weight, model.fc1[4].bias,
                         h0_1n, h0_2, z=None, e=e, has_relu=False)
        _goodness_update(model.fc1[4].weight, model.fc1[4].bias,
                         h1_1n, h1_2, z=None, e=e, has_relu=False)
        _goodness_update(model.fc1[1].weight, model.fc1[1].bias,
                         x0, h0_1, z=z0_1, e=e, has_relu=True)
        _goodness_update(model.fc1[1].weight, model.fc1[1].bias,
                         x1, h1_1, z=z1_1, e=e, has_relu=True)

    return mse


def validate(dataloader, model, device):
    """Validation of the current state of the neural network.

    Args:
        dataloader: validation dataloader.
        model: current state of the neural network.
        device: cuda or cpu

    Returns:
        float: MSE Loss
    """
    loss_func_mse = th.nn.MSELoss(reduction="mean")
    mse = 0
    with th.no_grad():
        for i, data in enumerate(dataloader, 0):
            img0, img1, label = data
            img0, img1, label = img0.to(device), img1.to(device), label.to(device)
            output = model(img0, img1)
            loss = loss_func_mse(output.float(), th.unsqueeze(label, dim=1).float())
            mse += loss.item()

    print(f"MSE Loss Evaluation: {mse}")
    return mse


def train_forward_forward(dataloader, model, device, lr_fo=0.8e-3, lr_out=0.8e-2, grad_clip=1.0):
    """Training function for tuples using the Forward-Forward algorithm (no backpropagation)."""

    mse = 0

    for i, data in enumerate(dataloader, 0):
        img0, img1, label = data
        mse += _apply_forward_forward_update(model, img0, img1, label, device,
                                             lr_fo=lr_fo, lr_out=lr_out, grad_clip=grad_clip)

    print(f"MSE Loss (Forward-Forward): {mse}")
    return mse


def train(dataloader, model, optimizer, device, mode='backprop', lr_fo=0.8e-3, lr_out=0.8e-2, grad_clip=1.0):
    """Training function for tuples.

    Args:
        dataloader: training dataloader.
        model: current state of the neural network.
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

    loss_func_mse = th.nn.MSELoss(reduction="mean")
    mse = 0

    for i, data in enumerate(dataloader, 0):
        img0, img1, label = data
        img0, img1, label = img0.to(device), img1.to(device), label.to(device)
        optimizer.zero_grad()
        output = model(img0, img1)
        loss = loss_func_mse(output.float(), th.unsqueeze(label, dim=1).float())
        loss.backward()
        optimizer.step()
        mse += loss.item()

    print(f"MSE Loss: {mse}")
    return mse


def train_triplet(dataloader, model, optimizer, device, posneg=5, mode='backprop',
                  lr_fo=0.8e-3, lr_out=0.8e-2, grad_clip=1.0):
    """Training function for triplets.

    When mode='backprop', it uses the ranked-list triplet loss.
    When mode='forward_forward', it uses the same forward-forward update rule as the tuple step,
    treating positive pairs as targets 0 and negative pairs as targets 1.
    """
    loss_func_triplet = contrastive.RankedListLoss(margin=0.1, boundary=0.3)
    rankedlistloss = 0
    list_indices = []
    list_positives = []
    list_negatives = []

    for i, data in enumerate(dataloader, 0):
        multi = posneg
        img_a, img_p, img_n, label, index, positives, negatives = data
        num_features = img_a.shape[-1]
        img_a = th.reshape(img_a, (multi * img_a.shape[0], num_features))
        img_p = th.reshape(img_p, (multi * img_p.shape[0], num_features))
        img_n = th.reshape(img_n, (multi * img_n.shape[0], num_features))

        if mode == 'forward_forward':
            pos_target = th.zeros(img_a.shape[0], device=device, dtype=th.float32)
            neg_target = th.ones(img_a.shape[0], device=device, dtype=th.float32)
            pos_loss = _apply_forward_forward_update(model, img_a, img_p, pos_target, device,
                                                     lr_fo=lr_fo, lr_out=lr_out, grad_clip=grad_clip)
            neg_loss = _apply_forward_forward_update(model, img_a, img_n, neg_target, device,
                                                     lr_fo=lr_fo, lr_out=lr_out, grad_clip=grad_clip)
            rankedlistloss += 0.5 * (pos_loss + neg_loss)
        else:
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

    df = pd.DataFrame(list(zip(list_indices, list_positives, list_negatives)),
                      columns=['indices', 'positives', "negatives"])
    df.sort_values('indices', inplace=True)

    return rankedlistloss, df








