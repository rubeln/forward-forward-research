# Deep Metric Learning-Based Semi-Supervised Regression With Alternate Learning

This repository contains code of the paper [`Deep Metric Learning-Based Semi-Supervised Regression With Alternate Learning`](https://arxiv.org/abs/2202.11388) accepted at IEEE International Conference on Image Processing (ICIP) 2022. This work has been developed at the [Remote Sensing Image Analysis group](https://rsim.berlin/) by [Adina Zell](https://rsim.berlin/team/members/adina-zell), [Gencer Sümbül](https://www.user.tu-berlin.de/gencersumbul/) and [Begüm Demir](https://begumdemir.com/).

If you use this code, please cite our paper given below:
> A. Zell, G. Sumbul and B. Demіr, "[Deep Metric Learning-Based Semi-Supervised Regression With Alternate Learning](https://arxiv.org/abs/2202.11388)", IEEE International Conference on Image Processing (ICIP), Bordeaux, France, 2022.

```
@article{Zell:2022,
  author={A. {Zell} and G. {Sumbul} and B. {Demіr}},
  journal={IEEE International Conference on Image Processing (ICIP), Bordeaux, France}, 
  title={Deep Metric Learning-Based Semi-Supervised Regression With Alternate Learning}, 
  year={2022}
}
```


![](DML_Video.mp4)


## Requirements

 - Python 3.8
 - Pytorch 1.10
 
 Libraries installation:
```
pip install -r requirements.txt
```

## Datasets

We have tested the method on three different regression datasets from [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/index.php).  To create train-tests split with a different number of labeled samples and directly the labeled pairs for the training , use the script [createPairs.py](https://git.tu-berlin.de/zelladin/semi-supervised-regression/-/blob/main/createPairs.py). 
```
python3 createPairs.py -p "Path to csv file"
```

## Training

The script `main.py` expects a `YAML` configuration file path as a comand line argument. This file can contain the following related parameters:

`dataset_params`: 

 - `dataset_path`: The path to folder containing the training-test splits and data
 - `num_labeled_samples`: The number of labeled samples the model should be trained with (e.g. [10,20]) 
 - `num_splits`: The number of random splits per number of labeled samples

`model_params`: 

 - `name`: The name of the network architecture
 - `number_of_neurons`: The number of neurons for the second hidden layer
 - `in_channels`: The number of sample features

`exp_params`: 

 - `batch_size`: Batch size used during training.
 - `epochs`: The number of epochs for the training
 - `LR`: The initial learning rate
 - `optimizer`: Name of the optimizer (e.g., "Adam")
 - `num_posneg`: The number of positives and negatives per anchor

`logging_params`: 

 - `number`: leave empty. It is added during training and is referring to the num_splits for saving
 - `save_dir`: The folder name, where config and model weights are saved
 - `approach`: The name of the approach
 - `name`: Any additional name
 - `manual_seed`: seed for reproducibility 
 - `date`: leave empty, is added during training


## Prediction
To predict the final regression value for unlabeled samples run the script [predict.py](https://git.tu-berlin.de/zelladin/semi-supervised-regression/-/blob/main/predict.py). The name of the final regression value and the number of unlabeled samples needs to be adapted in the script.
```
python3 predict.py -p "Path to .yam file of the trained network"
```


## Authors

Adina Zell (https://rsim.berlin/team/members/adina-zell)

## License
The code in this repository to facilitate the use of the `DML-S2R` is licensed under the **MIT License**:

```
MIT License

Copyright (c) 2022 The Authors of The Paper, "Deep Metric Learning-Based Semi-Supervised Regression With Alternate Learning"

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

