# DataML
## License and Copyright
Copyright (C) 2020-2026: Nicola Ferralis <feranick@hotmail.com>.

Licensed under the GNU GPL v3 or later.

## Ind troduction
DataML Regression and Classification of sparse data using Neural Networks of Decision Forests.
- Currently supported ML architectures:
    - Classifier/Regressor (`Scikit-learn`, `TensorFlow`, `TensorFlow-Lite`)
- Required libraries for prediction using SciKit-Learn (`DataML_DF`):
    - `scikit-learn`: version `1.8.0`.
- Required libraries for prediction using Tensorflow (`DataML`):
    - tensorflow (version >= `2.16.2` - `v2.19.1` recommended)
    - Optional: [`ai_edge_litert` (v=> `1.1.4`)] (https://ai.google.dev/edge/litert) (alternatively yet soon to be deprecated: [`tensorflow-lite` runtime](https://www.tensorflow.org/lite/guide/python))
    - Optional: `ai_edge_litert` runtime with [Coral EdgeTPU](https://coral.ai/docs/accelerator/get-started/)
   
- Currently supported Decision Forests estimators:
    - [GradientBoosting](https://scikit-learn.org/stable/modules/ensemble.html#gradient-boosted-trees) (default)
    - [RandomForest](https://scikit-learn.org/stable/modules/ensemble.html#forest)
    - [HistGradientBoosting](https://scikit-learn.org/stable/modules/ensemble.html#histogram-based-gradient-boosting)
    - [DecisionTree](https://scikit-learn.org/stable/modules/tree.html)

Installation
=============
## Installation from available wheel package
If available from the main site, you can install SpectraKeras by running:

    python3 -m pip install --upgrade dataml-v2026.9.11.3-py3-none-any.whl
    
SpectraKeras_CNN and Spectrakeras_MLP are available directly from the command line.
NOTE: The Utilities in the `Utilities` folder are not included in the package, and can be run locally as needed.

## Make your own wheel package
Make sure you have the PyPA build package installed:

    python3 -m pip install --upgrade build
    
To build the wheel package from the `DataML` folder run:

    python3 -m build
    
A wheel package is available in the subfolder `dist`. You can install it following the instructions shown above.

## Compatibility and dependences
This software requires Python (3.9 or higher). It has been tested with Python 3.10 or higher which is the recommended platform. It is not compatible with python 2.x. Additional required packages:

    numpy
    scikit-learn (==1.8.0)
    scipy
    matplotlib
    pandas
    pydot
    graphviz
    h5py
    tensorflow (>= 2.16.2)
    tabpfn (experimental, if using TabPFN transformer model)
    
In addition, these packages may be needed depending on your platform (via ```apt-get``` in debian/ubuntu or ```port``` in OSX):
    
    python3-tk
    graphviz
    tkinterdnd2 (for GUI)
    
Initial support for `pytorch` and `jax` have been added. This is because of the use of `keras 3`, that agnostically handles calls regardless of the backend. Yet a new library is added to allow for correct setting up the backend within your system including single or multi-GPU. If you rely on `slurm` for job subission, submission scripts are also available. To configure your slurm, depending on the hardware available, please refer to [Slurm-Scripts](https://github.com/feranick/Slurm-Tools). 

These are found in Unix based systems using common repositories (apt-get for Debian/Ubuntu Linux, or MacPorts for MacOS). More details in the [scikit-learn installation page](http://scikit-learn.org/stable/install.html).

[TensorFlow](https://www.tensorflow.org) is needed only if flag is activated. Instructions for Linux and MacOS can be found in [TensorFlow installation page](https://www.tensorflow.org/install/). Pip installation is the easiest way to get going. Tested with TensorFlow v.1.15+. TensorFlow 2.x (2.3 or higher preferred) is the currently sipported release. 

Prediction can be carried out using the regular tensorflow, or using [tensorflow-lite](https://www.tensorflow.org/lite/) for [quantized models](https://www.tensorflow.org/lite/performance/post_training_quantization). Loading times of tflite (direct or via [ai_edge_litert](https://github.com/google-ai-edge/LiteRT) (or the previous [tflite-runtime](https://www.tensorflow.org/lite/guide/python)) are significantly faster than tensorflow with minimal loss in accuracy. SpectraKeras provides an option to convert tensorflow models to quantized tflite models. TFlite models have been tested in Linux x86-64, arm7 (including Raspberry Pi3) and aarm64, MacOS, Windows. For using quantized model (specifically when deployed on Coral EdgeTPU), TF 2.17 or higher is recommended. 

Usage
===================
Two separate executables are available for Neural-Network-based ML (DataML) and Decision Forests (DataML_DF):

## Decision Forests: DataML_DF

 Train (Random cross validation):
  `DataML_DF -t <learningFile>`

 Train (with external validation):
  `DataML_DF -t <learningFile> <validationFile>`
  
 Train and feature reduction (Random cross validation):
  `DataML_DF -r <min_number_features> <learningFile>`

 Train and feature reduction (with external validation):
  `DataML_DF -r <min_number_features> <learningFile> <validationFile>`
  
 Run hyperparameter optimization (Random cross validation):
  `DataML_DF -o <type of optimization> <learningFile>`
 
 Run hyperparameter optimization (with external validation):
  `DataML_DF -o <type of optimization> <learningFile> <validFile>`

 Predict from CSV file for multiple samples (DataML_DF only):
   `DataML_DF -c <testFile.csv>`

 Predict:
  `DataML_DF -p <testFile>`

 Batch predict:
  `DataML_DF -b <folder>`

 Batch predict on validation data in single file:
  `DataML_DF -v <singleValidationFile>`
  
 Generate optimal values for a single parameter given the target value of the prediction:
  `DataML_DF -g <paramFile> <paramToSearch> <minValue> <maxValue> <step>`
  
###Notes: 
Available Decision forests estimators that can be set using the `typeDF` flag:
- `GradientBoosting` (default)
- `RandomForest`
- `HistGradientBoosting`
- `DecisionTree`

Available methods for augmenting training data, using working models to get classes. It can be set using the `typeDimRed` flag:
- `NormalDistribution` (default): Random normal distribution from mean and stdev from each feature
- `DiffuseDistribution`: Adding random percentage from the max to each feature.

Available dimension reduction methods that can be selected using the `typeDimRed` flag:
- `SparsePCA`
- `PCA`
- `TruncatedSVD`
- `Autoencoder`

## Neural Networks: DataML

Train (Random cross validation):
  `python3 DataML.py -t <learningFile>`

 Train (with external validation):
  `DataML -t <learningFile> <validationFile> `

 Train (with external validation, with labels normalized with pkl file):
  `DataML -t <learningFile> <validationFile> <pkl normalization file>`

 Predict (no label normalization used):
  `DataML -p <testFile>`

 Predict (labels normalized with pkl file):
  `DataML -p <testFile> <pkl normalization file>`

 Batch predict (no label normalization used):
  `DataML -b <folder>`

 Batch predict (labels normalized with pkl file):
  `DataML -b <folder> <pkl normalization file>`

 Batch predict from CSV file for multiple samples (DataML_DF only):
  DataML_DF -c <testfile.csv>

 Batch predict on validation data in single file:
  DataML_DF -v <singleValidationFile>

 Generate optimal values for a single parameter given the target value of the prediction:
  DataML_DF -g <paramFile> <paramToSearch> <minValue> <maxValue> <step>

  DataML_DF -v <singleValidationFile>

 Generate new training set using normal or diffused randomization on each feature:
  DataML_DF -g <learningFile> <pkl normalization file>

 Types of estimators:
  - RandomForest
  - HistGradientBoosting
  - GradientBoosting
  - DecisionTree

 Run hyperparameter optimization (Random cross validation):
  DataML_DF -o <type of optimization> <learningFile>

 Run hyperparameter optimization (with external validation):
  DataML_DF -o <type of optimization> <learningFile> <validFile>

 Types of optimization:
  1 - max_depth, max_features
  2 - max_depth (restricted), max_features
  3 - max_depth
  4 - max_features
  5 - n_estimators [10-1000]
  6 - n_estimators [10-1000], max_depth
  7 - n_estimators [10-1000], max_features
  8 - random_state, max_depth, max_features
  9 - n_estimators [10-1000], random_state, max_depth, max_features
  else - custom file
  
## Denoising Autoencoder: DataML_DAE
  Train DAE:
   DataML_DAE -t <learningFile>
  Augment data from <learningFile> using DAE:
   DataML_DAE -a <learningFile>
  Generate new DAE samples from csv of incomplete samples
   DataML_DAE -g <csvlist>
   
## Variational AutoEncoder: DataML_VAE
  Train VAE:
   DataML_VAE -t <learningFile>
  Augment data from <learningFile> using VAE:
   DataML_VAE -a <learningFile>
  Generate new VAE samples from csv of incomplete samples
   DataML_VAE -g <csvlist>
   
## Kernel Density Estimator: DataML_KDE
  Fit KDE:
   DataML_KDE -t <learningFile>
  Augment data from <learningFile> using KDE:
   DataML_KDE -a <learningFile>
  Generate new KDE samples from csv of incomplete samples
   DataML_KDE -g <csvlist>
    
Formatting input file for training
===================================
The main idea behind the software is to train classification or regression models from raw data. So, suppose one has training files similar to this, where the first column is the a progressive index the second is the value of the quantity for a specific parameter:

```
1  123
2  140
3  180
4  150
...
```

Let's say this file correspond to label 1, and now one has a collection of files that will be used for training each with its own label, the input file will look like this:

```
0  1  2  3  4 ...
lab1  123 140  180  150  ...
lab2 ... ... ... ... ...
```
Essentially each line in the input file corresponds to a training file with its label. during training the model will learn (either through a simple deep MLP network using `DataML.py`, to extract features needed for prediction. 

Of course it is not expected that the user manually compiles the training file. For that,based on a CSV file with the raw data, [`MasterDatamaker.py`](https://github.com/feranick/DataML/tree/master/src/utilities/MasterDataMaker.py) is available in the [`Utilities`](https://github.com/feranick/DataML/tree/master/src/utilities) folder, that can be used to automatically create such files. Basically you can run from the folder where you have your spectra:

`python3 MasterDataMaker.py <paramFile> <pred column> `

Specific MasterDataMakers for specific applications may be available depending on the project. 

One can use the same to create a validation file, or you can use [other scripts](https://github.com/feranick/DataML/tree/master/src/utilities) also provided to split the training set into training+validation. That can be done randomly within SpectraKeras, but the split will be different every time you run it.

Once models are trained trained, prediction on individual files can be made using simply formatted ASCII files (like in the example above).

INI configuration examples for DAE
==================================

`keepSeedLabel` (DAE and VAE, default `False`): each generated row keeps the label the autoencoder reconstructs from its features. Set it to `True` to give each generated row instead the exact label of the real sample it was cloned from (generated rows then carry only measured label values). Recommended with `normalizeLabel = False`, where labels are reconstructed in raw units and can be unreliable (e.g. a `sigmoid` output cannot exceed 1). Older `ini` files without it behave as `False`.

## Under-complete DAE (><)
```
[Parameters]
saveAsTxt = True
deepAutoencoder = True
reinforce = False
shuffle = True
linear_net = False
net_arch = [20, 16, 12]
encoded_dim = 8
batch_size = 16
epochs = 200
validation_split = 0.1
regL1 = 0
dropout = 0
l_rate = 0.001
l_rdecay = 0.9
activation = linear
lossMetric = mean_squared_error
typeNoise = Random
fitPolyDegree = 3
numColSwaps = 10
min_loss_dae = 0.02
numAdditions = 20
numAddedNoisyDataBlocks = 20
percNoiseDistrMax = 0.1
postGenerationNoise = True
postGenerationNoiseMax = 0.075
excludeZeroFeatures = False
excludeZeroLabels = True
removeSpurious = True
normalize = True
normalizeLabel = True
keepSeedLabel = False
plotAugmData = True
stopAtBest = False
saveBestModel = True
metricBestModel = val_mae
```
## Over-complete DAE (<>)
```
[Parameters]
saveAsTxt = True
deepAutoencoder = True
reinforce = False
shuffle = True
linear_net = False
net_arch = [3, 4, 6]
encoded_dim = 8
batch_size = 16
epochs = 200
validation_split = 0.1
regL1 = 0.0001
dropout = 0.2
l_rate = 0.001
l_rdecay = 0.9
activation = sigmoid
lossMetric = mean_squared_error
typeNoise = Random
fitPolyDegree = 3
numColSwaps = 10
min_loss_dae = 0.02
numAdditions = 20
numAddedNoisyDataBlocks = 20
percNoiseDistrMax = 0.1
postGenerationNoise = True
postGenerationNoiseMax = 0.075
excludeZeroFeatures = False
excludeZeroLabels = True
removeSpurious = True
normalize = True
normalizeLabel = True
keepSeedLabel = False
plotAugmData = True
stopAtBest = False
saveBestModel = True
metricBestModel = val_mae
```
## Variational Autoencoder (VAE)
```
[Parameters]
saveAsTxt = True
deepAutoencoder = True
reinforce = True
shuffle = True
linear_net = False
net_arch = [20, 16, 12]
encoded_dim = 8
batch_size = 16
epochs = 200
validation_split = 0.1
regL1 = 0
dropout = 0
l_rate = 0.001
l_rdecay = 0.9
activation = linear
lossMetric = mean_squared_error
innerActivation = elu
typeNoise = Random
fitPolyDegree = 3
numColSwaps = 10
min_loss_vae = 0.05
numAdditions = 1
numAddedNoisyDataBlocks = 20
percNoiseDistrMax = 0.075
postGenerationNoise = True
postGenerationNoiseMax = 0.075
excludeZeroFeatures = False
excludeZeroLabels = True
removeSpurious = True
normalize = True
normalizeLabel = True
keepSeedLabel = False
discreteThreshold = 5
plotAugmData = False
stopAtBest = False
saveBestModel = False
metricBestModel = val_loss
```
## Kernel Density Estimation (KDE))
```
[Parameters]
saveAsTxt = True
shuffle = True
kde_bandwidth = 0.05
kde_kernel = gaussian
numAddedDataBlocks = 50
fitPolyDegree = 3
excludeZeroFeatures = False
excludeZeroLabels = True
removeSpurious = True
discreteThreshold = 5
plotAugmData = True
```

Web Versions
========================
More details soon. 


Known Issues
========================
TabPFN support is highly experimental and largely untested. When installing DataML, TabPFN will NOT be installed, as that will need to be done manually following the directions here:

https://docs.priorlabs.ai/overview
