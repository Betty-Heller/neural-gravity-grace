#!/usr/bin/env python3

### Global variables and settings of the signal separation pipeline (used by main_local.py/main_cluster.py, the scripts in pipeline/ and the functions in functions/)

### Packages import:

import numpy as np

### Global variables that will be filled during runtime (by main_local.py/main_cluster.py and the pipeline scripts):

model_id = None # ID of the model (time stamp of the run)
model_folder = None # folder where all outputs of the run are written to
SH_folder = None # folder with the simulated SH coefficient files (ESA ESM 3 components and noise)
real_folder = None # folder with the real GRACE/GRACE-FO SH coefficient files
dim = None # number of rows and columns of the samples

### Global parameters/constants:

R = 6378137  # reference radius in m (as in the ESA ESM files)
rho_ave = 5517  # average density of the Earth in kg/m^3
rho_w = 1000  # density of water in kg/m^3

### Parameters to be chosen:

deltat = 30 * 24  # temporal resolution of the data in hours (part of the data folder names, e.g. 720h_...; must match deltat in the preprocessing scripts)

Nmax_orig = 180  # maximum d/o of the SH coefficient files
Nmax_flt = 0  # maximum d/o for Gaussian filtering of the training data (defining the spatial resolution) - if set to 0, no Gaussian filtering is applied

components = ['B','H','I','G_30d_MC_corr']  # list of components to be separated (names of the component folders in SH_folder; the order defines the order of the output channels)
suffixed_components = {'G_30d_MC_corr': 1} # components with several realizations per year (yearly folders <year>_1, <year>_2, ...) and the number of realizations to be used ("manual data augmentation"; must not be larger than num_realizations in preprocess_noise_data.py)

latlont_string = '_168h_shifted_yearly_mean_subtracted'  # extension of the data folder names in SH_folder (folder name = str(deltat) + 'h' + latlont_string, e.g. 720h_168h_shifted_yearly_mean_subtracted)
extent = 'global'  # specify if working on a global or a regional lat-lon grid: 'global' or 'regional'

lat_interval_regional = [45, 85] # latitude interval in degrees (only used if extent = 'regional')
lon_interval_regional = [220, 300] # longitude interval in degrees (only used if extent = 'regional')

filter_size = 4  # height & width of filters in convolutional layers
num_filters_min = 64  # number of filters in the first convolutional layer (determines number of feature maps produced from the input layer's data -> should be a power of 2)
num_filters_max = 512  # maximum number of filters reached after several layers in which the number of filters is doubled

bs = 1  # batch size in the training process
lr = 5e-5  # learning rate in the training process
beta_1 = 0.9  # beta_1 parameter of the Adam optimizer algorithm, controlling amount of momentum (0.9 is default)
beta_2 = 0.999  # beta_2 parameter of the Adam optimizer algorithm, controlling the amount of dampening of large gradients (0.999 is default)
num_epochs = 100  # maximum number of training epochs
seed = 42  # random seed (initial network weights, dropout, data augmentation, selection and shuffling of the training samples, random samples) -> same seed gives reproducible results (on the same hardware and software versions)
min_number_epochs = 10  # minimum number of training epochs before the early stopping criterion is tested


unit = 'EWH'  # physical units to work with (only EWH = equivalent water height implemented)

first_year = 2007 # first year of training dataset
last_year = 2018 # last (included) year of training dataset
validation_year = '2019'  # year for validation (used in early stopping criterion)
test_year = '2020'  # year for testing the trained model on simulated data

sampling = 'lat_lon'  # sampling strategy defining meaning of two image axes: 'lat_lon', 'lat_t' or 't_lon'
delta_lon = 30. # longitude interval in degrees padded on each side of the 0...360 degree longitude axis

random_samples = 'no'  # switch on ('yes') or off ('no') usage of random linear combinations of the samples as samples

loss_type = 'relative_MSE'  # normalization type of the component and sum loss terms: 'absolute_MSE', 'relative_MSE' or 'signal_weighted_MSE'

num_inp_channels = 1 # number of subsequent samples to be used as input (current sample and num_inp_channels - 1 previous samples)

# weights of the loss terms (lists with one entry per component in components, except for weight_sum):
weights_comp = [1.,1.,1.,1e-3]  # weights of component loss terms
weight_sum = [0.]  # weight of sum loss term
weights_slope_value = [0.,0.,0.,0.]  # weights of loss terms constraining the slope of the data along the time direction (for each component individually)
weights_linear_shape = [0.,0.,0.,0.]  # weights of loss terms constraining the linear shape of the data along the time direction (for each component individually)
weights_amp_loss = [0.,0.,0.,0.] # weights of amplitude loss terms !! must be float

# variables regarding data augmentation (one entry per component in components; can switch them off by using zero values for all components):
augm_lr_flip = [0,0,0,0]  # switch if left-right-flip should be randomly performed, e.g., 1
augm_td_flip = [0,0,0,0]  # switch if top-down-flip should be randomly performed, e.g., 1
augm_add_value = [0,0,0,0]  # value to be added randomly, e.g., 0.005 (=> value between -0.005 and 0.005 will be added)
augm_change_sign = [0,0,0,0]  # switch if sign should be randomly changed, e.g., 1
augm_change_var_min = [0,0,0,0]  # random change of variation of signal about its mean -> minimum value to be used, e.g., 0.5
augm_change_var_max = [0,0,0,0]  # random change of variation of signal about its mean -> maximum value to be used, e.g., 2. (a value of 0 switches off this data augmentation method)

norm_factor_input = 1. # multiplicative normalization factor to be applied to the input data
norm_factor_target = np.array([1.,1.,1.,1.]) # multiplicative normalization factors to be applied to the target component data (one entry per component)

# variables regarding testing on real GRACE data:
dataset_real = 'COSTG_RL02_GRAVIS_L2B_noATMmass' # name of the real GRACE/GRACE-FO data set for testing (folder name in the data folder, created by preprocess_real_data.py)
AOD_string = '' # extension of the real data folder name after str(deltat) + 'h' (empty for the data created by preprocess_real_data.py)
latlont_string_real = '_yearly_mean_subtracted' # extension of the real data folder names (folder name = str(deltat) + 'h' + AOD_string + latlont_string_real, e.g. 720h_yearly_mean_subtracted)
years_real = [2002,2025] # first and last (included) year of the real data to be used for testing
Nmax_real = 90 # maximum d/o of the real GRACE/GRACE-FO data

### Derived parameters:

# check that the per-component lists have one entry per component:
for name in ['weights_comp', 'weights_slope_value', 'weights_linear_shape', 'weights_amp_loss', 'augm_lr_flip', 'augm_td_flip', 'augm_add_value',
             'augm_change_sign', 'augm_change_var_min', 'augm_change_var_max', 'norm_factor_target']:
    if len(globals()[name]) != len(components):
        raise ValueError('variables.py: ' + name + ' has ' + str(len(globals()[name])) + ' entries, but components has ' + str(len(components)) + ' entries.')

# normalize the weights for the component and sum loss terms (to avoid a scaling of the learning rate with the number of components/ resulting loss amplitude)
norm_factor = sum(weights_comp + weight_sum)
weights_comp = np.array(weights_comp) / norm_factor
weights_comp = np.float32(weights_comp)
weight_sum = np.array(weight_sum) / norm_factor
weight_sum = np.float32(weight_sum)

# training years:
array_years = np.arange(first_year, last_year + 1)
train_years = []
for year in array_years:
    train_years.append(str(year))

# number of components to be separated => defines the number of filters in the last layer (=> number of channels in the output layer)
num_comp = len(components)
