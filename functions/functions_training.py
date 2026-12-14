#!/usr/bin/env python3

### functions related to the neural network architecture and training ###

# python package imports:
import tensorflow as tf
import numpy as np
import h5py
import random
import time
import nexusformat.nexus as nx
#import wandb
from collections import defaultdict

# import functions:
import functions.functions_helper as fhlp

# import global variables:
import variables as v

#####

# function that extracts input and target arrays of the test data year from input_target_pairs-hdf5 file
# and computes predicted and true data, and saves them to hdf5 files in the model folder

# inputs:
# file_datasets: e.g. model_folder + 'train_test_data/AO_H_S_EWH_in_m_168h_do100_lat_t.hdf5'
# year: e.g. '2002_1'
# model: e.g. generator (trained U-Net model)

# creates:
# hdf5 file in folder data_dir, e.g. Pred_true_signal_EWH_in_m_24h_do100.hdf5 (with internal file structure year -> component -> pred_array, true_array)
# (current file name: <model_id>_model_predictions.hdf5, with internal structure year -> pred_array, true_array (samp-row-col-comp arrays) and the group 'spatial_grid')

def true_pred_arrays(file_datasets, year, model, data_dir,zero_idx=None):
    # extract numt from file_datasets
    with h5py.File(file_datasets, "r") as f:
        group_year = f[year]
        num_samples = group_year['input'][:, :, :].shape[0]  # is equal to dim if v.random_samples = 'no'
        numt = group_year.attrs['numt']
        DOY_axis = group_year.attrs['DOY_axis'][:]

    # collect samples of year "year" in samp - row - col - comp arrays:
    pred_array = np.full((num_samples, v.dim, v.dim, v.num_comp), np.nan)
    true_array = np.full((num_samples, v.dim, v.dim, v.num_comp), np.nan)

    first_valid_idx = v.num_inp_channels - 1

    for idx in range(first_valid_idx,num_samples):  # loop over samples

        # extract sample from hdf5 file:
        input, target = sample_from_h5py(file_datasets, [year,idx])  # input is tensor of shape (1,dim,dim,v.num_inp_channels), target is tensor of shape (1,dim,dim,numcomp)

        # compute model output for sample_input (training=False: dropout is switched off, i.e. the prediction is deterministic):
        prediction = model(input, training=False)  # prediction is tensor of shape (1,dim,dim,numcomp)
        del input

        ### PREDICTION (pred_array is samp-row-col-comp array):
        pred_array[idx, :, :, :] = prediction[0].numpy()  # predicted image (of shape dim x dim x num_comp)
        del prediction

        ### TARGET (true_array is samp-row-col-comp array):
        true_array[idx, :, :, :] = target[0].numpy()  # target (true) image (of shape dim x dim x num_comp)
        del target

    # if the training/testing samples are random linear combinations of the actual samples, need to retrieve back the actual samples:
    if v.random_samples == 'yes':
        # read in G_inv:
        with h5py.File(file_datasets, "r") as f:
            group = f['inverse_of_random_weights_matrix']
            G_inv = group['G_inv'][:, :]

        # convert psi_row_col_comp arrays to samp_row_col_comp arrays:
        pred_array = np.tensordot(G_inv, pred_array, 1)  # dim x dim x dim x v.num_comp
        true_array = np.tensordot(G_inv, true_array, 1)  # dim x dim x dim x v.num_comp
        del G_inv

    # create hdf5 file where predicted signals and errors can be stored in:
    file_out = v.model_id + '_model_predictions.hdf5'

    if zero_idx is not None:
        file_out = v.model_id + '_model_predictions_' + str(zero_idx) + '.hdf5'

    with h5py.File(data_dir + file_out, "a") as f:  # "a" means: read/write file if exists, create otherwise
        group_year = f.create_group(year)  # create a group of name "year"
        group_year.create_dataset('pred_array', dtype=float, data=pred_array)
        group_year.create_dataset('true_array', dtype=float, data=true_array)
        group_year.attrs['dim'] = v.dim
        group_year.attrs['numt'] = numt  # number of original time steps in that year (before interpolation to dim steps)
        group_year.attrs['DOY_axis'] = DOY_axis  # time axis in DOY (giving the DOY of the middle/reference points of each time period)

    # copy the group "spatial_grid" to the data file, for later use:
    with h5py.File(file_datasets, 'r') as fs, h5py.File(data_dir + file_out, 'a') as fd:
        fs.copy('spatial_grid', fd)


    # write out structure of newly created hdf5 file:
    print('Done with writing model predictions for year ' + year + ' to hdf5 file!')

#####

# function for generating test samples (individual samples, no batches)

# difference to batch_data_from_h5py is that here, only one sample (not a batch of samples) is extracted, and no random jittering is applied!
# sample_idx should be e.g. ['1995_1',40] -> denoting one specific sample (not a list!)

def sample_from_h5py(filename, sample_idx):
    with h5py.File(filename, "r") as f:
        group_name = str(sample_idx[0])  # e.g. '1996_1' -> the group of the sample

        targets = get_previous_samples(f,group_name,int(sample_idx[1]),"target") # list of v.num_inp_channels entries, containing target arrays of shape (dim x dim x num_comp). Last entry is current sample, previous ones are previous ones.

        # Build multi-channel input
        inp_list = []

        for step_tar in targets:
            # Sum over components
            inp_step = np.sum(step_tar, axis=2) # (dim, dim) # sum up target components to get the input
            inp_step = inp_step[..., np.newaxis] # (dim, dim, 1)
            inp_list.append(inp_step)

        inp = np.concatenate(inp_list, axis=2) # (dim, dim, num_inp_channels)
        inp = inp * v.norm_factor_input

        # Current target (= last time step)
        tar = targets[-1]  # (dim, dim, num_comp)
        tar = tar * v.norm_factor_target

    # Add batch dimension
    inp = inp[np.newaxis, ...]  # (1, dim, dim, num_inp_channels)
    tar = tar[np.newaxis, ...]  # (1, dim, dim, num_comp)

    input_image = tf.convert_to_tensor(inp, dtype=tf.float32)
    target = tf.convert_to_tensor(tar, dtype=tf.float32)

    return input_image, target

#####

# function that calculates a RMS error of component predictions and sum predictions over 100 randomly chosen samples
# groups should be given as list of strings, e.g. groups = ['1995_2','1996_1'] -> specifies the pool of data from which the 100 samples are chosen

def RMS_error_random100(file_datasets, groups, model):
    num_samples_error = 100  # number of samples over which the error should be computed

    first_valid_idx = v.num_inp_channels - 1

    # (1) first of all, create an index list to be able to loop over random samples later:
    num_samples = []  # list; i-th entry gives the number of training samples in the i-th year

    with h5py.File(file_datasets, "r") as f:
        for group_key in groups:
            num_samples_year = f[group_key + '/input'].shape[0]
            num_valid_samples = num_samples_year - first_valid_idx
            num_samples.append(num_valid_samples)

    num_total = sum(num_samples)  # number of training samples in total (across all training years)

    if num_total == 0:
        raise ValueError("No valid samples available for RMS computation.")

    if num_total < num_samples_error:  # for cases where less than 100 samples are contained in the considered data (e.g. 1 year of 7-day solutions)
        num_samples_error = num_total

    idx_list = random.sample(range(num_total),num_samples_error)  # e.g. [486,572,303,248,539,...] -> of length num_samples_error

    group_column = []
    sample_column = []

    for idx in range(len(groups)):
        group_column.extend(np.repeat(np.array(groups[idx], dtype=object), num_samples[idx]))  # e.g. ['1995_1', '1995_1', ...,'1995_2','1995_2',...] -> of length num_total
        sample_column.extend(np.arange(first_valid_idx,first_valid_idx + num_samples[idx]))  # e.g. [0,1,2,3,4,...,0,1,2,3,4,...] -> of length num_total


    tmp = np.column_stack((group_column,
                           sample_column))  # e.g. [[1995,0],[1995,1],[1995,2],... , [1996,0],[1996,1],[1996,2],...] -> of shape num_total x 2
    random_sample_list = tmp[idx_list,
                         :]  # e.g. [[1996,122],[1996,208],[1995,303],[1995,248],...] -> of shape num_samples_error x 2

    # (2) then, actually read in the random samples, compute predicted data and compute errors:
    RMS_comp_list = np.zeros([num_samples_error, v.num_comp])
    RMS_sum_list = np.zeros([num_samples_error])

    for sample in range(num_samples_error):
        input_image, target = sample_from_h5py(file_datasets, random_sample_list[sample])

        prediction = model(input_image, training=False) # training=False: dropout is switched off (deterministic prediction)

        # apply inverse normalization factors, to have the computed RMS errors correctly scaled again
        norm_factor_target_tf = tf.convert_to_tensor(v.norm_factor_target, dtype=target.dtype)
        target = target / norm_factor_target_tf
        prediction = prediction / norm_factor_target_tf
        norm_factor_input_tf = tf.convert_to_tensor(v.norm_factor_input, dtype=input_image.dtype)
        input_image = input_image / norm_factor_input_tf

        # RMS error for each component individually (square root of L2 loss), mean is formed across all samples of the batch (here: 1 sample forms the batch), across image height + width
        RMS_comp = tf.math.sqrt(
            tf.reduce_mean(tf.square(tf.abs(target - prediction)), axis=(0, 1, 2)))  # num_comp values

        # RMS error for sum of components:
        gen_sum = tf.math.reduce_sum(prediction, axis=3,keepdims=True)  # sum of predicted components, of shape 1 x dim x dim x 1
        current_input = input_image[..., -1:]  # shape (1, dim, dim, 1)
        RMS_sum = tf.math.sqrt(tf.reduce_mean(tf.square(tf.abs(gen_sum - current_input))))  # 1 value

        # collect error values of 100 samples in arrays:
        RMS_comp_list[sample, :] = RMS_comp.numpy()  # convert to a numpy array (vector of length num_comp)
        RMS_sum_list[sample] = RMS_sum.numpy()

    # build rms values over all 100 samples:
    RMS_comp_random100 = fhlp.rms(RMS_comp_list, axis=0)
    RMS_sum_random100 = fhlp.rms(RMS_sum_list)

    return RMS_comp_random100, RMS_sum_random100  # are in the same units as the data

#####

# define downsampler (needed to build the encoder part of the U-Net)

#   normalization layers: instance normalization (GroupNormalization with groups=-1, i.e. one group per channel: normalization of each channel over the image height and width of each sample).
#   For batch size 1, this is identical to batch normalization in training mode (as used in sigsep_2D), but it behaves the same during training and prediction,
#   such that the model can be called with training=False for prediction (which only switches off the dropout layers).

def downsample(filters, size,
               apply_norm=True):  # filters = dimensionality of the output space, size = height and width of the 2D convolution window, apply_norm = switch for the normalization layer
    initializer = tf.random_normal_initializer(0.,
                                               0.02)  # random values with normal distribution (mean=0, stddev. = 0.02)

    result = tf.keras.Sequential()  # groups a linear stack of layers into a tf.keras.Model.
    result.add(
        tf.keras.layers.Conv2D(filters, size, strides=2, padding='same',
                               kernel_initializer=initializer,
                               use_bias=False))  # add a 2D convolution layer (e.g. spatial convolution over images)

    if apply_norm:
        result.add(tf.keras.layers.GroupNormalization(groups=-1))  # instance normalization

    result.add(tf.keras.layers.LeakyReLU())

    return result

#####

# define upsampler (needed to build the decoder part of the U-Net)

def upsample(filters, size, apply_dropout=False):
    initializer = tf.random_normal_initializer(0., 0.02)

    result = tf.keras.Sequential()
    result.add(
        tf.keras.layers.Conv2DTranspose(filters, size, strides=2,
                                        padding='same',
                                        kernel_initializer=initializer,
                                        use_bias=False))

    result.add(tf.keras.layers.GroupNormalization(groups=-1))  # instance normalization

    if apply_dropout:
        result.add(tf.keras.layers.Dropout(0.5))  # only active during training (model called with training=True)

    result.add(tf.keras.layers.ReLU())

    return result

#####

# build multi-channel U-Net architecture:

def Generator():

    # number of filters: num_filters_min -> 2*num_filters_min -> 4*num_filters_min -> ... -> num_filters_max -> num_filters_max -> num_filters_max etc., until the image has dimensions of 1 x 1

    num_filters_list = []  # list collecting the number of filters applied in the subsequent layers

    num_filters_layer = v.num_filters_min  # number of filters in the first layer is num_filters_min
    dim_layer = v.dim  # height=width dimension of the image in the first layer is dim

    num_filters_list.append(num_filters_layer)
    dim_layer = dim_layer / 2  # each convolutional layer leads to a halving of the image height and width (because 4x4 filters with stride 2 are applied)

    while num_filters_layer < v.num_filters_max:
        num_filters_layer = num_filters_layer * 2  # number of filters is increased by factor of 2 in subsequent layers, until a value of num_filters_max is reached
        num_filters_list.append(num_filters_layer)
        dim_layer = dim_layer / 2

    while dim_layer > 1:
        num_filters_list.append(
            num_filters_layer)  # convolutional layers with num_filters_max filters are added until the image has height=width=1
        dim_layer = dim_layer / 2


    # create list down_stack of downsampling operations that are used in the encoder part of the U-Net:

    down_stack = []

    # no normalization in the first layer, and none in the last layer (bottleneck of 1 x 1 pixels: normalizing a single value per channel would always give zero, i.e. no information would pass the bottleneck):
    down_stack.append(downsample(num_filters_list[0], v.filter_size, apply_norm=False))

    for num_fil in num_filters_list[1:-1]:
        down_stack.append(downsample(num_fil, v.filter_size))

    if len(num_filters_list) > 1:
        down_stack.append(downsample(num_filters_list[-1], v.filter_size, apply_norm=False))


    # create list up_stack of upsampling operations that are used in the decoder part of the U-Net:

    num_filters_list.reverse()
    num_filters_list = num_filters_list[1:]

    up_stack = []

    up_stack.append(upsample(num_filters_list[0], v.filter_size, apply_dropout=True))
    up_stack.append(upsample(num_filters_list[1], v.filter_size, apply_dropout=True))
    up_stack.append(upsample(num_filters_list[2], v.filter_size, apply_dropout=True))

    for num_fil in num_filters_list[3:]:
        up_stack.append(upsample(num_fil, v.filter_size))


    # 1. Input layer:
    inputs = tf.keras.layers.Input(
        shape=[v.dim, v.dim, v.num_inp_channels])  # "shape" gives shape of expected input (not including the batch size!)
    x = inputs

    # 2. Downsampling through the model
    skips = []
    for down in down_stack:
        x = down(x)  # apply downsampling steps to the inputs one after the other
        skips.append(x)  # save the intermediate results to the list "skips"

    skips = reversed(skips[
                     :-1])  # last entry of skips is skipped as this is the "bottom" of the U-Net => No skip connection here
    # order of the intermediate results is reversed as later they are copied in reverse order to the upsampling layers

    # 3. Upsampling and establishing the skip connections
    for up, skip in zip(up_stack, skips):
        x = up(x)  # apply upsampling steps one after the other
        x = tf.keras.layers.Concatenate()([x,
                                           skip])  # up-sampled (new) entries x are combined with intermediate results from the downsampling layers

    # 4. Last layer (no skip connection here; number of filters = number of output channels = num_comp)
    initializer = tf.random_normal_initializer(0., 0.02)
    last = tf.keras.layers.Conv2DTranspose(v.num_comp, v.filter_size,
                                           strides=2,
                                           padding='same',
                                           kernel_initializer=initializer,
                                           activation='tanh')  # (bs, dim, dim, num_comp) -> tanh: output values are limited to [-1, 1] (in m EWH times v.norm_factor_target)
    x = last(x)  # intermediate results x go through the very last convolutional layer

    return tf.keras.Model(inputs=inputs, outputs=x)  # for the generator, model input and output are images

#####

# loss function:
# (returns: L2_loss_comp (normalized MSE per component), component_loss (weighted sum of L2_loss_comp), sum_loss, total_loss, slope_value_loss, linear_shape_loss, amp_error;
#  the slope value and linear shape loss terms are only computed for components with a non-zero weight in v.weights_slope_value)
@tf.function()
def generator_loss(input, gen_output, target):
    ### 1. loss terms constraining gen_output to target (Mean Squared Error component losses):
    MSE_loss_comp_abs = fhlp.MS(gen_output - target, axis=(0, 1, 2))  # (v.num_comp,)

    if v.loss_type == 'absolute_MSE':
        normfactor = 1.0
    elif v.loss_type == 'relative_MSE':
        normfactor = fhlp.MS(target, axis=(0, 1, 2))  # (v.num_comp,)
    elif v.loss_type == 'signal_weighted_MSE':
        normfactor = fhlp.MA(target, axis=(0, 1, 2))  # (v.num_comp,)

    # set a lower limit for the normfactor, to prevent large outliers in the loss function (0.01 in units of the squared (or absolute) data values, i.e. m^2 EWH for relative_MSE)
    # normfactor_clip = tf.ones_like(normfactor, dtype=float) * 1e-6
    normfactor_clip = tf.ones_like(normfactor, dtype=float) * 0.01
    normfactor = tf.maximum(normfactor, normfactor_clip)

    L2_loss_comp = MSE_loss_comp_abs / normfactor  # (v.num_comp,)

    # now, additionally apply the relative weighting factor between the individual loss terms:
    weights_tensor = tf.constant(v.weights_comp)
    component_loss = tf.tensordot(L2_loss_comp, weights_tensor,1)  # weighted sum of L2 component losses, is a scalar

    ### 2. loss term constraining the sum of the gen_output channels to the input channels (L2 sum loss):
    gen_sum = tf.math.reduce_sum(gen_output, axis=3,keepdims=True)  # sum of predicted components, dimension: (bs,dim,dim)
    current_input = input[..., -1:]  # shape (bs, dim, dim, 1)
    MSE_loss_sum_abs = fhlp.MS(gen_sum - current_input)  # scalar

    if v.loss_type == 'absolute_MSE':
        normfactor = 1.
    elif v.loss_type == 'relative_MSE':
        normfactor = fhlp.MS(current_input)  # scalar
    elif v.loss_type == 'signal_weighted_MSE':
        normfactor = fhlp.MA(current_input)  # scalar

    # set a lower limit for the normfactor, to prevent large outliers in the loss function (0.01 in units of the squared (or absolute) data values, i.e. m^2 EWH for relative_MSE)
    # normfactor_clip = tf.ones_like(normfactor, dtype=float) * 1e-6
    normfactor_clip = tf.ones_like(normfactor, dtype=float) * 0.01
    normfactor = tf.maximum(normfactor, normfactor_clip)

    sum_loss = v.weight_sum * MSE_loss_sum_abs / normfactor  # scalar

    ### 3. loss terms constraining the linearity (linear shape loss) and slope (slope value loss) of selected gen_output channels along the time axis:
    slope_value_loss = 0.
    linear_shape_loss = 0.

    for comp in range(v.num_comp):
        if v.weights_slope_value[comp] != 0.:  # only compute this kind of loss for selected components

            # check which of the two sampling axes is time
            if v.sampling[0] == 't':
                t_axis = 1
            elif v.sampling[-1] == 't':
                t_axis = 2

            pred = gen_output[:, :, :, comp]  # (bs,dim,dim)
            tar = target[:, :, :, comp]  # (bs,dim,dim)

            slope_pred_along_t = tf.experimental.numpy.diff(pred, axis=t_axis)  # (bs,dim-1,dim) or (bs,dim,dim-1)
            mean_pred_slope = tf.reduce_mean(slope_pred_along_t, axis=t_axis)  # (bs,dim)

            slope_tar_along_t = tf.experimental.numpy.diff(tar, axis=t_axis)  # (bs,dim-1,dim) or (bs,dim,dim-1)
            mean_tar_slope = tf.reduce_mean(slope_tar_along_t, axis=t_axis)  # (bs,dim)

            # the predicted slope should be close to the true slope:
            slope_value_loss += v.weights_slope_value[comp] * fhlp.MS(mean_pred_slope - mean_tar_slope)  # scalar

            # the scatter of the predicted slopes about their mean should be small:
            if t_axis == 1:
                mean_pred_slope_expanded = tf.tile(tf.expand_dims(mean_pred_slope, axis=1),
                                                   [1, v.dim - 1, 1])  # (bs,dim-1,dim)
            elif t_axis == 2:
                mean_pred_slope_expanded = tf.tile(tf.expand_dims(mean_pred_slope, axis=2),
                                                   [1, 1, v.dim - 1])  # (bs,dim,dim-1)

            slope_deviation_along_t = slope_pred_along_t - mean_pred_slope_expanded  # (bs,dim-1,dim) or (bs,dim,dim-1)

            linear_shape_loss += v.weights_linear_shape[comp] * fhlp.MS(slope_deviation_along_t)  # scalar


    ### 4. loss term that constrains the amplitudes/energy to be correct:
    tar_amp = fhlp.MA(target, axis=(0, 1, 2))  # (v.num_comp,) # amplitude of target signals
    pred_amp = fhlp.MA(gen_output, axis=(0, 1, 2))  # (v.num_comp,) # amplitude of predicted signals

    amp_error = tf.math.square(pred_amp-tar_amp) # tf.math.square does component-wise squaring => (v.num_comp,)

    weights = tf.constant(v.weights_amp_loss)
    amp_loss = tf.tensordot(amp_error, weights,1)  # weighted sum of L2 component losses, is a scalar


    ### Total loss:
    total_loss = component_loss + sum_loss + slope_value_loss + linear_shape_loss + amp_loss

    return L2_loss_comp, component_loss, sum_loss, total_loss, slope_value_loss, linear_shape_loss, amp_error

#####

# helper function for function apply_jitter that handles the randomness of it (generates random parameters for data augmentation strategies)

def get_random_jitter_params():
    params_per_comp = {} # dictionary

    for comp in range(v.num_comp):
        params = {}

        # Method 2:
        if v.augm_lr_flip[comp] == 1:
            params["flip_lr"] = bool(tf.random.uniform(()) > 0.5)
        else:
            params["flip_lr"] = False

        # Method 3:
        if v.augm_td_flip[comp] == 1:
            params["flip_td"] = bool(tf.random.uniform(()) > 0.5)
        else:
            params["flip_td"] = False

        # Method 4:
        if v.augm_add_value[comp] != 0:
            params["add_value"] = tf.random.uniform(shape=(), minval=-1.0 * v.augm_add_value[comp], maxval=v.augm_add_value[comp])  # random number which is to be added
        else:
            params["add_value"] = None

        # Method 5:
        if v.augm_change_sign[comp] == 1:
            params["change_sign"] = bool(tf.random.uniform(()) > 0.5)
        else:
            params["change_sign"] = False

        # Method 6:
        if v.augm_change_var_max[comp] != 0:
            params["new_contrast"] = tf.random.uniform(shape=(), minval=v.augm_change_var_min[comp], maxval=v.augm_change_var_max[comp]) # scaling factor between v.augm_change_var_min[comp] and v.augm_change_var_max[comp]
        else:
            params["new_contrast"] = None

        params_per_comp[comp] = params

    return params_per_comp

#####

# function needed to apply some noise to the training data before training (==> data augmentation)

def apply_jitter(target_comp,params):  # target is dim x dim x 1 tensor (single sample (not batch), single component)

    ### Method 2: randomly do a left-right flip: ###
    if params["flip_lr"]:
        target_comp = tf.image.flip_left_right(target_comp)

    ### Method 3: randomly do a top-down flip: ###
    if params["flip_td"]:
        target_comp = tf.image.flip_up_down(target_comp)

    ### Method 4: adjust brightness (add a value delta to all pixel values) (example: v.augm_add_value[comp] = 0.005): ###
    if params["add_value"] is not None:
        target_comp = target_comp + params["add_value"]

    ### Method 5: randomly change sign of the signal's variations about its mean value: ###
    if params["change_sign"]:
        target_comp = target_comp * (-1.0)

    ### Method 6: adjust contrast (change the variance of the signal about its mean value) (example: augm_change_var_min=0.5, augm_change_var_max=2.): ###
    # (contrast of the data before the contrast adjustment is "1",
    # afterwards contrast is between v.augm_change_var_min (=weaker signals) and v.augm_change_var_max (=stronger signals)
    if params["new_contrast"] is not None:
        target_comp = tf.image.adjust_contrast(target_comp, params["new_contrast"])  # (x - mean) * contrast_factor + mean

    return target_comp

#####

# function specifying the update of parameters in one training step

# input_image and target need to be tf-tensors of shape (bs,dim,dim,1) and (bs,dim,dim,num_comp)
@tf.function
def train_step(generator,generator_optimizer,input_image, target):
    with tf.GradientTape() as gen_tape:  # meaning: gen_tape=tf.GradientTape()

        # compute output of current version of generator:
        gen_output = generator(input_image, training=True)

        # compute losses (outputs are tf tensors => can convert them to arrays using .numpy())
        L2_loss_comp, L2_loss, sum_loss, total_loss, slope_value_loss, linear_shape_loss, amp_error = generator_loss(
            input_image, gen_output, target)  # loss are averaged values over complete batch

        # compute the gradients
        generator_gradients = gen_tape.gradient(total_loss, generator.trainable_variables)

        # update generator and discriminator:
        generator_optimizer.apply_gradients(zip(generator_gradients,
                                                generator.trainable_variables))

    return L2_loss_comp, L2_loss, sum_loss, total_loss, slope_value_loss, linear_shape_loss, amp_error

#####

# function computing the loss terms on one sample of the validation dataset
@tf.function
def val_loss(generator,input_image, target):
    # compute output of current version of generator (training=False: dropout is switched off, i.e. the validation loss is deterministic):
    gen_output = generator(input_image, training=False)

    # compute losses (outputs are tf tensors => can convert them to arrays using .numpy())
    L2_loss_comp, L2_loss, sum_loss, total_loss, slope_value_loss, linear_shape_loss, amp_error = generator_loss(input_image,
                                                                                                      gen_output,
                                                                                                      target)  # loss are averaged values over complete batch

    return L2_loss_comp, L2_loss, sum_loss, total_loss, slope_value_loss, linear_shape_loss

#####

# function specifying the training loop

# train_years = list of strings, e.g. ['1995', '1996']
# validation_year = string, e.g. '2005'
# test_year = string, e.g. '2006'
# num_epochs = how many iterations are done over the complete training dataset
# (fixed settings below: 32 validation samples for early stopping, minimum relative improvement min_delta_rel = 1 %, early stopping after 15 epochs without improvement
#  (counted from epoch v.min_number_epochs on), reduction of the learning rate by a factor of 0.75 after 5 epochs without improvement (down to 1e-6);
#  in each epoch, one random group (noise realization) per training year is used)

def fit(generator,generator_optimizer,file_datasets,log_dir,manager):

    # start timer:
    start_global = time.time()

    # initialize variables used for early-stopping condition:
    val_loss_best_model = 100000  # initialize quality measure defining "best model"
    counter = 0  # initialize counter for number of epochs for which training is continued in case of no improvement
    counter_LRsched = 0 # initialize counter for LR scheduler patience
    n_val_samples = 32 # number of validation samples used for early stopping
    random.seed(v.seed) # set a random seed for reproducibility (selection of validation samples, training groups and shuffling of the training samples)
    min_delta_rel = 0.01 # minimum relative improvement of the validation loss per epoch (1 %) that counts as improvement for early stopping and the LR scheduler

    # determine indices of validation samples:
    validation_group = v.validation_year + '_1'

    with h5py.File(file_datasets, "r") as f:
        group_year = f[validation_group]
        num_samples = group_year['input'][:, :, :].shape[0] # number of samples in validation dataset

    # Earliest index that has enough previous samples within the same year
    first_valid_idx = v.num_inp_channels - 1

    if num_samples - first_valid_idx < n_val_samples:
        raise ValueError("Not enough valid validation samples.")

    # Random but fixed validation indices (all have complete history)
    val_indices = random.sample(range(first_valid_idx, num_samples),n_val_samples) # choose random but fixed indices

    val_inputs = []
    val_targets = []
    for idx in val_indices:
        inp, tgt = sample_from_h5py(file_datasets, [validation_group, idx]) # preload validation samples
        val_inputs.append(inp)
        val_targets.append(tgt)


    # loop over epochs (1 epoch means that each of the samples in the training dataset is used once)
    for epoch in np.arange(v.num_epochs):

        start = time.time()  # start/reset the timer

        print(f"Epoch: {epoch}")

        ## Shuffle the training data samples and sort them to batches (without actually reading in the data): ##

        # 1. collect all group names belonging to the training years to a directory:
        year_groups = defaultdict(list) # year_groups is an empty directory

        with h5py.File(file_datasets, "r") as f:
            for group_key in f.keys():
                base_year = group_key.split('_')[0]
                if base_year in v.train_years:
                    year_groups[base_year].append(group_key) # year_groups is a directory like this: {'2000': ['2000_1','2000_2,...], '2001': ['2001_1','2001_2',...]}

        # 2. Select exactly one random explicit group per base year for this epoch
        train_groups_mapped = []
        num_samples = []  # list; i-th entry gives the number of training samples in the selected group combination

        with h5py.File(file_datasets, "r") as f:
            for base_year in v.train_years: # for each training year, select one particular group
                if base_year in year_groups:
                    selected_group = random.choice(year_groups[base_year]) # Randomly pick one group combination for this year (e.g., '2002_2')
                    train_groups_mapped.append(selected_group) # e.g., ['2000_3','2001_1','2002_3',...]

                    num_samples_year = f[selected_group + '/input'].shape[0]
                    num_valid_samples = num_samples_year - first_valid_idx # number of samples in that year when taking into account requirement for "previous samples" if v.num_inp_channels > 1
                    num_samples.append(num_valid_samples)

        num_total = sum(num_samples)  # number of training samples in total (across all selected training groups)


        num_batches = int(num_total / v.bs)  # number of batches (across all training groups)
        
        idx_list = random.sample(range(num_total),num_total)  # e.g. [486,572,303,248,539,...] -> of length num_total (random indices for full training dataset, can span several years)


        group_column = []
        sample_column = []

        for idx in range(len(train_groups_mapped)):
            # Explicitly force 'object' data type to cleanly preserve varying-length string combinations
            group_column.extend(np.repeat(np.array(train_groups_mapped[idx], dtype=object), num_samples[idx]))  # e.g. ['1995_1', '1995_1',...'1995_2','1995_2',...] -> of length num_total
            sample_column.extend(np.arange(first_valid_idx,first_valid_idx + num_samples[idx]))  # e.g. [4,5,6,...,4,5,6,...] if first_valid_idx = 4 -> of length num_total

        tmp = np.column_stack((group_column,sample_column))  # e.g. [['1995_1', 0], ['1995_1', 1],...,['1995_2',0],['1995_2',1]] -> of shape num_total x 2
        random_sample_list = tmp[idx_list,:]  # e.g. [['1996_2', 122], ['1996_1', 208],['1995_4', 303],...] -> of shape num_total x 2

        sample_batches = random_sample_list[:num_batches * v.bs, :].reshape(
            (num_batches, v.bs, 2))  # e.g. [[['1996_2', 122]], ...]
        # -> index 0 = batch index, index 1 = sample in batch, index 2 = dataset/group string and index within dataset/group
        # -> of shape num_batches x bs x 2

        sample_batches_list = list(sample_batches)

        # if number of training data samples is not divisible by the batch size, append a smaller batch of the remaining data at the end:
        if num_total % v.bs != 0:
            sample_batches_list.append(random_sample_list[num_batches * v.bs:, :])
            num_batches += 1

        ## Learning: ##
        # loop over batches (span the complete training dataset)
        for i in range(num_batches):

            # create tf-tensors containing the i-th batch of data:
            input_image, target = batch_data_from_h5py(file_datasets, sample_batches_list[i])

            # give i-th batch of data to the train_step routine => model parameters are updated
            L2_loss_comp, L2_loss, sum_loss, total_loss, slope_value_loss, linear_shape_loss, amp_error = train_step(
                generator,generator_optimizer,input_image, target)  # gives back loss values averaged over complete batch

            # print a dot (.) every 10-th batch:
            if (i + 1) % 10 == 0:
                print('.', end='', flush=True)

        # RMS errors to measure predictive performance during training
        RMS_train_comp, RMS_train_sum = RMS_error_random100(file_datasets, train_groups_mapped, generator)
        RMS_val_comp, RMS_val_sum = RMS_error_random100(file_datasets, [v.validation_year + '_1'], generator)
        RMS_test_comp, RMS_test_sum = RMS_error_random100(file_datasets, [v.test_year + '_1'], generator)

        # write RMS errors on training and validation dataset to hdf5 file:
        with h5py.File(log_dir + v.model_id + '_training_logs.hdf5', "a") as f:
            f['RMS_train_comp'][:, epoch] = RMS_train_comp
            f['RMS_val_comp'][:, epoch] = RMS_val_comp
            f['RMS_test_comp'][:, epoch] = RMS_test_comp
            f['RMS_train_sum'][epoch] = RMS_train_sum
            f['RMS_val_sum'][epoch] = RMS_val_sum
            f['RMS_test_sum'][epoch] = RMS_test_sum

        # for overfitting monitoring/early stopping: compute mean loss over several samples from the validation dataset:

        val_losses_epoch = []

        for val_input, val_target in zip(val_inputs, val_targets):
            val_losses = val_loss(generator, val_input, val_target)
            val_losses_epoch.append(val_losses[3].numpy()) # extract total loss

        total_loss_val = np.mean(val_losses_epoch)

        with h5py.File(log_dir + v.model_id + '_training_logs.hdf5', "a") as f:
            f['total_loss_val'][epoch] = total_loss_val


        # detect if validation loss was decreasing w.r.t. the last best model
        new_best = total_loss_val < val_loss_best_model # any decrease -> save the model
        if total_loss_val < val_loss_best_model * (1 - min_delta_rel): # decrease by at least min_delta_rel -> counts as improvement (resets the counters)
            improvement = 'yes'
            print('improvement detected in epoch ' + str(epoch))
        else:
            improvement = 'no'
            print('no (significant) improvement in epoch ' + str(epoch))

        # save the current model if it is the best one so far
        if new_best:
            val_loss_best_model = total_loss_val
            print('currently best model: after ' + str(epoch) + ' epochs')
            manager.save()  # save current model to checkpoint
            epoch_best_model = epoch

        # early-stopping condition: stop training after 15 epochs of no improvement (earliest, after v.min_number_epochs)
        if epoch >= v.min_number_epochs:
            if improvement == 'yes':
                counter = 0  # reset counter of the early-stopping condition
            elif improvement == 'no':
                counter += 1
                if counter >= 15:  # if since 15 epochs there has not been any improvement w.r.t. to the last best model, stop the training
                    print('Early stopping!')
                    break

        # LR scheduler: decrease LR after 5 epochs of no improvement
        if improvement == 'yes':
            counter_LRsched = 0 # reset the counter of the LR scheduler
        elif improvement == 'no':
            counter_LRsched += 1
            if counter_LRsched >= 5 and (generator_optimizer.learning_rate.numpy() * 0.75) >= 1e-6:
                generator_optimizer.learning_rate.assign(generator_optimizer.learning_rate * 0.75) # if since 5 epochs there has not been any improvement w.r.t. to the last best model, reduce the LR using a factor of 0.75
                print('Epoch ' + str(epoch) + ': reduce the LR to ' + str(generator_optimizer.learning_rate.numpy()))
                counter_LRsched = 0 # reset the counter

        # loss values are saved after every epoch (i.e. the loss value of the last batch within the epoch is saved)
        with h5py.File(log_dir + v.model_id + '_training_logs.hdf5', "a") as f:
            f['L2_loss_comp'][:, epoch] = L2_loss_comp.numpy()
            f['L2_loss'][epoch] = L2_loss.numpy()
            f['sum_loss'][epoch] = sum_loss.numpy()
            f['total_loss'][epoch] = total_loss.numpy()
            f['slope_value_loss'][epoch] = slope_value_loss
            f['linear_shape_loss'][epoch] = linear_shape_loss
            f['amp_error'][:,epoch] = amp_error.numpy()

        # print the time needed for the epoch
        print(f'Time taken for 1 epoch: {time.time() - start:.2f} sec\n')

    # write number of training epochs for "best model":
    with h5py.File(log_dir + v.model_id + '_training_logs.hdf5', "a") as f:
        f.create_dataset('epoch_best_model', dtype=float, data=epoch_best_model)

    print(f'Total training time: {time.time() - start_global:.2f} sec\n')

#####

# helper function for batch_data_from_h5py, sample_from_h5py and input_sample_from_h5py
# reads current sample and the previous v.num_inp_channels-1 samples that can be used to create a multi-channel input
# returns None if any required sample does not exist
# (note: currently no None is returned; the indices must be valid, i.e. sample_idx >= v.num_inp_channels - 1)
# group_name, sample_idx: group_name of current sample (e.g., '1995_1') and index of current sample within the year (e.g., 10)
# dataset_name = 'input' or 'target'
# returns chronologically ordered list [t-(N-1), ..., t] where N = v.num_inp_channels.
# entries of list have shape (dim, dim) in case of 'input' and (dim, dim, num_comp) in case of 'target'

def get_previous_samples(f, group_name, sample_idx, dataset_name):

    data = f[group_name + '/' + dataset_name] # HDF5 dataset object => data can be accessed by slicing: data[:, :, :] or data[:, :, :, :]

    samples = []
    for idx in range(sample_idx - v.num_inp_channels + 1, sample_idx + 1):
        samples.append(data[idx]) # list of (dim,dim) entries (if 'input') or (dim,dim,num_comp) entries (if 'target')

    return samples # list of length "v.num_inp_channels". Last item is the one corresponding to the actual sample to be predicted

#####

# function to generate training data (=> with random jittering applied!) Not for testing!

# function that collects input-target image data of one batch in tf.tensors -> creates 1 batch of training data
# function is given (year,index)-pairs for all samples within the batch: e.g. sample_idc = [[1995,143],[1995,16],[1996,163],[1996,110]], if bs = 4
# (the first entries are the hdf5 group names, e.g. '1995_1'; the input is formed as the sum of the (augmented) target components, the stored 'input' dataset is not used)
# input_image and target are tf.tensors of shape (bs,dim,dim,v.num_inp_channels) and (bs,dim,dim,num_comp), data type float32 (contain data of 1 batch)

def batch_data_from_h5py(filename, sample_idc):
    bs_local = sample_idc.shape[0]  # local batch size, as the last batch of the epoch could be of smaller size than v.bs (if num_total % v.bs != 0)

    with h5py.File(filename, "r") as f:

        # lists to collect all the samples of the batch
        inp_samples = []
        tar_samples = []

        # collect the samples of the batch from the h5py file:
        for i in range(bs_local):  # loop over samples in the batch
            group_name = str(sample_idc[i, 0])  # e.g. '1996_1' -> the group name of the i-th sample in the batch
            #tar = f[group_name + '/target'][sample_idc[i, 1], :, :,:]  # sample_idc[i,1] is the index of the i-th sample in the batch within the year. tar is of shape dim x dim x num_comp

            # Step 1: collect all component data of current and previous sample indices and form the multi-channel (number of channels = v.num_inp_channels) input sample inp_augm:
            targets = get_previous_samples(f,group_name,int(sample_idc[i, 1]),"target") # list of v.num_inp_channels entries, containing target arrays of shape (dim x dim x num_comp). Last entry is current sample, previous ones are previous ones.


            inp_list = []

            params_per_comp = get_random_jitter_params()  # same data augmentation shall be applied to all consecutive samples

            for step_tar in targets: # loop through the entries of the list targets
                list_comp = [] # list that collects the (dim x dim) arrays of the individual components after augmentation

                # data augmentation (for each component separately):
                for comp in range(v.num_comp):
                    target_comp = step_tar[:, :, comp] # shape: (dim x dim)
                    target_comp = target_comp[..., tf.newaxis]
                    target_comp = apply_jitter(target_comp, params_per_comp[comp])
                    list_comp.append(target_comp) # augmented data (tensor of shape (dim x dim x None) is appended to list

                tar_augm_step = tf.concat(list_comp, axis=2) # transform list of (dim x dim x 1) tensors to one (dim x dim x num_comp) tensor again

                inp_step = tf.math.reduce_sum(tar_augm_step, axis=2) # sum of all component channels -> forms the (dim x dim) sum input
                inp_list.append(inp_step[..., tf.newaxis]) # collect the (dim x dim x None) inputs of the individual samples in a list

            # stack inputs
            inp_augm = tf.concat(inp_list, axis=2)  # transform list of tensors to one (dim x dim x num_inp_channels) tensor again

            # Step 2: Prepare the multi-channel (number of channels = num_comp) target tensor tar_augm
            # target is ONLY current time step (corresponding to last element of the multi-channel input)
            tar_current = targets[-1] # (dim x dim x num_comp) array

            list_comp = []
            for comp in range(v.num_comp):
                target_comp = tar_current[:, :, comp]
                target_comp = target_comp[..., tf.newaxis]
                target_comp = apply_jitter(target_comp, params_per_comp[comp])
                list_comp.append(target_comp) # list of length num_comp, each entry being a (dim x dim x None) tensor

            tar_augm = tf.concat(list_comp, axis=2) # transform list of tensors to one (dim x dim x num_comp) tensor again

            # Step 3: apply normalization factors to input and target
            norm_factor_target_tf = tf.convert_to_tensor(v.norm_factor_target, dtype=tar_augm.dtype)
            tar_augm = tar_augm * norm_factor_target_tf

            norm_factor_input_tf = tf.convert_to_tensor(v.norm_factor_input, dtype=inp_augm.dtype)
            inp_augm = inp_augm * norm_factor_input_tf

            inp_samples.append(inp_augm)  # list of (dim x dim x num_inp_channels) tensors. Length of list corresponds to number of samples within the batch
            tar_samples.append(tar_augm)  # list of (dim x dim x num_comp) tensors. Length of list corresponds to number of samples within the batch


    inp_samples = np.stack(inp_samples,axis=0)  # should be np array of shape (BS, dim, dim, num_inp_channels)
    tar_samples = np.stack(tar_samples, axis=0) # should be np array of shape (BS, dim, dim, num_comp)

    inp32 = np.float32(inp_samples)
    tar32 = np.float32(tar_samples)

    # extract (the) one batch from a batch dataset and give back a tensor of size (batchsize,dim,dim,1) (-> necessary as this format is needed by function train_step):
    actual_bs = len(inp_samples)

    dataset = tf.data.Dataset.from_tensor_slices(inp32)
    batch_dataset = dataset.batch(actual_bs)
    input_image = next(iter(batch_dataset.take(1)))

    dataset = tf.data.Dataset.from_tensor_slices(tar32)
    batch_dataset = dataset.batch(actual_bs)
    target = next(iter(batch_dataset.take(1)))

    return input_image, target




#####

# function for generating test samples from real GRACE data (individual samples, no batches)

# difference to sample_from_h5py is that here, only an input sample is extracted (real data does not have target sample)
# sample_idx should be e.g. [1995,40] -> denoting one specific sample (not a list!)
# (the year is given as string, e.g. ['1995',40]; here the stored 'input' dataset of the real data file is used)



def input_sample_from_h5py(filename, sample_idx):

    with h5py.File(filename, "r") as f:
        group_name = str(sample_idx[0])  # e.g. '1996' -> the year of the sample
        inputs = get_previous_samples(f,group_name,int(sample_idx[1]),"input") # list of subsequent (dim, dim) input samples (chronological order: [t-(N-1), ..., t] (last entry is corresponding to target data))

        # concatenate list of inputs to one array
        inp_list = []

        for inp_step in inputs:
            inp_step = inp_step[..., np.newaxis]  # (dim, dim) -> (dim, dim, 1)
            inp_list.append(inp_step)

        inp = np.concatenate(inp_list, axis=2)  # (dim, dim, num_inp_channels)

    inp = inp[np.newaxis, ...] # add batch dimension
    inp = inp * v.norm_factor_input  # apply normalization

    input_image = tf.convert_to_tensor(inp, dtype=tf.float32) # tensor of size (1,dim,dim,v.num_inp_channels)

    return input_image

#####

# function similar to true_pred_arrays (but for real data)
# that extracts input arrays of the real GRACE data year from hdf5 file
# and computes predicted data, and saves them to hdf5 files in the model folder

# inputs:
# file_datasets: e.g. model_folder + 'train_test_data_01/GFZ_RL05_weekly_EWH_in_m_168h_lat_lon.hdf5'
# year: e.g. '2003'
# model: e.g. generator (trained U-Net model)

# creates:
# hdf5 file in folder data_dir, e.g. Pred_signal_GFZ_RL05_weekly_EWH_in_m_168h.hdf5 (with internal file structure year -> component -> pred_array)
# (current file name: <model_id>_model_predictions_<dataset_real>.hdf5, with internal structure year -> pred_array (samp-row-col-comp), true_sum (input data))

def pred_arrays_real(file_datasets, year, model, data_dir):
    # extract numt from file_datasets
    with h5py.File(file_datasets, "r") as f:
        group_year = f[year]
        num_samples = group_year['input'][:, :, :].shape[0]
        numt = group_year.attrs['numt']
        DOY_axis = group_year.attrs['DOY_axis'][:]

    # collect predicted signals of year "year" in samp - row - col - comp arrays:
    pred_array = np.full((num_samples, v.dim, v.dim, v.num_comp), np.nan)
    true_sum = np.full((num_samples, v.dim, v.dim, 1), np.nan)

    first_valid_idx = v.num_inp_channels - 1

    for idx in range(first_valid_idx,num_samples):  # loop over samples

        # extract sample from hdf5 file:
        input = input_sample_from_h5py(file_datasets, [year,idx])  # input is tensor of shape (1,dim,dim,v.num_inp_channels), target is tensor of shape (1,dim,dim,numcomp)

        current_input = input[0, :, :, -1:]  # current time step only
        true_sum[idx, :, :,:] = current_input.numpy() # predicted image (of shape dim x dim x 1)

        # compute model output for sample_input (training=False: dropout is switched off, i.e. the prediction is deterministic):
        prediction = model(input, training=False)  # prediction is tensor of shape (1,dim,dim,numcomp)
        del input

        ### PREDICTION (pred_array is samp-row-col-comp array):
        pred_array[idx, :, :, :] = prediction[0].numpy()  # predicted image (of shape dim x dim x num_comp)
        del prediction

    # create hdf5 file where predicted signals and errors can be stored in:
    file_out = v.model_id + '_model_predictions_' + v.dataset_real + '.hdf5'
    with h5py.File(data_dir + file_out, "a") as f:  # "a" means: read/write file if exists, create otherwise
        group_year = f.create_group(year)  # create a group of name "year"
        group_year.create_dataset('pred_array', dtype=float, data=pred_array)
        group_year.create_dataset('true_sum', dtype=float, data=true_sum)
        group_year.attrs['dim'] = v.dim
        group_year.attrs['numt'] = numt  # number of original time steps in that year (before interpolation to dim steps)
        group_year.attrs['DOY_axis'] = DOY_axis  # time axis in DOY (original time steps; giving the DOY of the middle/reference points of each time period)

    # write out structure of newly created hdf5 file:
    print('Done with writing model predictions for year ' + year + ' to hdf5 file!')
    f = nx.nxload(data_dir+file_out)
    print(f.tree)
