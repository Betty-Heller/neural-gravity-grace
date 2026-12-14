#!/usr/bin/env python3

### second step of signal separation pipeline, in which supervised training is conducted ###
# -> writes the input parameters to <model_folder>/info.txt, trains the U-Net on the input-target pairs created in step 01
#    (with early stopping based on the validation year), restores the best model, computes its predictions for the test year
#    and finally deletes the input-target pairs file

# python package imports:
import tensorflow as tf
import numpy as np
import os
import datetime
import h5py
from pathlib import Path

# import functions:
import functions.functions_training as ftra

# import global variables:
import variables as v

def run():

    # model ID
    model_id = v.model_id

    # folder structure
    inp_tar_folder = v.model_folder + '/train_test_data_01/'  # folder in which the input-target pairs are stored
    inp_tar_file = '_'.join(v.components) + '_' + v.unit + '_in_m_' + str(v.deltat) + 'h_' + v.sampling + '.hdf5'

    # recover variable v.dim, for the case that train_model_02 is started in a separate code run than create_training_data_01.py
    with h5py.File(inp_tar_folder + inp_tar_file, "r") as f:
        group = f['spatial_grid']
        v.dim = group.attrs['dim']

    checkpoint_dir = v.model_folder + '/training_results_02/checkpoints/' # location where checkpoints should be saved (created by the checkpoint manager)

    log_dir = v.model_folder + '/training_results_02/logs/' # location where log files should be saved
    os.makedirs(log_dir)

    data_dir_02 = v.model_folder + '/training_results_02/predicted_true_signals/' # location where predicted data should be saved
    os.makedirs(data_dir_02)

    # create datasets in hdf5 file to store performance data during training (one entry per epoch; entries after an early stop remain zero):
    with h5py.File(log_dir + model_id + '_training_logs.hdf5', "a") as f:
        f.create_dataset('RMS_train_comp', (v.num_comp, v.num_epochs), dtype=float)
        f.create_dataset('RMS_val_comp', (v.num_comp, v.num_epochs), dtype=float)
        f.create_dataset('RMS_test_comp', (v.num_comp, v.num_epochs), dtype=float)
        f.create_dataset('RMS_train_sum', (v.num_epochs,), dtype=float)
        f.create_dataset('RMS_val_sum', (v.num_epochs,), dtype=float)
        f.create_dataset('RMS_test_sum', (v.num_epochs,), dtype=float)
        f.create_dataset('L2_loss_comp', (v.num_comp, v.num_epochs), dtype=float)
        f.create_dataset('L2_loss', (v.num_epochs,), dtype=float)
        f.create_dataset('sum_loss', (v.num_epochs,), dtype=float)
        f.create_dataset('total_loss', (v.num_epochs,), dtype=float)
        f.create_dataset('slope_value_loss', (v.num_epochs,), dtype=float)
        f.create_dataset('linear_shape_loss', (v.num_epochs,), dtype=float)
        f.create_dataset('amp_error', (v.num_comp, v.num_epochs), dtype=float)
        f.create_dataset('total_loss_val', (v.num_epochs,), dtype=float)


    # Write information on model to info file (input parameters from variables.py, in the form "- description: name = value"):

    def fmt(value): # format a parameter value for the info file (lists/arrays as comma-separated values)
        if isinstance(value, (list, tuple, np.ndarray)):
            return ', '.join(map(str, value))
        return str(value)

    def write_param(f, description, name): # write one line "- description: name = value" for the variable v.<name>
        f.write('- ' + description + ': ' + name + ' = ' + fmt(getattr(v, name)) + '\n')

    with open(v.model_folder + '/info.txt', 'w') as f:
        f.write('Input parameters used for model ' + model_id + '\n')
        f.write('(written on ' + datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S') + ', TensorFlow version ' + tf.__version__ + ')\n')
        gpu_names = [tf.config.experimental.get_device_details(gpu).get('device_name', 'unknown') for gpu in tf.config.list_physical_devices('GPU')]
        f.write('(GPUs: ' + (', '.join(gpu_names) if gpu_names else 'none') + ')\n')

        f.write('\n### Data specifications: ###\n')
        write_param(f, 'signals to be separated', 'components')
        write_param(f, 'components with several realizations per year and number of realizations used', 'suffixed_components')
        write_param(f, 'folder with the simulated SH coefficient files', 'SH_folder')
        f.write('- spatial resolution: Nmax_orig = ' + str(v.Nmax_orig) + ', Nmax_flt = ' + str(v.Nmax_flt) + '\n')
        write_param(f, 'temporal resolution in hours', 'deltat')
        write_param(f, 'used data from SH files in folder names with ending', 'latlont_string')
        write_param(f, 'physical units', 'unit')
        write_param(f, 'extent of grid', 'extent')
        if v.extent == 'regional':
            f.write('- regional grid includes latitudes between ' + str(v.lat_interval_regional[0]) + ' and ' + str(v.lat_interval_regional[1]) + '°\n')
            f.write('- regional grid includes longitudes between ' + str(v.lon_interval_regional[0]) + ' and ' + str(v.lon_interval_regional[1]) + '°\n')
        write_param(f, 'longitude interval in degrees padded on each side of the 0...360° longitude axis', 'delta_lon')
        f.write('- dimensions of square samples: ' + str(v.dim) + ' x ' + str(v.dim) + '\n')
        write_param(f, 'normalization factor applied to the input data', 'norm_factor_input')
        write_param(f, 'normalization factors applied to the target component data', 'norm_factor_target')

        f.write('\n### Data handling specifications: ###\n')
        write_param(f, 'training years', 'train_years')
        write_param(f, 'validation year', 'validation_year')
        write_param(f, 'test year', 'test_year')
        write_param(f, 'sampling method', 'sampling')
        write_param(f, 'number of subsequent samples used as input channels', 'num_inp_channels')
        write_param(f, 'random linear combination of samples', 'random_samples')
        write_param(f, 'data augmentation by random left-right flipping', 'augm_lr_flip')
        write_param(f, 'data augmentation by random top-down flipping', 'augm_td_flip')
        write_param(f, 'data augmentation by random addition of value', 'augm_add_value')
        write_param(f, 'data augmentation by random change of sign', 'augm_change_sign')
        f.write('- data augmentation by random change of variation about mean: augm_change_var_min = ' + fmt(v.augm_change_var_min)
                + '; augm_change_var_max = ' + fmt(v.augm_change_var_max) + '\n')

        f.write('\n### Training specifications: ###\n')
        write_param(f, 'dimensions of filters in convolutional layers', 'filter_size')
        f.write('- number of filters in convolutional layers: num_filters_min = ' + str(v.num_filters_min) + ', num_filters_max = ' + str(v.num_filters_max) + '\n')
        write_param(f, 'batch size', 'bs')
        write_param(f, 'learning rate (initial value)', 'lr')
        f.write('- parameters of Adam optimizer: beta_1 = ' + str(v.beta_1) + ', beta_2 = ' + str(v.beta_2) + '\n')
        write_param(f, 'minimum number of epochs', 'min_number_epochs')
        write_param(f, 'maximum number of epochs', 'num_epochs')
        write_param(f, 'normalization type of component and sum loss terms', 'loss_type')
        write_param(f, 'weights of component loss terms (normalized such that weights_comp and weight_sum sum up to 1)', 'weights_comp')
        write_param(f, 'weight of sum loss term (normalized, see above)', 'weight_sum')
        write_param(f, 'weights of loss terms constraining the slope of the data along the time direction', 'weights_slope_value')
        write_param(f, 'weights of loss terms constraining the linear shape of the data along the time direction', 'weights_linear_shape')
        write_param(f, 'weights of amplitude loss terms', 'weights_amp_loss')
        write_param(f, 'random seed', 'seed')

        f.write('\n### Test on real data: ###\n')
        write_param(f, 'real GRACE/GRACE-FO data set', 'dataset_real')
        write_param(f, 'folder with the real data SH coefficient files', 'real_folder')
        f.write('- used data from SH files in folder names with ending: AOD_string = ' + v.AOD_string + ', latlont_string_real = ' + v.latlont_string_real + '\n')
        write_param(f, 'first and last year of the real data', 'years_real')
        write_param(f, 'maximum d/o of the real data', 'Nmax_real')


    # set the random seeds of Python, NumPy and TensorFlow (initial weights, dropout, data augmentation) for reproducibility
    # (set here, directly before building the model, such that the training is reproducible independently of the previous pipeline steps):
    tf.keras.utils.set_random_seed(v.seed)

    # build architecture:
    generator = ftra.Generator()

    # define the optimizer (depends on learning rate)
    generator_optimizer = tf.keras.optimizers.Adam(v.lr, beta_1=v.beta_1, beta_2=v.beta_2)
    # parameter lr: learning rate
    # parameter beta_1: controlling amount of momentum introduced (momentum means smoothing between the parameter updates of subsequent iterations, that's the momentum part of the optimizer)
    # parameter beta_2: controlling amount of dampening of the larger gradient components (that's the RMSprop part of the optimizer)


    # create checkpoint object
    checkpoint = tf.train.Checkpoint(generator_optimizer=generator_optimizer,
                                     generator=generator)

    # use a checkpoint manager such that old checkpoints are deleted automatically
    manager = tf.train.CheckpointManager(checkpoint, directory=checkpoint_dir, max_to_keep=1)

    # do the training (a checkpoint is saved by fit whenever the currently best model is found, see ftra.fit)
    ftra.fit(generator,generator_optimizer,inp_tar_folder + inp_tar_file,log_dir,manager)

    # restore latest checkpoint (= best model)
    checkpoint.restore(tf.train.latest_checkpoint(checkpoint_dir))

    # compute predictions of the trained model (generator) for the test year (group <test_year>_1) and save them together with the true data to a hdf5 file in data_dir_02:
    ftra.true_pred_arrays(inp_tar_folder + inp_tar_file, v.test_year + '_1', generator,data_dir_02)  # test performance on test year

    # delete the input-target data file (to save disk space; the following pipeline steps use the hdf5 file in data_dir_02, which also contains the group 'spatial_grid'):
    Path(inp_tar_folder + inp_tar_file).unlink()

    # create success file (marks that this pipeline step has been completed)
    open(v.model_folder + '/02_success', 'w').close()
