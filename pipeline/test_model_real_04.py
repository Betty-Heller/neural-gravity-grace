#!/usr/bin/env python3

### fourth step of signal separation pipeline, in which trained model is tested on real GRACE Level 2 data ###
# -> restores the trained model (best checkpoint of train_model_02), applies it to the real GRACE/GRACE-FO input samples (created by create_input_data_real_01a)
#    of the years v.years_real, converts the predictions to lat-lon-t arrays, RMS and RSS values (written to <model_folder>/test_results_real_04/data_for_plotting/)
#    and creates the figures in <model_folder>/test_results_real_04/Figures/
# -> no true components are available for real data; the input (sum) is stored as "true_sum" for comparison with the sum of the predicted components

# python package imports:
import os
import numpy as np
import h5py
import tensorflow as tf
import nexusformat.nexus as nx
import matplotlib as mpl
from pathlib import Path

# import functions and variables:
import functions.functions_data_handling as fdat
import functions.functions_training as ftra
import functions.functions_plotting as fplt
import functions.functions_helper as fhlp

# import global variables:
import variables as v



def run():

    # folder & file of GRACE input data samples:
    inp_tar_folder = v.model_folder + '/train_test_data_01/'
    inp_file_real = v.dataset_real + '_' + v.unit + '_in_m_' + str(v.deltat) + 'h_' + v.sampling + '.hdf5'  # file with real GRACE input samples for testing

    # recover variable v.dim (from the group 'spatial_grid' in the file written by test_model_03), for the case that test_model_real_04.py is started in a separate code run than create_training_data_01.py
    data_dir_03 = v.model_folder + '/test_results_03/data_for_plotting/'
    file_true_pred_arrays = data_dir_03 + v.model_id + '_pred_true_arrays.hdf5'

    with h5py.File(file_true_pred_arrays, "r") as f:
        group = f['spatial_grid']
        v.dim = group.attrs['dim']

    # folders for testing results:
    folder_real = v.model_folder + '/test_results_real_04/'
    fhlp.create_folder(folder_real) # create folder only if not already existent

    test_years_real = np.arange(v.years_real[0], v.years_real[-1] + 1)

    file_model_pred_real = v.model_id + '_model_predictions_' + v.dataset_real + '.hdf5' # predicted samples (written by ftra.pred_arrays_real; temporary file, deleted below)
    file_pred_arrays = v.model_id + '_pred_arrays_' + v.dataset_real + '.hdf5' # lat-lon-t arrays, RMS and RSS values for plotting (written by fdat.pred_lat_lon_t_arrays_real)

    ### Testing/data part:

    data_dir = v.model_folder + '/test_results_real_04/data_for_plotting/'

    if not os.path.exists(data_dir): # only test model if data_dir does not exist (otherwise, the existing data are used and only the plotting part is done)

        os.makedirs(data_dir)

        # copy the complete group 'spatial_grid' from file_true_pred_arrays (written by test_model_03) to the newly created hdf5 file:
        with h5py.File(file_true_pred_arrays, 'r') as fs, h5py.File(data_dir + file_pred_arrays, 'a') as fd:
            fs.copy('spatial_grid', fd)

        # restore latest checkpoint (= best model of the training in train_model_02):
        generator = ftra.Generator() # generator architecture
        generator_optimizer = tf.keras.optimizers.Adam(v.lr, beta_1=v.beta_1, beta_2=v.beta_2) # optimizer (to make sure that an exact mirror of the last checkpoint is read in)
        checkpoint = tf.train.Checkpoint(generator_optimizer=generator_optimizer,generator=generator)
        checkpoint_dir = v.model_folder + '/training_results_02/checkpoints/'
        status = checkpoint.restore(tf.train.latest_checkpoint(checkpoint_dir))
        status.assert_existing_objects_matched() # raise an error if the generator (or the optimizer) could not be restored completely from the checkpoint
        status.expect_partial() # suppress warnings about checkpoint values that are not needed for prediction (e.g. optimizer slot variables)


        # run samples through model and save results to hdf5 file (data_dir + file_model_pred_real):
        for year in test_years_real:
            print('Test model for real data year '+str(year))
            ftra.pred_arrays_real(inp_tar_folder + inp_file_real, str(year), generator,data_dir)


        # Convert model predictions to lat-lon-t arrays and other arrays useful for plotting, and write resulting data to file_pred_arrays:
        for year in test_years_real:
            fdat.pred_lat_lon_t_arrays_real(data_dir + file_model_pred_real, str(year), data_dir + file_pred_arrays)

        # delete the file with the predicted samples (to save disk space; its contents are now contained in file_pred_arrays):
        Path(data_dir + file_model_pred_real).unlink()

        # print the structure of the hdf5 file:
        print('Contents of ' + file_pred_arrays + ':')
        f_nx = nx.nxload(data_dir + file_pred_arrays)
        print(f_nx.tree)


    ### Plotting part:

    plot_dir = v.model_folder + '/test_results_real_04/Figures/'
    fhlp.create_folder(plot_dir) # create folder only if not already existent

    # Colors for plotting:
    colors_components = mpl.cm.tab10(range(v.num_comp))  # line colors for individual components curves in plots

    # Earliest index that has enough previous samples within the same year (used as time index for the RSS and spatial plots, i.e. first time step of each year)
    first_valid_idx = v.num_inp_channels - 1

    ### RMS as function of lat, lon, t plots (one figure per year)
    print('Do RMS plots...')
    for test_year in test_years_real:
        print(str(test_year))
        filename = plot_dir + 'RMS_lat_lon_t_' + str(test_year) + '_real.png'
        fplt.rms_lat_lon_t_plot_real(data_dir + file_pred_arrays, filename, colors_components, subplot_label='a)',test_year=str(test_year))

    ### RSS (degree amplitudes) as function of SH degree n, for one time step per year (only possible for a global grid):
    if v.extent == 'global':
        print('Do RSS plots...')
        time_idx = first_valid_idx
        for test_year in test_years_real:
            print(str(test_year))
            filename = plot_dir + 'RSS_pred_error_' + str(test_year) + '_time_step_' + str(time_idx) + '_real.png'
            fplt.RSS_n_plot_real(data_dir + file_pred_arrays, filename, colors_components, time_idx, subplot_label='a)',test_year=str(test_year))

    ### Spatial plots (input = real data, predicted components, sum of predicted components and its difference to the input; for one time step per year):
    print('Do spatial plots...')
    time_idx = first_valid_idx
    for test_year in test_years_real:
        print(str(test_year))
        filename = plot_dir + 'Spatial_plot_' + str(test_year) + '_time_step_' + str(time_idx) + '.png'
        fplt.spatial_plots_real(data_dir + file_pred_arrays, filename, time_idx,str(test_year))


    #####

    # create success file (marks that this pipeline step has been completed)

    open(v.model_folder + '/04_success', 'w').close()

    
