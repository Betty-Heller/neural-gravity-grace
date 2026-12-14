#!/usr/bin/env python3

### third step of signal separation pipeline, in which trained model is tested ###
# -> converts the model predictions for the simulated test year (written by train_model_02) to lat-lon-t arrays, RMS and RSS values,
#    writes them to <model_folder>/test_results_03/data_for_plotting/ and creates the figures in <model_folder>/test_results_03/Figures/

# python package imports:
import os
from pathlib import Path
import h5py
import matplotlib as mpl
import nexusformat.nexus as nx

# import functions and variables:
import functions.functions_data_handling as fdat
import functions.functions_plotting as fplt

# import global variables:
import variables as v

def run():

    ### specify folder structure:

    # location of the training log files (written by train_model_02):
    log_dir = v.model_folder + '/training_results_02/logs/'

    # specify location where plots should be saved:
    plot_dir = v.model_folder + '/test_results_03/Figures/'
    os.makedirs(plot_dir, exist_ok=True)  # exist_ok=True: step can be rerun (figures are overwritten)

    # location of the model predictions and true data of the test year (written by train_model_02):
    data_dir_02 = v.model_folder + '/training_results_02/predicted_true_signals/'
    file_model_pred = data_dir_02 + v.model_id + '_model_predictions.hdf5'

    # location where the data for plotting (lat-lon-t arrays, RMS and RSS values) should be saved:
    data_dir_03 = v.model_folder + '/test_results_03/data_for_plotting/'
    file_true_pred_arrays = data_dir_03 + v.model_id + '_pred_true_arrays.hdf5'
    os.makedirs(data_dir_03, exist_ok=True)

    # if this step is rerun (e.g. after an error in one of the plots), delete file_true_pred_arrays of the previous attempt
    # (it is recreated from file_model_pred, which is only deleted at the end of this step):
    if os.path.exists(file_true_pred_arrays):
        os.remove(file_true_pred_arrays)

    # recover variable v.dim, for the case that test_model_03 is started in a separate code run than create_training_data_01.py
    with h5py.File(file_model_pred, "r") as f:
        group = f['spatial_grid']
        v.dim = group.attrs['dim']

    ### Colors for plotting:

    colors_components = mpl.cm.tab10(range(v.num_comp))  # line colors for individual components curves in plots

    ### Convert model predictions to lat-lon-t arrays and other arrays useful for plotting, and write resulting data to file_true_pred_arrays:
    # (only for the test year group <test_year>_1, i.e. the first noise realization)

    fdat.true_pred_lat_lon_t_arrays(file_model_pred, v.test_year + '_1', file_true_pred_arrays)

    #####

    # copy the complete group 'spatial_grid' from the model predictions file (file_model_pred) to the newly created hdf5 file
    # (needed by the following pipeline steps create_input_data_real_01a and test_model_real_04):
    with h5py.File(file_model_pred, 'r') as fs, h5py.File(file_true_pred_arrays, 'a') as fd:
        fs.copy('spatial_grid', fd)

    #####

    print('Contents of ' + file_true_pred_arrays + ':')
    f_nx = nx.nxload(file_true_pred_arrays)
    print(f_nx.tree)

    #####

    # Earliest index that has enough previous samples within the same year (used as time index for the RSS and spatial plots)
    first_valid_idx = v.num_inp_channels - 1

    ### RMS as fct. of lat, lon, t plots (signals, errors, relative errors):

    pred_type = 'signal'
    filename = plot_dir + 'RMS_lat_lon_t_' + v.test_year + '_' + pred_type + '.png'
    fplt.rms_lat_lon_t_plot(file_true_pred_arrays, filename, colors_components, pred_type, subplot_label='a)')

    pred_type = 'error'
    filename = plot_dir + 'RMS_lat_lon_t_' + v.test_year + '_' + pred_type + '.png'
    fplt.rms_lat_lon_t_plot(file_true_pred_arrays, filename, colors_components, pred_type, subplot_label='b)')

    filename = plot_dir + 'RMS_lat_lon_t_' + v.test_year + '_rel_error.png'
    fplt.relative_rms_error_lat_lon_t_plot(file_true_pred_arrays, filename, colors_components, subplot_label='c)')

    ### RSS (degree amplitudes) as fct. of SH degree n, for one time step (only possible for a global grid):

    if v.extent == 'global':
        time_idx = first_valid_idx

        pred_type = 'signal'
        filename = plot_dir + 'RSS_pred_error_' + v.test_year + '_time_step_' + str(time_idx) + '_' + pred_type + '.png'
        fplt.RSS_n_plot(file_true_pred_arrays, filename, colors_components, time_idx, pred_type, subplot_label='a)')

        pred_type = 'error'
        filename = plot_dir + 'RSS_pred_error_' + v.test_year + '_time_step_' + str(time_idx) + '_' + pred_type + '.png'
        fplt.RSS_n_plot(file_true_pred_arrays, filename, colors_components, time_idx, pred_type, subplot_label='b)')

    ### Spatial plots (true and predicted signals and errors, for one time step):

    time_idx = first_valid_idx

    filename = plot_dir + 'Spatial_plot_' + v.test_year + '_time_step_' + str(time_idx) + '.png'
    fplt.spatial_plots(file_true_pred_arrays, filename, time_idx)

    ### RMS errors of individual components and sums of components:

    filename = plot_dir + 'RMS_errors_' + v.test_year + '_single_components.png'
    fplt.rms_errors_combinations(file_true_pred_arrays, filename, [1], subplot_label='a)')

    # [2, v.num_comp]: all pairs of components and the sum of all components
    filename = plot_dir + 'RMS_errors_' + v.test_year + '_pairs_of_components.png'
    fplt.rms_errors_combinations(file_true_pred_arrays, filename, [2, v.num_comp], subplot_label='b)')

    filename = plot_dir + 'RMS_errors_' + v.test_year + '_pairs_of_components_normalized.png'
    fplt.normalized_rms_errors_combinations(file_true_pred_arrays, filename, [2, v.num_comp], subplot_label='c)')

    ### Training and test error curves as function of epoch (up to the epoch of the best model), together with the RMS of the test year signals:

    filename = plot_dir + 'Train_test_error_curves_incl_signal.png'
    fplt.train_test_curve_plot(file_true_pred_arrays, log_dir, filename, colors_components)

    #####

    #####

    # delete the model predictions data file (to save disk space; its contents are now contained in file_true_pred_arrays;
    # deleted only at the end of this step, such that the step can be rerun if it fails before):
    Path(file_model_pred).unlink()

    # create success file (marks that this pipeline step has been completed)

    open(v.model_folder + '/03_success', 'w').close()

    
