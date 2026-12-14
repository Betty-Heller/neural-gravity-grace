#!/usr/bin/env python3

### create input data samples from real GRACE data for testing a trained model ###
# -> reads the preprocessed real GRACE/GRACE-FO SH coefficient files (from v.real_folder, created by preprocess_real_data.py) of the years v.years_real,
#    synthesizes them on the same square lat-lon grid as the training data and writes the input samples (one group per year)
#    to an hdf5 file in <model_folder>/train_test_data_01/ (used by test_model_real_04)

# python package imports:
import numpy as np
import os
import h5py
import nexusformat.nexus as nx

# import functions:
import functions.functions_data_handling as fdat
import functions.functions_helper as fhlp

# import global variables:
import variables as v




def run():

    print('Create real testing data...')

    data_dir_03 = v.model_folder + '/test_results_03/data_for_plotting/'
    file_true_pred_arrays = data_dir_03 + v.model_id + '_pred_true_arrays.hdf5'

    inp_tar_folder = v.model_folder + '/train_test_data_01/'
    inp_file_real = v.dataset_real + '_' + v.unit + '_in_m_' + str(v.deltat) + 'h_' + v.sampling + '.hdf5' # file with real GRACE input samples for testing

    # if this step is rerun (e.g. after it was interrupted), delete the file of the previous attempt (it is recreated completely below):
    if os.path.exists(inp_tar_folder + inp_file_real):
        os.remove(inp_tar_folder + inp_file_real)

    ## extract several variables describing the spatial grid from file_true_pred_arrays (group 'spatial_grid', copied there by test_model_03):
    with h5py.File(file_true_pred_arrays, "r") as f:
        group = f['spatial_grid']
        lats_global = group.attrs['lats_global']
        lons_global = group.attrs['lons_global']
        dim_global = group.attrs['dim_global']
        P = group.attrs['P']
        v.dim = group.attrs['dim'] # recover variable v.dim, for the case that create_input_data_real_01a is started in a separate code run than create_training_data_01.py

        if v.extent == 'regional':
            lats_regional = group.attrs['lats_regional']
            lons_regional = group.attrs['lons_regional']

    ## derived quantities:
    dim_lon_base = dim_global - 2 * P  # number of pixels within 0...360 longitude span

    # indices to cut out the regional grid from the global grid:
    if v.extent == 'regional':
        lat_indices_square = np.where(np.isin(lats_global, lats_regional))[0] # indices of the regional latitudes within lats_global
        lon_indices_square = np.where(np.isin(lons_global, lons_regional))[0] # indices of the regional longitudes within lons_global

        lat_idx_min_new = lat_indices_square[0]
        lat_idx_max_new = lat_indices_square[-1]
        lon_idx_min_new = lon_indices_square[0]
        lon_idx_max_new = lon_indices_square[-1]

    # Precompute Legendre matrix P_legendre of shape (len(lats_global), v.Nmax_real+1, v.Nmax_real+1)
    P_legendre = fdat.Legendre_pol(v.Nmax_real,lats_global)  # Note: uses default '4pi' normalization and csphase=1 to match pyshtools defaults

    ## loop over all periods, create lat-lon square grids, concatenate to lat-lon-t and form input samples:
    test_years_real = np.arange(v.years_real[0], v.years_real[-1] + 1)
    for year in test_years_real:

        folder_in = v.real_folder + str(v.deltat) + 'h' + v.AOD_string + v.latlont_string_real + '/' + str(year) + '/'
        files = fhlp.file_list(folder_in)

        t_lat_lon = []
        DOY_axis = [] # vector with center time points of the given data periods

        ## loop over all periods in that year:
        for file_in in files:

            # read in SH coeff file, synthesize to lat-lon array and extract DOY-time stamp from file name:
            if v.extent == 'global':
                lat_lon_square, DOY = fdat.read_file(folder_in, file_in, dim_lon_base, P, P_legendre)
            elif v.extent == 'regional':
                lat_lon_square, DOY = fdat.read_file(folder_in, file_in, dim_lon_base, P, P_legendre,lat_idx_min_new=lat_idx_min_new,lat_idx_max_new=lat_idx_max_new,lon_idx_min_new=lon_idx_min_new,lon_idx_max_new=lon_idx_max_new)

            DOY_axis.append(DOY)

            t_lat_lon.append(lat_lon_square)  # collect lat-lon arrays of subsequent time points

        # time axis of actual data in current year
        print('DOY_axis: ',DOY_axis)
        numt = len(DOY_axis) # number of time steps

        # form samp - row - col arrays in case of lat-lon samples (no interpolation along time: one sample per real data time step, i.e. numt samples per year):
        if v.sampling == 'lat_lon':
            lat_lon_t_array = np.transpose(np.array(t_lat_lon), (1, 2, 0))
            samp_row_col = np.transpose(lat_lon_t_array, (2, 0, 1))

        # in case of lat-t or t-lon samples, extend the time axis and interpolate to dim points along t:
        elif (v.sampling == 'lat_t' or v.sampling == 't_lon'):

            DOY_ext = DOY_axis.copy() # extended DOY axis (copy, such that DOY_axis itself is not extended and only contains the time points of the current year)

            ## read in last data file of previous year (to increase time axis for interpolation):
            folder_prec = v.real_folder + str(v.deltat) + 'h' + v.AOD_string + v.latlont_string_real + '/' + str(year-1) + '/'

            if os.path.isdir(folder_prec): # check if data is available for that year
                files = fhlp.file_list(folder_prec)
                last_file = files[-1]
                print('last file: ',last_file)

                # read in SH coeff file, synthesize to lat-lon array and extract DOY-time stamp from file name:
                if v.extent == 'global':
                    lat_lon_square, DOY = fdat.read_file(folder_prec, last_file, dim_lon_base, P, P_legendre)
                elif v.extent == 'regional':
                    lat_lon_square, DOY = fdat.read_file(folder_prec, last_file, dim_lon_base, P, P_legendre, lat_idx_min_new=lat_idx_min_new,
                                                    lat_idx_max_new=lat_idx_max_new, lon_idx_min_new=lon_idx_min_new,
                                                    lon_idx_max_new=lon_idx_max_new)

                # prepend to lists:
                DOY_ext.insert(0,DOY - fdat.numdays_in_year(year-1)) # DOY relative to the considered year (negative number)
                t_lat_lon.insert(0,lat_lon_square)

            ## read in first data file of subsequent year (to increase time axis for interpolation):
            folder_subs = v.real_folder + str(v.deltat) + 'h' + v.AOD_string + v.latlont_string_real + '/' + str(year + 1) + '/'

            if os.path.isdir(folder_subs): # check if data is available for that year
                files = fhlp.file_list(folder_subs)
                first_file = files[0]
                print('first file: ',first_file)

                # read in SH coeff file, synthesize to lat-lon array and extract DOY-time stamp from file name:
                if v.extent == 'global':
                    lat_lon_square, DOY = fdat.read_file(folder_subs, first_file, dim_lon_base, P, P_legendre)
                elif v.extent == 'regional':
                    lat_lon_square, DOY = fdat.read_file(folder_subs, first_file, dim_lon_base, P, P_legendre, lat_idx_min_new=lat_idx_min_new,
                                                    lat_idx_max_new=lat_idx_max_new, lon_idx_min_new=lon_idx_min_new,
                                                    lon_idx_max_new=lon_idx_max_new)

                # append to lists:
                DOY_ext.append(DOY + fdat.numdays_in_year(year)) # DOY relative to the considered year (number larger than 365)
                t_lat_lon.append(lat_lon_square)

            lat_lon_t_array = np.transpose(np.array(t_lat_lon), (1, 2, 0))

            # interpolate 1-d time series for all spatial grid points, to obtain a lat-lon-t cube:
            tvec_orig = DOY_ext  # vector for original time series
            tvec_dim = np.linspace(0, fdat.numdays_in_year(year), num=v.dim)  # vector for interpolated time series

            lat_lon_t_square = np.zeros([v.dim, v.dim, v.dim])

            for lat in range(v.dim):
                for lon in range(v.dim):
                    ts = lat_lon_t_array[lat, lon, :]
                    lat_lon_t_square[lat, lon, :] = np.interp(tvec_dim, tvec_orig, ts)  # shape: dim x dim x dim

            if v.sampling == 'lat_t':
                samp_row_col = np.transpose(lat_lon_t_square, (1, 0, 2))
            elif v.sampling == 't_lon':
                samp_row_col = np.transpose(lat_lon_t_square, (0, 2, 1))


            #time.sleep(0.01) # try to relieve the CPU with that

        print('write hdf5 file...')
        # write the complete data of the year "year" as new dataset to the hdf5 file:
        with h5py.File(inp_tar_folder + inp_file_real,"a") as f:  # "a" means: read/write file if exists, create otherwise
            group_year = f.create_group(str(year))  # create a group of name "year"
            # (stored as float32 to save disk space; the test functions convert the samples to float32 anyway)
            group_year.create_dataset('input', samp_row_col.shape, dtype=np.float32)
            group_year['input'][:, :, :] = samp_row_col
            group_year.attrs['numt'] = numt  # number of original time steps in that year (before interpolation to dim steps in case of lat_t or t_lon sampling)
            group_year.attrs['DOY_axis'] = DOY_axis  # time axis in DOY (giving the DOY of the middle/reference points of each time period)

    #####

    # print the structure of the hdf5 file:
    f_nx = nx.nxload(inp_tar_folder + inp_file_real)
    print(f_nx.tree)

    #####

    # create success file (marks that this pipeline step has been completed)

    open(v.model_folder + '/01a_success', 'w').close()
