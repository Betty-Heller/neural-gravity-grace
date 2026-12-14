#!/usr/bin/env python3

### first step of signal separation pipeline, in which training data pairs are created ###
# -> reads the preprocessed SH coefficient files of all components (from v.SH_folder), expands them to square lat-lon grids,
#    interpolates each year to dim time steps and writes the input (sum of the components) - target (individual components) pairs
#    of the training, validation and test years to an hdf5 file in <model_folder>/train_test_data_01/

# python package imports:
import numpy as np
import pandas as pd
import os
import datetime
import pyshtools as pysh
import h5py
import nexusformat.nexus as nx
import sys
import itertools
import json

# import functions:
import functions.functions_data_handling as fdat
import functions.functions_helper as fhlp

# import global variables:
import variables as v


def run():

    # Check inconsistencies between input parameters:
    if v.sampling == 'lat_lon':
        if any(v.weights_slope_value) or any(v.weights_linear_shape):
            sys.exit('There are no slope and shape loss terms if using lat-lon sampling! Weights need to be zero')

    # Create input-target pairs to be used for training, validating and testing, for the data periods needed (i.e. training, validation and test years):
    # These are written to the subfolder train_test_data_01 in the model folder

    inp_tar_folder = v.model_folder + '/train_test_data_01/'  # folder in which the input-target pairs are stored
    os.mkdir(inp_tar_folder)

    inp_tar_file = '_'.join(v.components) + '_' + v.unit + '_in_m_' + str(v.deltat) + 'h_' + v.sampling + '.hdf5'

    years = v.train_years.copy()
    years.append(v.validation_year)
    years.append(v.test_year)  # list of strings giving the years for which data pairs are needed

    #####

    # define lat-lon grids and size of 2^n x 2^n spatial grid:

    #### global grid... ####

    # 1. find 2^n x 2^n (dim_global = 2^n) square grid size covering 90 to -90° latitudes and -delta_lon to 360+delta_lon longitudes, and compute number of padding pixels P:

    # global grid:
    # latitude axis spans 180°, using dim_global=2^n pixels
    # longitude axis spans 360° + 2*delta_lon, using dim_global=2^n pixels (dim_lon_base pixels for the 360° middle part, P pixels in addition to each side)

    # minimum dimensions along latitude and longitude axes to prevent aliasing:
    min_dim_lat = v.Nmax_orig + 1
    min_dim_lon = 2 * v.Nmax_orig + 2

    for n in range(50):
        dim_global = 2 ** n

        # Ratio of pixels: P/dim = Ratio of longitude intervals: delta_lon/(360+2*delta_lon)
        P = int(round(dim_global * (v.delta_lon / (360.0 + 2.0 * v.delta_lon))))  # number of additional pixels to pad to the left and right of 0...360 longitude span to cover requested padding angle delta_lon
        dim_lon_base = dim_global - 2 * P  # number of pixels within 0...360 longitude span

        # check if dim and dim_lon_base are large enough to avoid aliasing along latitude and longitude directions:
        if dim_global >= min_dim_lat and dim_lon_base >= min_dim_lon:
            break

    # 2. define latitudes and longitudes spanning global grid (without padding)
    lats_global = np.linspace(90.0, -90.0, dim_global, endpoint=True)  # dim (2^n) points from +90 to -90 degrees
    # lons_base = np.linspace(0.0, 360.0, dim_lon_base, endpoint=False) # dim_lon_base points from 0 to 360 degrees (excluding 360) -> not needed for forming the sample

    # 3. wrapped longitude coordinate array (including padding)
    deg_per_pixel_lon = 360.0 / dim_lon_base
    actual_delta_lon = P * deg_per_pixel_lon # the actual longitude interval padded to each side can slightly deviate from v.delta_lon
    lons_global = np.linspace(-actual_delta_lon, 360.0 + actual_delta_lon, dim_global, endpoint=False) # dim (2^n) points from -delta_lon to 360+delta_lon degrees

    # 4. Precompute Legendre matrix P_legendre of shape (len(lats_global), v.Nmax_orig+1, v.Nmax_orig+1)
    P_legendre = fdat.Legendre_pol(v.Nmax_orig,lats_global)  # Note: uses default '4pi' normalization and csphase=1 to match pyshtools defaults (i.e. the 4pi-normalized SH coefficients without Condon-Shortley phase, as read by pysh.shio.read_icgem_gfc)


    #### regional grid... ####
    # (only needed if v.extent == 'regional') -> cut out a (smaller) 2^n x 2^n region from the global square lat-lon grid

    if v.extent == 'regional':

        # user-defined regional grid:
        lat_min = v.lat_interval_regional[0]
        lat_max = v.lat_interval_regional[-1]
        lon_min = v.lon_interval_regional[0]
        lon_max = v.lon_interval_regional[-1]

        # location of user-defined regional grid within the global dim_global x dim_global grid (probably not square and not 2^n x 2^n)
        lat_indices = np.where((lats_global >= lat_min) & (lats_global <= lat_max))
        lon_indices = np.where((lons_global >= lon_min) & (lons_global <= lon_max))

        # number of grid points in the global grid falling inside the user-defined regional grid:
        num_lat_regional = len(lat_indices[0])
        num_lon_regional = len(lon_indices[0])

        # determine size of 2^n x 2^n regional grid that can include the complete user-defined regional grid
        dim_old = max(num_lat_regional, num_lon_regional)
        for n in range(50):
            dim_regional = 2 ** n
            if dim_old <= 2 ** n:
                break

        # number of grid points to add to each side of the regional latitude and longitude grids for the extension of the regional grid to a dim_regional x dim_regional grid:
        num_lat_to_extend = int((dim_regional - num_lat_regional) / 2)
        num_lon_to_extend = int((dim_regional - num_lon_regional) / 2)

        # extend the regional grid to be dim_regional x dim_regional (the different cases are needed such that the regional square grid lies fully within the global square grid):
        if lat_indices[0][0] - num_lat_to_extend < 0:
            lat_idx_min_new = 0
            lat_idx_max_new = dim_regional - 1
        elif lat_indices[0][-1] + num_lat_to_extend > dim_global - 1:
            lat_idx_min_new = dim_global - dim_regional
            lat_idx_max_new = dim_global - 1
        else:
            lat_idx_min_new = lat_indices[0][0] - num_lat_to_extend
            lat_idx_max_new = lat_idx_min_new + dim_regional - 1

        lat_indices_square = np.arange(lat_idx_min_new,
                                       lat_idx_max_new + 1)  # +1 since arange always skips the last index

        if lon_indices[0][0] - num_lon_to_extend < 0:
            lon_idx_min_new = 0
            lon_idx_max_new = dim_regional - 1
        elif lon_indices[0][-1] + num_lon_to_extend > dim_global - 1:
            lon_idx_min_new = dim_global - dim_regional
            lon_idx_max_new = dim_global - 1
        else:
            lon_idx_min_new = lon_indices[0][0] - num_lon_to_extend
            lon_idx_max_new = lon_idx_min_new + dim_regional - 1

        lon_indices_square = np.arange(lon_idx_min_new,
                                       lon_idx_max_new + 1)  # +1 since arange always skips the last index

        lats_regional = lats_global[lat_indices_square]
        lons_regional = lons_global[lon_indices_square]

    #####

    # dimension of the square samples to work with:
    if v.extent == 'global':
        v.dim = dim_global
    elif v.extent == 'regional':
        v.dim = dim_regional

    #####

    # if random samples should be created, create a matrix containing the standard normally distributed weights used for linearly combining the samples to form random samples (number of new samples is 2*dim)

    if v.random_samples == 'yes':
        np.random.seed(v.seed) # set the random seed for reproducibility
        G_psi_samp = np.random.normal(
            size=(2 * v.dim, v.dim))  # psi = index for newly created, random samples; samp = index for original samples

    #####

    print('Create training and testing data pairs...')

    suffixed_comps_list = list(v.suffixed_components.keys()) # list of suffixed components. Example: ['GIA','G']
    suffix_ranges = [list(range(1, v.suffixed_components[comp] + 1)) for comp in suffixed_comps_list] # list of suffix IDs. Example: [[1,2,3,4],[1,2]]


    ## loop over all periods, create lat-lon square grids, concatenate to lat-lon-t and form input-target pairs:

    for year in years:

        print(f"--- Processing Base Year: {year} ---")
        all_combinations = list(itertools.product(*suffix_ranges)) # all combinations of suffixes for this year (plays a role if multiple components are suffixed). Example: [(1,1), (1,2), (2,1), (2,2), ...]

        # Loop through every unique combination with a running index
        for combo_idx, combo in enumerate(all_combinations, start=1):

            current_combo_map = dict(zip(suffixed_comps_list, combo)) # Map the specific combination to the components. Example: {'GIA': 2,'G': 1}

            hdf5_group_name = f"{year}_{combo_idx}" # build HDF5 running-number group name. Example: "2007_2"
            print(f"Generating Combination Group: {hdf5_group_name} | Folder Suffixes: {current_combo_map}")


            lat_lon_t_list = []
            dates_per_comp = {} # time intervals of the files of each component (to check that they agree for all components)

            for comp in v.components:

                if comp in v.suffixed_components: # check if component is in the dictionary keys (i.e., has multiple realizations per year)
                    suffix_id = current_combo_map[comp] # Example: 2 (for GIA)
                    folder_year_string = f"{year}_{suffix_id}" # Example: 2007_2
                else:
                    folder_year_string = year # Example: 2007

                folder_in = v.SH_folder + comp + '/' + str(v.deltat) + 'h' + v.latlont_string + '/' + folder_year_string + '/' # e.g. <SH_folder>/H/720h_168h_shifted_yearly_mean_subtracted/2007/


                t_lat_lon = []

                files = fhlp.file_list(folder_in)
                dates_per_comp[comp] = [file[-27:-4] for file in files] # time interval part of the file names, e.g. 20070101_00_20070131_00

                for file_in in files:

                    cilm, gm, r0 = pysh.shio.read_icgem_gfc(folder_in + file_in)  # read in SH coefficients

                    if v.Nmax_flt != 0:
                        cilm = fdat.cilm_Gauss(cilm, v.Nmax_flt)  # Gauss filtering

                    if v.unit == 'EWH':
                        cilm = fdat.cilm_2_EWH(cilm)  # convert to EWH

                    # expand SH coefficients to dim_global x dim_global grid (0...360 degree grid plus P padding pixels on each side):
                    grid_0_360 = fdat.cilm_2_grid(cilm, P_legendre, dim_lon_base) # expand SH coefficients to dim_global x dim_lon_base grid
                    if P > 0:
                        left_pad = grid_0_360[:, -P:]  # Slices columns corresponding to [-actual_delta_lon, 0)
                        right_pad = grid_0_360[:, :P]  # Slices columns corresponding to [360, 360 + actual_delta_lon)
                        lat_lon_square = np.concatenate([left_pad, grid_0_360, right_pad],axis=1)  # concatenate to (dim_global, P + dim_lon_base + P) = (dim_global, dim_global) grid
                    else:
                        lat_lon_square = grid_0_360

                    if v.extent == 'regional':
                        # cut out the dim_regional x dim_regional regional square grid from the global square grid
                        lat_lon_square = lat_lon_square[lat_idx_min_new:lat_idx_max_new + 1,
                                         lon_idx_min_new:lon_idx_max_new + 1]

                    t_lat_lon.append(lat_lon_square)  # collect lat-lon arrays of subsequent time points

                lat_lon_t_array = np.transpose(np.array(t_lat_lon), (1, 2, 0))

                lat_lon_t_list.append(lat_lon_t_array)  # collect lat-lon-t arrays of various components

            # check that the files of all components cover the same time intervals (needed since the time axis below is built from the file names of the last component):
            for comp in v.components:
                if dates_per_comp[comp] != dates_per_comp[v.components[0]]:
                    sys.exit('The files of component ' + comp + ' and component ' + v.components[0] + ' (year folder ' + str(year) + ', combination ' + str(current_combo_map)
                             + ') do not cover the same time intervals. Please check the preprocessed data in ' + v.SH_folder)

            numt = len(files) # number of time steps in the considered year (the same for all components, see check above)
            comp_lat_lon_t_array = np.array(lat_lon_t_list)  # component-lat-lon-t array

            # interpolate 1-d time series for all spatial grid points, to obtain a lat-lon-t cube:
            # (the numt original time steps (indices 0...numt-1) are mapped to dim time steps spanning 0...numt; np.interp keeps the last value constant
            #  for t > numt-1, i.e. the last ~dim/numt samples repeat the last time step; the inverse mapping is done in fdat.interp_t_dim2numt)
            tvec_orig = np.arange(numt)  # vector for original time series
            tvec_dim = np.linspace(0, numt, num=v.dim)  # vector for interpolated time series
            comp_lat_lon_t_square = np.zeros([v.num_comp, v.dim, v.dim, v.dim])

            for comp_idx in range(v.num_comp):
                for lat in range(v.dim):
                    for lon in range(v.dim):
                        ts = comp_lat_lon_t_array[comp_idx, lat, lon, :]
                        comp_lat_lon_t_square[comp_idx, lat, lon, :] = np.interp(tvec_dim, tvec_orig,ts)  # shape: v.num_comp x dim x dim x dim

            if v.sampling == 'lat_lon':
                samp_row_col_comp = np.transpose(comp_lat_lon_t_square, (3, 1, 2, 0))
            elif v.sampling == 'lat_t':
                samp_row_col_comp = np.transpose(comp_lat_lon_t_square, (2, 1, 3, 0))
            elif v.sampling == 't_lon':
                samp_row_col_comp = np.transpose(comp_lat_lon_t_square, (1, 3, 2, 0))

            if v.random_samples == 'yes':
                psi_row_col_comp = np.tensordot(G_psi_samp, samp_row_col_comp,1)  # random linear combinations of the original samples are formed
                samp_row_col_comp = psi_row_col_comp  # overwrite samples (new shape: 2*dim x dim x dim x v.num_comp)

            samp_row_col_summed = np.sum(samp_row_col_comp, axis=3)

            # create time axis of length numt (to be able to assign samples to absolute points in time later):
            # (uses the file names of the last component in v.components, e.g. mtmshc_H_20070101_00_20070131_00.180 -> start of the time interval 2007-01-01 00h;
            #  assumes that the files of all components cover the same time intervals and that the file names end with a 3-digit maximum degree)
            time_interval = datetime.timedelta(hours=v.deltat)

            t_axis = []
            for file in files:
                start = datetime.datetime(year=int(file[-27:-23]), month=int(file[-23:-21]), day=int(file[-21:-19]),hour=int(file[-18:-16]))
                ref = start + time_interval / 2  # reference point in time is the middle of the time interval
                t_axis.append(ref)

            # count the decimal number of days elapsed since 01.01. 00:00 of the respective year
            DOY_axis = [float(t.strftime('%j')) - 1.0 + float(t.strftime('%H')) / 24.0 for t in
                        np.array(t_axis)]  # j = day of the year, H = hour of the day

            # in case the last DOY is already in the next year, add 365 (or 366) days to it, to avoid plotting problems later:
            if DOY_axis[-1] < DOY_axis[-2]:
                numdays = pd.Timestamp(int(year), 12, 31).dayofyear  # number of days in the considered year
                DOY_axis[-1] += numdays

            print('write hdf5 file...')
            # write the complete data of the year "year" as new dataset to the hdf5 file:
            with h5py.File(inp_tar_folder + inp_tar_file,"a") as f:  # "a" means: read/write file if exists, create otherwise
                group_year = f.create_group(hdf5_group_name)  # create a group of name "<year>_<combo_idx>" (e.g. "2007_1"; also "_1" if there are no suffixed components)
                # (stored as float32 to save disk space; the training and test functions convert the samples to float32 anyway)
                group_year.create_dataset('input', samp_row_col_summed.shape, dtype=np.float32)
                group_year['input'][:, :, :] = samp_row_col_summed
                group_year.create_dataset('target', samp_row_col_comp.shape, dtype=np.float32)
                group_year['target'][:, :, :, :] = samp_row_col_comp
                group_year.attrs['numt'] = numt  # number of original time steps in that year (before interpolation to dim steps)
                group_year.attrs['DOY_axis'] = DOY_axis  # time axis in DOY (giving the DOY of the middle/reference points of each time period)
                group_year.attrs['combination_map'] = json.dumps(current_combo_map) # read it in like this: combo_map = json.loads(group.attrs['combination_map'])  # Returns proper dict: {'GIA': 1, 'G': 1}



    # compute inverse of the G matrix (needed for going back from the random samples to the original ones):
    if v.random_samples == 'yes':
        G_inv = np.linalg.pinv(G_psi_samp)
        del G_psi_samp

    # longitude vector for 0 to 360 degrees part:
    lons_base = lons_global[P : P + dim_lon_base]

    # write variables independent of the year to the hdf5 file:
    with h5py.File(inp_tar_folder + inp_tar_file, "a") as f:
        attributes = f.create_group('spatial_grid')
        attributes.attrs['lats_global'] = lats_global
        attributes.attrs['lons_global'] = lons_global
        attributes.attrs['lons_base'] = lons_base
        attributes.attrs['dim_global'] = dim_global
        attributes.attrs['dim'] = v.dim
        attributes.attrs['P'] = P # number of padding pixels to left and right of 0...360 degrees longitude interval

        if v.extent == 'regional':
            attributes.attrs['lats_regional'] = lats_regional
            attributes.attrs['lons_regional'] = lons_regional
            attributes.attrs['dim_regional'] = dim_regional

        if v.random_samples == 'yes':
            new_group = f.create_group('inverse_of_random_weights_matrix')
            new_group.create_dataset('G_inv', dtype=float, data=G_inv)
            del G_inv

    #####

    # print the structure of the hdf5 file:
    f_nx = nx.nxload(inp_tar_folder + inp_tar_file)
    print(f_nx.tree)

    #####

    # create success file (marks that this pipeline step has been completed)

    open(v.model_folder + '/01_success', 'w').close()
