#!/usr/bin/env python3

### functions regarding data handling/modifications ###

# python package imports:
import numpy as np
import h5py
from scipy.interpolate import interp1d
import pyshtools as pysh
import pandas as pd

# import functions:
import functions.functions_helper as fhlp

# import global variables:
import variables as v

#####

# function to apply a gaussian filter to SH coefficients (Nmax_flt defines the filter radius)

def cilm_Gauss(cilm, Nmax_flt):
    Nmax_signal = cilm.shape[1] - 1

    # construct the Gauss filter (n-dependent):
    factor = 2
    gauss_n = Gauss_coeff(Nmax_flt, Nmax_signal, factor)
    gauss_n_m = np.transpose(np.tile(gauss_n, (Nmax_signal + 1, 1)))  # first index = n, second index = m

    # filter the coefficients (do not cut!):
    Cnm = np.multiply(cilm[0], gauss_n_m)  # cilm[0] = dimensionless Cnm coefficients (C_nm = cilm[0,n,m])
    Snm = np.multiply(cilm[1], gauss_n_m)  # cilm[1] = dimensionless Snm coefficients (S_nm = cilm[1,n,m])

    cilm_flt = np.array([Cnm, Snm])  # filtered SH coefficients (same units as the input coefficients, e.g. dimensionless or m EWH)

    return cilm_flt

#####

# function to compute Gauss filter in the SH domain (degree-dependent), according to Wahr et al. (1998), Eq. 32-34 (referring to Jekeli, 1981, Eq. 59)

# factor: e.g. 1, 2 or 3
# Nmax_flt = maximum degree defining the filter radius

def Gauss_coeff(Nmax_flt, Nmax_glob, factor):
    R = 6378.137  # Earth radius in km
    flt_rad = 20000 / Nmax_flt / factor  # radius of Gauss filter in km, in the space domain

    b = np.log(2.) / (1 - np.cos(flt_rad / R))

    sgc = np.zeros([Nmax_glob + 1])
    sgc[0] = 1
    sgc[1] = (1 + np.exp(-2 * b)) / (1 - np.exp(-2 * b)) - 1 / b

    for n in np.arange(2, Nmax_glob + 1):
        sgc[n] = -(2 * n - 1) / b * sgc[n - 1] + sgc[n - 2]
        if sgc[n] > sgc[n - 1] or sgc[n] < 0:
            sgc[n] = 0
            break

    return sgc

#####

# function that converts dimensionless SH coefficients to units of m EWHs, according to Wahr et al. (1998)

def cilm_2_EWH(cilm):
    Nmax = cilm.shape[1] - 1

    # compute elastic load Love numbers:
    k_n = love_nr(Nmax)
    n = np.arange(Nmax + 1)
    factor_EWH_n = (2 * n + 1) / (1 + k_n) * v.R * v.rho_ave / 3 / v.rho_w
    factor_EWH_n_m = np.transpose(np.tile(factor_EWH_n, (Nmax + 1, 1)))  # first index = n, second index = m

    # convert the dimensionless SH coefficients to units of m EWH:
    Cnm = np.multiply(cilm[0], factor_EWH_n_m)  # cilm[0] = dimensionless Cnm coefficients (C_nm = cilm[0,n,m])
    Snm = np.multiply(cilm[1], factor_EWH_n_m)  # cilm[1] = dimensionless Snm coefficients (S_nm = cilm[1,n,m])

    cilm_unit = np.array([Cnm, Snm])  # SH coefficients in units of m EWH

    return cilm_unit

#####

# function to compute the (degree-dependent) elastic Love numbers up to SH degree Nmax, for the Earth Model PREM, according to Han and Wahr (1995), Wahr et al. (1998)
# (values tabulated up to degree 200 and linearly interpolated in between -> Nmax must not be larger than 200)

def love_nr(Nmax):
    kl_sample_points = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 30, 40, 50, 70, 100, 150, 200])
    kl_sample_values = np.array(
        [0.000, 0.027, -0.303, -0.194, -0.132, -0.104, -0.089, -0.081, -0.076, -0.072, -0.069, -0.064, -0.058, -0.051,
         -0.040, -0.033, -0.027, -0.020, -0.014, -0.010, -0.007])
    kl_query_points = np.arange(Nmax + 1)

    y_interp = interp1d(kl_sample_points, kl_sample_values)
    k_n = y_interp(kl_query_points)

    return k_n

#####

# function providing the variables needed to do a triangle plot (used by function triangle_plot)
# (used here by RSS_from_cilm and to store the coefficient triangles pred_signal_t_n_m and true_signal_t_n_m; xv and yv are currently not used)

# xv = (Nmax+1) x (Nmax+2) matrix containing the x axis values (SH orders) of the triangle plot
# yv = (Nmax+1) x (Nmax+2) matrix containing the y axis values (SH degrees) of the triangle plot
# coeff = (Nmax+1) x (Nmax+2) matrix containing the coefficient triangle (rows = degrees, columns = neg.+pos. orders)
# (note: the actual shapes are coeff: (Nmax+1) x (2*Nmax+1), with column index Nmax corresponding to order 0 (S coefficients for negative orders, C coefficients for positive orders);
#  xv, yv: (Nmax+2) x (2*Nmax+3), since nmax = cilm.shape[1] = Nmax+1 below)

def triangle_plot_params(cilm):
    # build coefficient array to be plotted:
    Cnm = cilm[0]
    Snm = cilm[1]
    Snm_triangle = np.fliplr(Snm[:, 1:])
    coeff = np.concatenate((Snm_triangle, Cnm), axis=1)

    # build x and y axes for the triangle plot:
    nmax = cilm.shape[1]
    n = np.arange(nmax + 1)
    m1 = np.arange(nmax + 1)
    m2 = np.flip(m1[1:]) * (-1)
    m = np.concatenate((m2, m1), axis=0)
    xv, yv = np.meshgrid(m, n, indexing='xy')

    return xv, yv, coeff

#####

# function that computes RSS curves from SH coefficients (used by function true_pred_arrays)
# (RSS = degree amplitudes: square root of the sum of the squared coefficients of all orders of each degree n; used by true_pred_lat_lon_t_arrays and pred_lat_lon_t_arrays_real)

def RSS_from_cilm(cilm):
    xv, yv, coeff_retrieved = triangle_plot_params(cilm)

    Nmax = cilm.shape[1] - 1

    RSS = np.zeros([Nmax + 1, ])

    # compute degree amplitudes (Root-sum-of-squares):
    for n in range(Nmax + 1):  # loop over degrees from 0 to Nmax
        RSS[n] = np.sqrt(np.sum(np.square(coeff_retrieved[n, Nmax - n:Nmax + n + 1])))

    return RSS

#####

# read in true_array, pred_array data from file in data_dir_02 folder and transform to lat-lon-t data and other arrays needed for plotting:
# (used by test_model_03; file_true_pred_arrays = file with the model predictions written by ftra.true_pred_arrays (incl. group 'spatial_grid'), year = e.g. '2020_1', file_out = output file for plotting)

def true_pred_lat_lon_t_arrays(file_true_pred_arrays, year, file_out):
    # read in true and pred. array data (written by function true_pred_arrays in train_model_02.py)
    with h5py.File(file_true_pred_arrays, "r") as f:  # "r" means: read only
        group_year = f[year]
        pred_array = group_year['pred_array'][:, :, :, :]
        true_array = group_year['true_array'][:, :, :, :]
        numt = group_year.attrs['numt']
        DOY_axis = group_year.attrs['DOY_axis'][:]
        P = f['spatial_grid'].attrs['P']
        dim_global = f['spatial_grid'].attrs['dim_global']
        lats_global = f['spatial_grid'].attrs['lats_global'][:]

    dim_lon_base = dim_global - 2 * P  # number of pixels within 0...360 longitude span

    pred_array = pred_array / v.norm_factor_target
    true_array = true_array / v.norm_factor_target

    # in case the grid is global, SH coefficients will be retrieved from lat-lon grids later. Pre-compute variables needed for that, which are independent of particular samples:
    if v.extent == 'global':
        # 1. Precompute Legendre matrix P_legendre of shape (n_lats, Nmax_orig+1, Nmax_orig+1) (not to be confused with the number of padding pixels P)
        P_legendre = Legendre_pol(v.Nmax_orig,lats_global)  # Note: uses default '4pi' normalization and csphase=1 to match pyshtools defaults

        # 2. Precompute Pseudo-Inverse matrices for latitude inversion
        # Run ONCE in Part 1 alongside Legendre_pol
        P_inv_list = []
        for m in range(v.Nmax_orig + 1):
            P_m = P_legendre[:, m:, m]  # Shape: (dim_global, Nmax_orig + 1 - m)
            P_inv_m = np.linalg.pinv(P_m)  # Shape: (Nmax_orig + 1 - m, dim_global)
            P_inv_list.append(P_inv_m)

    ### SUM OF COMPONENTS ###

    # transpose to get (dim x dim x dim) lat-lon-t arrays:
    pred_array_lat_lon_t = samp_row_col_2_lat_lon_t(np.sum(pred_array, axis=3), v.sampling)
    true_array_lat_lon_t = samp_row_col_2_lat_lon_t(np.sum(true_array, axis=3), v.sampling)

    # interpolate along time axis to retrieve back the original sampling along the time axis => dim x dim x numt
    pred_array_lat_lon_t = interp_t_dim2numt(pred_array_lat_lon_t, numt)
    true_array_lat_lon_t = interp_t_dim2numt(true_array_lat_lon_t, numt)

    # if lat-lon arrays are regional, fill them up to a global grid:
    if v.extent == 'regional':  # in this case, dim = dim_regional
        pred_array_lat_lon_t = lat_lon_t_reg_to_global(file_true_pred_arrays, pred_array_lat_lon_t)  # dim_global x dim_global x numt
        true_array_lat_lon_t = lat_lon_t_reg_to_global(file_true_pred_arrays, true_array_lat_lon_t)

    # cut the pixels padded along the longitude axis again => retrieve global grid with 0 to 360 degrees longitude axis
    pred_array_lat_lon_t = pred_array_lat_lon_t[:, P:P+dim_lon_base, :] # dim_global x dim_global - 2 * P x  numt
    true_array_lat_lon_t = true_array_lat_lon_t[:, P:P+dim_lon_base, :]

    # compute RMS signals and errors along individual coordinate directions, for sum of signal components:
    # (have dim_global samples along lat and lon directions, and numt samples along t direction)
    RMS_pred_signal_lat, RMS_pred_signal_lon, RMS_pred_signal_t = fhlp.RMS_along_dim(pred_array_lat_lon_t)
    RMS_true_signal_lat, RMS_true_signal_lon, RMS_true_signal_t = fhlp.RMS_along_dim(true_array_lat_lon_t)
    RMS_error_lat, RMS_error_lon, RMS_error_t = fhlp.RMS_along_dim(pred_array_lat_lon_t - true_array_lat_lon_t)

    # write RMS vectors for sum of signal components as datasets to hdf5 file:
    with h5py.File(file_out, "a") as f:
        group_year = f.create_group(year)
        subgroup_sum = group_year.create_group('sum')

        subgroup_sum.create_dataset('RMS_pred_signal_lat', dtype=float, data=RMS_pred_signal_lat)
        subgroup_sum.create_dataset('RMS_pred_signal_lon', dtype=float, data=RMS_pred_signal_lon)
        subgroup_sum.create_dataset('RMS_pred_signal_t', dtype=float, data=RMS_pred_signal_t)

        subgroup_sum.create_dataset('RMS_true_signal_lat', dtype=float, data=RMS_true_signal_lat)
        subgroup_sum.create_dataset('RMS_true_signal_lon', dtype=float, data=RMS_true_signal_lon)
        subgroup_sum.create_dataset('RMS_true_signal_t', dtype=float, data=RMS_true_signal_t)

        subgroup_sum.create_dataset('RMS_error_lat', dtype=float, data=RMS_error_lat)
        subgroup_sum.create_dataset('RMS_error_lon', dtype=float, data=RMS_error_lon)
        subgroup_sum.create_dataset('RMS_error_t', dtype=float, data=RMS_error_t)

    # compute degree amplitude (root sum of squares) vector for the sum of the signal components as function of time index and SH degree:
    if v.extent == 'global':  # only attempt to convert spatial grid to SH coefficients if the grid is of global extent
        RSS_pred_signal_t_n = np.zeros([numt, v.Nmax_orig + 1])
        RSS_true_signal_t_n = np.zeros([numt, v.Nmax_orig + 1])
        RSS_error_t_n = np.zeros([numt, v.Nmax_orig + 1])

        for t_idx in range(numt):  # loop over time indices

            # compute SH coeff. for predicted sum of signals:
            cilm_pred = grid_2_cilm(pred_array_lat_lon_t[:, :, t_idx], P_inv_list) # retrieve SH coefficients back from rectangular (un-padded) grid
            RSS_pred_signal_t_n[t_idx, :] = RSS_from_cilm(cilm_pred)

            # compute SH coeff. for true sum of signals:
            cilm_true = grid_2_cilm(true_array_lat_lon_t[:, :, t_idx], P_inv_list)
            RSS_true_signal_t_n[t_idx, :] = RSS_from_cilm(cilm_true)

            RSS_error_t_n[t_idx, :] = RSS_from_cilm(cilm_pred - cilm_true)

        with h5py.File(file_out, "a") as f:
            group_year = f[year]
            subgroup_sum = group_year['sum']
            subgroup_sum.create_dataset('RSS_pred_signal_t_n', dtype=float, data=RSS_pred_signal_t_n)
            subgroup_sum.create_dataset('RSS_true_signal_t_n', dtype=float, data=RSS_true_signal_t_n)
            subgroup_sum.create_dataset('RSS_error_t_n', dtype=float, data=RSS_error_t_n)

    ### INDIVIDUAL SIGNAL COMPONENTS ###

    # loop over components:
    for comp in range(v.num_comp):
        # transpose to get (dim x dim x dim) lat-lon-t arrays:
        pred_array_lat_lon_t = samp_row_col_2_lat_lon_t(pred_array[:, :, :, comp], v.sampling)
        true_array_lat_lon_t = samp_row_col_2_lat_lon_t(true_array[:, :, :, comp], v.sampling)

        # interpolate along time axis to retrieve back the original sampling along the time axis => dim x dim x numt
        pred_array_lat_lon_t = interp_t_dim2numt(pred_array_lat_lon_t, numt)
        true_array_lat_lon_t = interp_t_dim2numt(true_array_lat_lon_t, numt)

        # if lat-lon arrays are regional, fill them up to a global grid:
        if v.extent == 'regional':  # in this case, dim = dim_regional
            pred_array_lat_lon_t = lat_lon_t_reg_to_global(file_true_pred_arrays, pred_array_lat_lon_t)  # dim_global x dim_global x numt
            true_array_lat_lon_t = lat_lon_t_reg_to_global(file_true_pred_arrays, true_array_lat_lon_t)

        # cut the pixels padded along the longitude axis again => retrieve global grid with 0 to 360 degrees longitude axis
        pred_array_lat_lon_t = pred_array_lat_lon_t[:, P:P+dim_lon_base, :]  # dim_global x dim_global - 2 * P x  numt
        true_array_lat_lon_t = true_array_lat_lon_t[:, P:P+dim_lon_base, :]

        # compute RMS signals and errors along individual coordinate directions:
        # (have dim_global samples along lat and lon directions, and numt samples along t direction)
        RMS_pred_signal_lat, RMS_pred_signal_lon, RMS_pred_signal_t = fhlp.RMS_along_dim(pred_array_lat_lon_t)
        RMS_true_signal_lat, RMS_true_signal_lon, RMS_true_signal_t = fhlp.RMS_along_dim(true_array_lat_lon_t)
        RMS_error_lat, RMS_error_lon, RMS_error_t = fhlp.RMS_along_dim(pred_array_lat_lon_t - true_array_lat_lon_t)

        # write lat-lon-t arrays to hdf5 files
        print('write predicted ' + v.components[comp] + ' data to hdf5 file ' + file_out + '...')
        with h5py.File(file_out, "a") as f:  # "a" means: read/write file if exists, create otherwise
            group_year = f[year]
            subgroup_comp = group_year.create_group(v.components[comp])

            subgroup_comp.create_dataset('pred_signal_lat_lon_t', dtype=float, data=pred_array_lat_lon_t)
            subgroup_comp.create_dataset('true_signal_lat_lon_t', dtype=float, data=true_array_lat_lon_t)

            subgroup_comp.create_dataset('RMS_pred_signal_lat', dtype=float, data=RMS_pred_signal_lat)
            subgroup_comp.create_dataset('RMS_pred_signal_lon', dtype=float, data=RMS_pred_signal_lon)
            subgroup_comp.create_dataset('RMS_pred_signal_t', dtype=float, data=RMS_pred_signal_t)

            subgroup_comp.create_dataset('RMS_true_signal_lat', dtype=float, data=RMS_true_signal_lat)
            subgroup_comp.create_dataset('RMS_true_signal_lon', dtype=float, data=RMS_true_signal_lon)
            subgroup_comp.create_dataset('RMS_true_signal_t', dtype=float, data=RMS_true_signal_t)

            subgroup_comp.create_dataset('RMS_error_lat', dtype=float, data=RMS_error_lat)
            subgroup_comp.create_dataset('RMS_error_lon', dtype=float, data=RMS_error_lon)
            subgroup_comp.create_dataset('RMS_error_t', dtype=float, data=RMS_error_t)

        if v.extent == 'global':  # only attempt to convert spatial grid to SH coefficients if the grid is of global extent

            # compute degree amplitude (root sum of squares) vector for the individual signal components as function of time index and SH degree:
            RSS_pred_signal_t_n = np.zeros([numt, v.Nmax_orig + 1])
            RSS_true_signal_t_n = np.zeros([numt, v.Nmax_orig + 1])
            RSS_error_t_n = np.zeros([numt, v.Nmax_orig + 1])

            # compute SH coefficients of individual signal components as function of time index, SH degree and order:
            pred_signal_t_n_m = np.zeros([numt, v.Nmax_orig + 1, 2 * v.Nmax_orig + 1])
            true_signal_t_n_m = np.zeros([numt, v.Nmax_orig + 1, 2 * v.Nmax_orig + 1])

            for t_idx in range(numt):  # loop over time indices
                # compute SH coeff. for predicted signal component:
                cilm_pred = grid_2_cilm(pred_array_lat_lon_t[:, :, t_idx],P_inv_list)  # retrieve SH coefficients back from rectangular (un-padded) grid
                xv, yv, coeff_pred = triangle_plot_params(cilm_pred)
                RSS_pred_signal_t_n[t_idx, :] = RSS_from_cilm(cilm_pred)

                # compute SH coeff. for true sum of signals:
                cilm_true = grid_2_cilm(true_array_lat_lon_t[:, :, t_idx],P_inv_list)  # retrieve SH coefficients back from rectangular (un-padded) grid
                xv, yv, coeff_true = triangle_plot_params(cilm_true)
                RSS_true_signal_t_n[t_idx, :] = RSS_from_cilm(cilm_true)

                RSS_error_t_n[t_idx, :] = RSS_from_cilm(cilm_pred - cilm_true)

                pred_signal_t_n_m[t_idx, :, :] = coeff_pred
                true_signal_t_n_m[t_idx, :, :] = coeff_true

            print('write predicted ' + v.components[comp] + ' data to hdf5 file ' + file_out + '...')
            with h5py.File(file_out, "a") as f:  # "a" means: read/write file if exists, create otherwise
                group_year = f[year]
                subgroup_comp = group_year[v.components[comp]]

                subgroup_comp.create_dataset('RSS_pred_signal_t_n', dtype=float, data=RSS_pred_signal_t_n)
                subgroup_comp.create_dataset('RSS_true_signal_t_n', dtype=float, data=RSS_true_signal_t_n)
                subgroup_comp.create_dataset('RSS_error_t_n', dtype=float, data=RSS_error_t_n)

                subgroup_comp.create_dataset('pred_signal_t_n_m', dtype=float, data=pred_signal_t_n_m)
                subgroup_comp.create_dataset('true_signal_t_n_m', dtype=float, data=true_signal_t_n_m)
    # write numt and DOY_axis to group "year", as attributes
    with h5py.File(file_out, "a") as f:  # "a" means: read/write file if exists, create otherwise
        group_year = f[year]
        group_year.attrs['numt'] = numt  # number of original time steps in that year (before interpolation to dim steps)
        group_year.attrs['DOY_axis'] = DOY_axis  # time axis in DOY (giving the DOY of the middle/reference points of each time period)

    # write out structure of newly created hdf5 file:
    print('Done with writing lat-lon-t data for year ' + year + ' to hdf5 file!')

#####


# this is the real data equivalent to the function true_pred_lat_lon_t_arrays (no true arrays available for real data)
# read in pred_array data and transform to lat-lon-t data and other arrays needed for plotting:

def pred_lat_lon_t_arrays_real(file_pred_arrays, year, file_out):
    # read in pred. array data (written by function pred_arrays_real)
    with h5py.File(file_pred_arrays, "r") as f:
        group_year = f[year]
        pred_array = group_year['pred_array'][:, :, :, :] # samp - row - col - comp
        true_sum = group_year['true_sum'][:, :, :, :] # samp - row - col - 1
        DOY_axis = group_year.attrs['DOY_axis'][:] # DOY axis of original given data in that year

    with h5py.File(file_out,"r") as f:
        P = f['spatial_grid'].attrs['P']
        lats_global = f['spatial_grid'].attrs['lats_global'][:]
        dim_global = f['spatial_grid'].attrs['dim_global']

    dim_lon_base = dim_global - 2 * P  # number of pixels within 0...360 longitude span

    pred_array = pred_array / v.norm_factor_target
    true_sum = true_sum / v.norm_factor_input

    # in case the grid is global, SH coefficients will be retrieved from lat-lon grids later. Pre-compute variables needed for that, which are independent of particular samples:
    if v.extent == 'global':
        # 1. Precompute Legendre matrix P_legendre of shape (n_lats, Nmax_orig+1, Nmax_orig+1) (not to be confused with the number of padding pixels P)
        P_legendre = Legendre_pol(v.Nmax_orig,lats_global)  # Note: uses default '4pi' normalization and csphase=1 to match pyshtools defaults

        # 2. Precompute Pseudo-Inverse matrices for latitude inversion
        # Run ONCE in Part 1 alongside Legendre_pol
        P_inv_list = []
        for m in range(v.Nmax_orig + 1):
            P_m = P_legendre[:, m:, m]  # Shape: (dim_global, Nmax_orig + 1 - m)
            P_inv_m = np.linalg.pinv(P_m)  # Shape: (Nmax_orig + 1 - m, dim_global)
            P_inv_list.append(P_inv_m)

    ### SUM OF COMPONENTS ###

    # transpose to get (dim x dim x dim) lat-lon-t arrays:
    pred_array_lat_lon_t = samp_row_col_2_lat_lon_t(np.sum(pred_array, axis=3), v.sampling)
    true_sum_lat_lon_t = samp_row_col_2_lat_lon_t(np.squeeze(true_sum), v.sampling)

    # interpolation along time only needed if using lat-t or t-lon sampling (otherwise, no interpolation was performed):
    # interpolation should be done to get from "dim" time steps to the original ones (DOY_axis)
    if (v.sampling == 'lat_t' or v.sampling == 't_lon'):
        pred_array_lat_lon_t = interp_t_dim2numt_real(pred_array_lat_lon_t, DOY_axis,int(year))
        true_sum_lat_lon_t = interp_t_dim2numt_real(true_sum_lat_lon_t, DOY_axis,int(year))

    # if lat-lon arrays are regional, fill them up to a global grid (file_out is used here, as it contains the group 'spatial_grid', in contrast to file_datasets):
    if v.extent == 'regional':  # in this case, dim = dim_regional
        pred_array_lat_lon_t = lat_lon_t_reg_to_global(file_out, pred_array_lat_lon_t)  # dim_global x dim_global x numt
        true_sum_lat_lon_t = lat_lon_t_reg_to_global(file_out, true_sum_lat_lon_t)

    # cut the pixels padded along the longitude axis again => retrieve global grid with 0 to 360 degrees longitude axis
    pred_array_lat_lon_t = pred_array_lat_lon_t[:, P:P+dim_lon_base, :] # dim_global x dim_global - 2 * P x  numt
    true_sum_lat_lon_t = true_sum_lat_lon_t[:, P:P+dim_lon_base, :]

    numt = pred_array_lat_lon_t.shape[2] # number of time steps in that year (needed for global and regional grids)

    # compute RMS signals and errors along individual coordinate directions, for sum of signal components:
    # (have dim_global samples along lat and lon directions, and numt samples along t direction)
    RMS_pred_signal_lat, RMS_pred_signal_lon, RMS_pred_signal_t = fhlp.RMS_along_dim(pred_array_lat_lon_t)
    RMS_true_signal_lat, RMS_true_signal_lon, RMS_true_signal_t = fhlp.RMS_along_dim(true_sum_lat_lon_t)
    RMS_error_lat, RMS_error_lon, RMS_error_t = fhlp.RMS_along_dim(pred_array_lat_lon_t - true_sum_lat_lon_t)

    # write RMS vectors for sum of signal components as datasets to hdf5 file:
    with h5py.File(file_out, "a") as f:
        group_year = f.create_group(year)
        subgroup_sum = group_year.create_group('sum')

        subgroup_sum.create_dataset('true_signal_lat_lon_t', dtype=float, data=true_sum_lat_lon_t)

        subgroup_sum.create_dataset('RMS_pred_signal_lat', dtype=float, data=RMS_pred_signal_lat)
        subgroup_sum.create_dataset('RMS_pred_signal_lon', dtype=float, data=RMS_pred_signal_lon)
        subgroup_sum.create_dataset('RMS_pred_signal_t', dtype=float, data=RMS_pred_signal_t)

        subgroup_sum.create_dataset('RMS_true_signal_lat', dtype=float, data=RMS_true_signal_lat)
        subgroup_sum.create_dataset('RMS_true_signal_lon', dtype=float, data=RMS_true_signal_lon)
        subgroup_sum.create_dataset('RMS_true_signal_t', dtype=float, data=RMS_true_signal_t)

        subgroup_sum.create_dataset('RMS_error_lat', dtype=float, data=RMS_error_lat)
        subgroup_sum.create_dataset('RMS_error_lon', dtype=float, data=RMS_error_lon)
        subgroup_sum.create_dataset('RMS_error_t', dtype=float, data=RMS_error_t)

    # compute degree amplitude (root sum of squares) vector for the sum of the signal components as function of time index and SH degree:
    if v.extent == 'global':  # only attempt to convert spatial grid to SH coefficients if the grid is of global extent

        RSS_pred_signal_t_n = np.zeros([numt, v.Nmax_orig + 1])
        RSS_true_signal_t_n = np.zeros([numt, v.Nmax_orig + 1])
        RSS_error_t_n = np.zeros([numt, v.Nmax_orig + 1])

        for t_idx in range(numt):  # loop over time indices

            # compute SH coeff. for predicted sum of signals:
            cilm_pred = grid_2_cilm(pred_array_lat_lon_t[:, :, t_idx],P_inv_list)  # retrieve SH coefficients back from rectangular (un-padded) grid
            RSS_pred_signal_t_n[t_idx, :] = RSS_from_cilm(cilm_pred)

            # compute SH coeff. for true sum of signals:
            cilm_true = grid_2_cilm(true_sum_lat_lon_t[:, :, t_idx], P_inv_list)
            RSS_true_signal_t_n[t_idx, :] = RSS_from_cilm(cilm_true)

            RSS_error_t_n[t_idx, :] = RSS_from_cilm(cilm_pred - cilm_true)

        with h5py.File(file_out, "a") as f:
            group_year = f[year]
            subgroup_sum = group_year['sum']
            subgroup_sum.create_dataset('RSS_pred_signal_t_n', dtype=float, data=RSS_pred_signal_t_n)
            subgroup_sum.create_dataset('RSS_true_signal_t_n', dtype=float, data=RSS_true_signal_t_n)
            subgroup_sum.create_dataset('RSS_error_t_n', dtype=float, data=RSS_error_t_n)

    ### INDIVIDUAL SIGNAL COMPONENTS (only predicted data in real data case) ###

    # loop over components:
    for comp in range(v.num_comp):
        # transpose to get (dim x dim x dim) lat-lon-t arrays:
        pred_array_lat_lon_t = samp_row_col_2_lat_lon_t(pred_array[:, :, :, comp], v.sampling)

        # interpolation along time only needed if using lat-t or t-lon sampling (otherwise, no interpolation was performed):
        # interpolation should be done to get from "dim" time steps to the original ones
        if (v.sampling == 'lat_t' or v.sampling == 't_lon'):
            pred_array_lat_lon_t = interp_t_dim2numt_real(pred_array_lat_lon_t, DOY_axis, int(year))

        # if lat-lon arrays are regional, fill them up to a global grid:
        if v.extent == 'regional':  # in this case, dim = dim_regional
            pred_array_lat_lon_t = lat_lon_t_reg_to_global(file_out, pred_array_lat_lon_t)  # dim_global x dim_global x numt

        # cut the pixels padded along the longitude axis again => retrieve global grid with 0 to 360 degrees longitude axis
        pred_array_lat_lon_t = pred_array_lat_lon_t[:, P:P+dim_lon_base, :]  # dim_global x dim_global - 2 * P x  numt

        # compute RMS signals and errors along individual coordinate directions:
        # (have dim_global samples along lat and lon directions, and numt samples along t direction)
        RMS_pred_signal_lat, RMS_pred_signal_lon, RMS_pred_signal_t = fhlp.RMS_along_dim(pred_array_lat_lon_t)

        # write lat-lon-t arrays to hdf5 files
        print('write predicted ' + v.components[comp] + ' data to hdf5 file ' + file_out + '...')
        with h5py.File(file_out, "a") as f:  # "a" means: read/write file if exists, create otherwise
            group_year = f[year]
            subgroup_comp = group_year.create_group(v.components[comp])

            subgroup_comp.create_dataset('pred_signal_lat_lon_t', dtype=float, data=pred_array_lat_lon_t)

            subgroup_comp.create_dataset('RMS_pred_signal_lat', dtype=float, data=RMS_pred_signal_lat)
            subgroup_comp.create_dataset('RMS_pred_signal_lon', dtype=float, data=RMS_pred_signal_lon)
            subgroup_comp.create_dataset('RMS_pred_signal_t', dtype=float, data=RMS_pred_signal_t)

        if v.extent == 'global':  # only attempt to convert spatial grid to SH coefficients if the grid is of global extent

            # compute degree amplitude (root sum of squares) vector for the individual signal components as function of time index and SH degree:
            RSS_pred_signal_t_n = np.zeros([numt, v.Nmax_orig + 1])

            # compute SH coefficients of individual signal components as function of time index, SH degree and order:
            pred_signal_t_n_m = np.zeros([numt, v.Nmax_orig + 1, 2 * v.Nmax_orig + 1])

            for t_idx in range(numt):  # loop over time indices
                # compute SH coeff. for predicted signal component:
                cilm_pred = grid_2_cilm(pred_array_lat_lon_t[:, :, t_idx],P_inv_list)  # retrieve SH coefficients back from rectangular (un-padded) grid
                xv, yv, coeff_pred = triangle_plot_params(cilm_pred)
                RSS_pred_signal_t_n[t_idx, :] = RSS_from_cilm(cilm_pred)

                pred_signal_t_n_m[t_idx, :, :] = coeff_pred

            print('write predicted ' + v.components[comp] + ' data to hdf5 file ' + file_out + '...')
            with h5py.File(file_out, "a") as f:  # "a" means: read/write file if exists, create otherwise
                group_year = f[year]
                subgroup_comp = group_year[v.components[comp]]
                subgroup_comp.create_dataset('RSS_pred_signal_t_n', dtype=float, data=RSS_pred_signal_t_n)
                subgroup_comp.create_dataset('pred_signal_t_n_m', dtype=float, data=pred_signal_t_n_m)

    # write numt and DOY_axis to group "year", as attributes
    with h5py.File(file_out, "a") as f:  # "a" means: read/write file if exists, create otherwise
        group_year = f[year]
        group_year.attrs['numt'] = numt  # number of original time steps in that year (before interpolation to dim steps)
        group_year.attrs['DOY_axis'] = DOY_axis  # time axis in DOY (giving the DOY of the middle/reference points of each time period)

    # write out structure of newly created hdf5 file:
    print('Done with writing lat-lon-t data for year ' + year + ' to hdf5 file!')

#####

# function that converts a samp-row-col array to a lat-lon-t-array

def samp_row_col_2_lat_lon_t(samp_row_col, sampling):
    if sampling == 'lat_lon':
        lat_lon_t = np.transpose(samp_row_col, (1, 2, 0))
    elif sampling == 'lat_t':
        lat_lon_t = np.transpose(samp_row_col, (1, 0, 2))
    elif sampling == 't_lon':
        lat_lon_t = np.transpose(samp_row_col, (0, 2, 1))

    return lat_lon_t

#####

# function that interpolates a dim x dim x dim lat-lon-t array along the time direction
# to obtain a dim x dim x numt array (used by function true_pred_arrays)
# (inverse of the time interpolation in create_training_data_01: dim time steps spanning 0...numt -> numt time steps 0...numt-1; used by true_pred_lat_lon_t_arrays)

def interp_t_dim2numt(lat_lon_t, numt):
    tvec_numt = np.arange(numt)
    tvec_dim = np.linspace(0, numt, num=v.dim)

    lat_lon_t_new = np.zeros([v.dim, v.dim, numt])

    # interpolate 1-d time series for all spatial grid points:
    for lat in range(v.dim):
        for lon in range(v.dim):
            ts = lat_lon_t[lat, lon, :]

            valid = np.isfinite(ts) # indices where the time series is not NaN (the first v.num_inp_channels - 1 entries are NaN)
            lat_lon_t_new[lat, lon, :] = np.interp(tvec_numt, tvec_dim[valid], ts[valid])  # shape: dim x dim x numt

    return lat_lon_t_new

#####

# function similar to interp_t_dim2numt, but using the more exact interpolation method used for real data
# (inverse of the time interpolation in create_input_data_real_01a for lat_t or t_lon sampling: dim time steps spanning 0...numdays -> time points DOY_axis)

def interp_t_dim2numt_real(lat_lon_t, DOY_axis,year):
    tvec_orig = DOY_axis
    tvec_dim = np.linspace(0, numdays_in_year(year), num=v.dim)

    lat_lon_t_new = np.zeros([v.dim, v.dim, len(tvec_orig)])

    # interpolate 1-d time series for all spatial grid points:
    for lat in range(v.dim):
        for lon in range(v.dim):
            ts = lat_lon_t[lat, lon, :]

            valid = np.isfinite(ts) # indices where the time series is not NaN (the first v.num_inp_channels - 1 entries are NaN)
            lat_lon_t_new[lat, lon, :] = np.interp(tvec_orig, tvec_dim[valid], ts[valid])  # shape: dim x dim x len(tvec_orig)

    return lat_lon_t_new

#####

# function that converts a lat-lon-t array from regional to global (fill up with NaN values, such that the pixels outside of the region
# are ignored in the RMS values computed with fhlp.rms (nanmean) and are not shown in the spatial plots),
# using the infos given by the file containing the input-target pairs (used by function true_pred_arrays)
# (file_datasets can be any hdf5 file containing the group 'spatial_grid'; used by true_pred_lat_lon_t_arrays and pred_lat_lon_t_arrays_real)

def lat_lon_t_reg_to_global(file_datasets, lat_lon_t_regional):
    with h5py.File(file_datasets, "r") as f:
        group = f['spatial_grid']
        lats_global = group.attrs['lats_global'][:]
        lons_global = group.attrs['lons_global'][:]
        dim_global = group.attrs['dim_global']
        lats_regional = group.attrs['lats_regional'][:]
        lons_regional = group.attrs['lons_regional'][:]

    numt = lat_lon_t_regional.shape[2]

    lat_lon_t_global = np.full([dim_global, dim_global, numt], np.nan)

    lat_idx_0 = np.where(lats_global == lats_regional[0])[0][0]
    lat_idx_1 = np.where(lats_global == lats_regional[-1])[0][0]

    lon_idx_0 = np.where(lons_global == lons_regional[0])[0][0]
    lon_idx_1 = np.where(lons_global == lons_regional[-1])[0][0]

    lat_lon_t_global[lat_idx_0:lat_idx_1 + 1, lon_idx_0:lon_idx_1 + 1, :] = lat_lon_t_regional

    return lat_lon_t_global

#####

# function that reads in a file of SH coefficients, and outputs the DOY of the reference period and the synthesized square lat-lon grid
# (used by create_input_data_real_01a for the real data; the maximum degree of the file must match P_legendre, i.e. v.Nmax_real)

def read_file(folder,file,dim_lon_base,P,P_legendre,lat_idx_min_new=None,lat_idx_max_new=None,lon_idx_min_new=None,lon_idx_max_new=None):
    # extract time stamp from filename:
    t_from, t_to = fhlp.extract_time_window(file)

    middle = t_from + (t_to - t_from) / 2 # reference point in time is the middle of the time interval

    # count the decimal number of days elapsed since 01.01. 00:00 of the respective year
    DOY = float(middle.strftime('%j')) - 1.0 + float(middle.strftime('%H')) / 24.0  # j = day of the year, H = hour of the day

    cilm, gm, r0 = pysh.shio.read_icgem_gfc(folder + file)  # read in SH coefficients

    # cilm = cilm_Gauss(cilm, v.Nmax_flt)  # Gauss filtering -> skip this in the real data case for now

    if v.unit == 'EWH':
        cilm = cilm_2_EWH(cilm)  # convert to EWH

    # expand SH coefficients to dim_global x dim_global grid (0...360 degree grid plus P padding pixels on each side):
    grid_0_360 = cilm_2_grid(cilm, P_legendre,dim_lon_base)  # expand SH coefficients to dim_global x dim_lon_base grid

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

    return lat_lon_square, DOY

#####

# function that determines the number of days in a specific year

def numdays_in_year(year):
    numdays = pd.Timestamp(year, 12, 31).dayofyear
    return numdays

#####

# function that precomputes Associated Legendre Functions for static latitude coordinates
# Nmax: maximum SH degree
# latitudes: vector of latitudes in degrees
# P_legendre: array of shape (dim,Nmax+1,Nmax+1). P_legendre(lat_idx,l,m) contains plm(l,m) for each latitude value latitudes(lat_idx)

def Legendre_pol(Nmax, latitudes):
    dim = latitudes.shape[0]

    z = np.sin(np.radians(latitudes))
    P_legendre = np.zeros((dim, Nmax + 1, Nmax + 1))

    for i in range(dim):  # loop through latitudes
        P_legendre[i] = pysh.legendre.legendre(Nmax, z[i], normalization='4pi',
                                               csphase=1)  # computes plm(l,m) -> Nmax+1 x Nmax+1 array

    return P_legendre

#####

# function that evaluates SH harmonics on lats_global, lons_base array (global grid with no padding)
# cilm: array of shape (2, Nmax+1, Nmax+1)
# P_legendre: array precomputed with function Legendre_pol, of shape (n_lats, Nmax+1, Nmax+1)
# dim_lon_base is the number of pixels along the longitude axis. It is assumed that the longitude axis is defined by lons_base = np.linspace(0.0, 360.0, dim_lon_base, endpoint=False)

def cilm_2_grid(cilm, P_legendre, dim_lon_base):
    Nmax = cilm.shape[1] - 1
    n_lats = P_legendre.shape[0]

    # 1. Sum over degree l for each order m and latitude i
    # C_lm * P_lm(lat) -> A_m(lat),  S_lm * P_lm(lat) -> B_m(lat)
    A = np.einsum('lm, ilm -> im', cilm[0], P_legendre)  # shape: (n_lats, Nmax+1)
    B = np.einsum('lm, ilm -> im', cilm[1], P_legendre)  # shape: (n_lats, Nmax+1)

    # 2. Assemble complex Fourier coefficients for numpy irfft
    n_freq = dim_lon_base // 2 + 1
    F = np.zeros((n_lats, n_freq), dtype=complex)

    # m = 0 term
    F[:, 0] = A[:, 0] * dim_lon_base

    # m > 0 terms: Z_m = (A_m - i*B_m)
    F[:, 1:Nmax + 1] = (A[:, 1:Nmax + 1] - 1j * B[:, 1:Nmax + 1]) * (0.5 * dim_lon_base)

    # 3. Inverse Real FFT along longitudes (axis=1)
    grid_0_360 = np.fft.irfft(F, n=dim_lon_base, axis=1)

    return grid_0_360

#####

# function that reconstructs SH coefficients from a given rectangular lats_global, lons_base global array (global grid with no padding)
# it should be the exact inverse of cilm_2_grid (1e-14 reconstruction error)
# grid_0_360 : 2D array of shape (dim_global, dim_lon_base)
# P_inv_list : list of precomputed pseudo-inverse matrices

def grid_2_cilm(grid_0_360, P_inv_list):
    dim_lat, dim_lon_base = grid_0_360.shape
    Nmax = len(P_inv_list) - 1

    # 1. Forward RFFT along longitudes
    fft_vals = np.fft.rfft(grid_0_360,axis=1) / dim_lon_base  # assume lons_base = np.linspace(0.0, 360.0, dim_lon_base, endpoint=False)

    # 2. Extract true cosine (A_m) and sine (B_m) amplitudes
    A_m = np.zeros((dim_lat, Nmax + 1))
    B_m = np.zeros((dim_lat, Nmax + 1))

    # m = 0 component
    A_m[:, 0] = np.real(fft_vals[:, 0])

    # m > 0 components (multiply by 2 to get full Fourier amplitude)
    A_m[:, 1:Nmax + 1] = 2.0 * np.real(fft_vals[:, 1:Nmax + 1])
    B_m[:, 1:Nmax + 1] = -2.0 * np.imag(fft_vals[:, 1:Nmax + 1])

    # 3. Exact inversion over latitudes using precomputed pseudo-inverses
    coeffs = np.zeros((2, Nmax + 1, Nmax + 1))
    for m in range(Nmax + 1):
        P_inv_m = P_inv_list[m]  # Shape: (Nmax + 1 - m, dim_lat)
        coeffs[0, m:, m] = P_inv_m @ A_m[:, m]
        coeffs[1, m:, m] = P_inv_m @ B_m[:, m]

    return coeffs
