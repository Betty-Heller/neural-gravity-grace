#!/usr/bin/env python3

### functions that create plots and their helper functions ###

# python package imports:
import numpy as np
import h5py
import matplotlib.pyplot as plt
import pandas as pd
import cartopy.crs as ccrs
import matplotlib.ticker as mticker
from itertools import combinations
import itertools
import os

# import functions:
import functions.functions_helper as fhlp

# import global variables:
import variables as v

#####

# function creating a 3-panel plot showing the rms-averaged signals and errors along 2 of the axes latitude, longitude and time, as a function of the remaining axis
# (for the simulated test year, group <test_year>_1 of file_prediction (written by fdat.true_pred_lat_lon_t_arrays); pred_type = 'signal' or 'error'; fixed y-axis range interval)

def rms_lat_lon_t_plot(file_prediction, filename, colors_components, pred_type, subplot_label):
    interval = [0, 0.1]

    labels_fontsize = 16
    ticklabels_fontsize = 14

    numdays = pd.Timestamp(int(v.test_year), 12, 31).dayofyear  # number of days in the considered year

    # extract DOY_axis from group "year" of file_prediction
    with h5py.File(file_prediction, "r") as f:
        group_year = f[v.test_year + '_1']
        DOY_axis = group_year.attrs['DOY_axis'][:]

    # extract lons_base, lats_global from group "spatial_grid" of file_prediction
    with h5py.File(file_prediction, "r") as f:
        group = f['spatial_grid']
        lons_base = group.attrs['lons_base'][:]
        lats_global = group.attrs['lats_global'][:]

    # distinguish whether prediction errors or the predicted signals will be plotted along the true signals:
    if pred_type == 'error':
        RMS_str = 'RMS_error'
        line_style = ':'
    elif pred_type == 'signal':
        RMS_str = 'RMS_pred_signal'
        line_style = '--'

    fig, axs = plt.subplots(1, 3, figsize=(15, 5))

    ### "RMS as function of latitude" plot: ###

    # subplot 1: RMS_lat
    plt.subplot(131)

    # loop over components:
    for comp in range(len(v.components)):
        # extract RMS vectors for individual components from hdf5 file:
        with h5py.File(file_prediction, "r") as f:
            subgroup_comp = f[v.test_year + '_1/' + v.components[comp]]
            RMS_true = subgroup_comp['RMS_true_signal_lat'][:]
            RMS_pred = subgroup_comp[RMS_str + '_lat'][:]

        plt.plot(lats_global, RMS_true, '-', color=colors_components[comp], label='true ' + v.components[comp])
        plt.plot(lats_global, RMS_pred, line_style, color=colors_components[comp],
                 label='pred. ' + pred_type + ' ' + v.components[comp])

    plt.xlabel('latitude in °', fontsize=labels_fontsize)
    plt.ylabel('m EWH', fontsize=labels_fontsize)
    plt.ylim(interval)
    plt.xlim([-90, 90])
    plt.xticks(fontsize=ticklabels_fontsize)
    plt.yticks(fontsize=ticklabels_fontsize)
    plt.grid()

    ### "RMS as function of longitude" plot: ###

    # subplot 2: RMS_lon
    plt.subplot(132)

    # loop over components:
    for comp in range(len(v.components)):
        # extract RMS vectors for individual components from hdf5 file:
        with h5py.File(file_prediction, "r") as f:
            subgroup_comp = f[v.test_year + '_1/' + v.components[comp]]
            RMS_true = subgroup_comp['RMS_true_signal_lon'][:]
            RMS_pred = subgroup_comp[RMS_str + '_lon'][:]

        plt.plot(lons_base, RMS_true, '-', color=colors_components[comp], label='true ' + v.components[comp])
        plt.plot(lons_base, RMS_pred, line_style, color=colors_components[comp],
                 label='pred. ' + pred_type + ' ' + v.components[comp])

    plt.xlabel('longitude in °', fontsize=labels_fontsize)
    plt.ylabel('m EWH', fontsize=labels_fontsize)
    plt.xticks(fontsize=ticklabels_fontsize)
    plt.yticks(fontsize=ticklabels_fontsize)
    plt.ylim(interval)
    plt.xlim([0, 360])
    plt.grid()

    ### "RMS as function of time" plot: ###

    # subplot 3: RMS_t
    plt.subplot(133)

    # loop over components:
    for comp in range(len(v.components)):
        # extract RMS vectors for individual components from hdf5 file:
        with h5py.File(file_prediction, "r") as f:
            subgroup_comp = f[v.test_year + '_1/' + v.components[comp]]
            RMS_true = subgroup_comp['RMS_true_signal_t'][:]
            RMS_pred = subgroup_comp[RMS_str + '_t'][:]

        plt.plot(DOY_axis, RMS_true, '-', color=colors_components[comp], label='true ' + v.components[comp])
        plt.plot(DOY_axis, RMS_pred, line_style, color=colors_components[comp],
                 label='pred. ' + pred_type + ' ' + v.components[comp])

    plt.xlabel('DOY in ' + v.test_year, fontsize=labels_fontsize)
    plt.ylabel('m EWH', fontsize=labels_fontsize)
    plt.xticks(fontsize=ticklabels_fontsize)
    plt.yticks(fontsize=ticklabels_fontsize)
    plt.xlim([1, numdays])
    plt.ylim(interval)
    plt.grid()

    if pred_type == 'signal':
        plt.suptitle(subplot_label + ' RMS of true and predicted signals in lat, lon and t direction', fontsize=18)
    elif pred_type == 'error':
        plt.suptitle(subplot_label + ' RMS of true signal and prediction error in lat, lon and t direction',
                     fontsize=18)

    # introduce enough distance between the subplots:
    plt.tight_layout()

    fig.subplots_adjust(bottom=0.25)
    plt.legend(bbox_to_anchor=(-0.75, -0.25), loc='upper center', ncol=4, fontsize=labels_fontsize)

    plt.savefig(filename, bbox_inches='tight')
    plt.close()

#####

# function similar to rms_lat_lon_t_plot, but for real data (where no truth for individual components is available)
# ("true sum" = real GRACE/GRACE-FO input data; the plot is skipped if the file filename already exists)

def rms_lat_lon_t_plot_real(file_prediction, filename, colors_components, subplot_label,test_year):

    if os.path.exists(filename):
        return print('Plot already present: ' + filename)

    interval = [0, 0.1]

    labels_fontsize = 16
    ticklabels_fontsize = 14

    numdays = pd.Timestamp(int(test_year), 12, 31).dayofyear  # number of days in the considered year

    # extract DOY_axis from group "year" of file_prediction
    with h5py.File(file_prediction, "r") as f:
        group_year = f[test_year]
        DOY_axis = group_year.attrs['DOY_axis'][:]

    # extract lons_base, lats_global from group "spatial_grid" of file_prediction
    with h5py.File(file_prediction, "r") as f:
        group = f['spatial_grid']
        lons_base = group.attrs['lons_base'][:]
        lats_global = group.attrs['lats_global'][:]

    fig, axs = plt.subplots(1, 3, figsize=(15, 5))

    ### "RMS as function of latitude" plot: ###

    # subplot 1: RMS_lat
    plt.subplot(131)

    # plot true and predicted sum:
    with h5py.File(file_prediction, "r") as f:
        subgroup_sum = f[test_year + '/sum']
        RMS_true = subgroup_sum['RMS_true_signal_lat'][:]
        RMS_pred = subgroup_sum['RMS_pred_signal_lat'][:]
        RMS_error = subgroup_sum['RMS_error_lat'][:]
        plt.plot(lats_global, RMS_true, '-', color='black', label='true sum')
        plt.plot(lats_global, RMS_pred, '--', color='black', label='predicted sum')
        plt.plot(lats_global, RMS_error, ':', color='black', label='error on sum')

    # loop over components:
    for comp in range(len(v.components)):
        # extract RMS vectors for individual components from hdf5 file:
        with h5py.File(file_prediction, "r") as f:
            subgroup_comp = f[test_year + '/' + v.components[comp]]
            RMS_pred = subgroup_comp['RMS_pred_signal_lat'][:]

        plt.plot(lats_global, RMS_pred, '--', color=colors_components[comp],label='predicted ' + v.components[comp])

    plt.xlabel('latitude in °', fontsize=labels_fontsize)
    plt.ylabel('m EWH', fontsize=labels_fontsize)
    plt.ylim(interval)
    plt.xlim([-90, 90])
    plt.xticks(fontsize=ticklabels_fontsize)
    plt.yticks(fontsize=ticklabels_fontsize)
    plt.grid()

    ### "RMS as function of longitude" plot: ###

    # subplot 2: RMS_lon
    plt.subplot(132)

    # plot true and predicted sum:
    with h5py.File(file_prediction, "r") as f:
        subgroup_sum = f[test_year + '/sum']
        RMS_true = subgroup_sum['RMS_true_signal_lon'][:]
        RMS_pred = subgroup_sum['RMS_pred_signal_lon'][:]
        RMS_error = subgroup_sum['RMS_error_lon'][:]
        plt.plot(lons_base, RMS_true, '-', color='black', label='true sum')
        plt.plot(lons_base, RMS_pred, '--', color='black', label='predicted sum')
        plt.plot(lons_base, RMS_error, ':', color='black', label='error on sum')

    # loop over components:
    for comp in range(len(v.components)):
        # extract RMS vectors for individual components from hdf5 file:
        with h5py.File(file_prediction, "r") as f:
            subgroup_comp = f[test_year + '/' + v.components[comp]]
            RMS_pred = subgroup_comp['RMS_pred_signal_lon'][:]

        plt.plot(lons_base, RMS_pred, '--', color=colors_components[comp],label='predicted ' + v.components[comp])

    plt.xlabel('longitude in °', fontsize=labels_fontsize)
    plt.ylabel('m EWH', fontsize=labels_fontsize)
    plt.xticks(fontsize=ticklabels_fontsize)
    plt.yticks(fontsize=ticklabels_fontsize)
    plt.ylim(interval)
    plt.xlim([0, 360])
    plt.grid()

    ### "RMS as function of time" plot: ###

    # subplot 3: RMS_t
    plt.subplot(133)

    # plot true and predicted sum:
    with h5py.File(file_prediction, "r") as f:
        subgroup_sum = f[test_year + '/sum']
        RMS_true = subgroup_sum['RMS_true_signal_t'][:]
        RMS_pred = subgroup_sum['RMS_pred_signal_t'][:]
        RMS_error = subgroup_sum['RMS_error_t'][:]
        plt.plot(DOY_axis, RMS_true, '-', color='black', label='true sum')
        plt.plot(DOY_axis, RMS_pred, '--', color='black', label='predicted sum')
        plt.plot(DOY_axis, RMS_error, ':', color='black', label='error on sum')

    # loop over components:
    for comp in range(len(v.components)):
        # extract RMS vectors for individual components from hdf5 file:
        with h5py.File(file_prediction, "r") as f:
            subgroup_comp = f[test_year + '/' + v.components[comp]]
            RMS_pred = subgroup_comp['RMS_pred_signal_t'][:]

        plt.plot(DOY_axis, RMS_pred, '--', color=colors_components[comp],label='predicted ' + v.components[comp])

    plt.xlabel('DOY in ' + str(test_year), fontsize=labels_fontsize)
    plt.ylabel('m EWH', fontsize=labels_fontsize)
    plt.xticks(fontsize=ticklabels_fontsize)
    plt.yticks(fontsize=ticklabels_fontsize)
    plt.xlim([1, numdays])
    plt.ylim(interval)
    plt.grid()

    plt.suptitle(subplot_label + ' RMS of predicted signals in lat, lon and t direction', fontsize=18)

    # introduce enough distance between the subplots:
    plt.tight_layout()

    fig.subplots_adjust(bottom=0.25)
    plt.legend(bbox_to_anchor=(-0.75, -0.25), loc='upper center', ncol=4, fontsize=labels_fontsize)

    plt.savefig(filename, bbox_inches='tight')
    plt.close()


#####

# function similar to rms_lat_lon_t_plot, but showing the relative errors as function of latitude, longitude and time

def relative_rms_error_lat_lon_t_plot(file_prediction, filename, colors_components, subplot_label):
    interval = [0, 2]

    labels_fontsize = 16
    ticklabels_fontsize = 14

    numdays = pd.Timestamp(int(v.test_year), 12, 31).dayofyear  # number of days in the considered year

    # extract DOY_axis from group "year" of file_prediction
    with h5py.File(file_prediction, "r") as f:
        group_year = f[v.test_year + '_1']
        DOY_axis = group_year.attrs['DOY_axis'][:]

    # extract lons_base, lats_global from group "spatial_grid" of file_prediction
    with h5py.File(file_prediction, "r") as f:
        group = f['spatial_grid']
        lons_base = group.attrs['lons_base'][:]
        lats_global = group.attrs['lats_global'][:]

    line_style = '-'

    fig, axs = plt.subplots(1, 3, figsize=(15, 5))

    ### "RMS as function of latitude" plot: ###

    # subplot 1: RMS_lat
    plt.subplot(131)

    # loop over components:
    for comp in range(len(v.components)):
        # extract RMS vectors for individual components from hdf5 file:
        with h5py.File(file_prediction, "r") as f:
            subgroup_comp = f[v.test_year + '_1/' + v.components[comp]]
            RMS_true = subgroup_comp['RMS_true_signal_lat'][:]
            RMS_pred = subgroup_comp['RMS_error_lat'][:]

        plt.plot(lats_global, RMS_pred / RMS_true, line_style, color=colors_components[comp])
        plt.axhline(y=1, color='k', linestyle='--')

    plt.xlabel('latitude in °', fontsize=labels_fontsize)
    plt.ylabel('RMS error / RMS signal', fontsize=labels_fontsize)
    plt.ylim(interval)
    plt.xlim([-90, 90])
    plt.xticks(fontsize=ticklabels_fontsize)
    plt.yticks(fontsize=ticklabels_fontsize)
    plt.grid()

    ### "RMS as function of longitude" plot: ###

    # subplot 2: RMS_lon
    plt.subplot(132)

    # loop over components:
    for comp in range(len(v.components)):
        # extract RMS vectors for individual components from hdf5 file:
        with h5py.File(file_prediction, "r") as f:
            subgroup_comp = f[v.test_year + '_1/' + v.components[comp]]
            RMS_true = subgroup_comp['RMS_true_signal_lon'][:]
            RMS_pred = subgroup_comp['RMS_error_lon'][:]

        plt.plot(lons_base, RMS_pred / RMS_true, line_style, color=colors_components[comp])
        plt.axhline(y=1, color='k', linestyle='--')

    plt.xlabel('longitude in °', fontsize=labels_fontsize)
    plt.ylabel('RMS error / RMS signal', fontsize=labels_fontsize)
    plt.xticks(fontsize=ticklabels_fontsize)
    plt.yticks(fontsize=ticklabels_fontsize)
    plt.ylim(interval)
    plt.xlim([0, 360])
    plt.grid()

    ### "RMS as function of time" plot: ###

    # subplot 3: RMS_t
    plt.subplot(133)

    # loop over components:
    for comp in range(len(v.components)):
        # extract RMS vectors for individual components from hdf5 file:
        with h5py.File(file_prediction, "r") as f:
            subgroup_comp = f[v.test_year + '_1/' + v.components[comp]]
            RMS_true = subgroup_comp['RMS_true_signal_t'][:]
            RMS_pred = subgroup_comp['RMS_error_t'][:]

        plt.plot(DOY_axis, RMS_pred / RMS_true, line_style, color=colors_components[comp],
                 label=v.components[comp] + ' (RMS error/RMS signal=' + '%.2f' % (fhlp.rms(RMS_pred) / fhlp.rms(RMS_true)) + ')')
        plt.axhline(y=1, color='k', linestyle='--')

    plt.xlabel('DOY in ' + v.test_year, fontsize=labels_fontsize)
    plt.ylabel('RMS error / RMS signal', fontsize=labels_fontsize)
    plt.xticks(fontsize=ticklabels_fontsize)
    plt.yticks(fontsize=ticklabels_fontsize)
    plt.xlim([1, numdays])
    plt.ylim(interval)
    plt.grid()

    plt.suptitle(subplot_label + ' relative RMS prediction error in lat, lon and t direction', fontsize=18)

    # introduce enough distance between the subplots:
    plt.tight_layout()

    fig.subplots_adjust(bottom=0.25)
    plt.legend(bbox_to_anchor=(-0.75, -0.25), loc='upper center', ncol=2, fontsize=labels_fontsize)

    plt.savefig(filename, bbox_inches='tight')
    plt.close()
#####

# function creating a degree amplitude plot, showing the root sum of squares (RSS) values of signals and errors as function of spherical harmonic degree
# (for one time step time_idx; only degrees up to Nmax (defined below) are shown; fixed y-axis range y_range)

def RSS_n_plot(file_prediction, filename, colors_components, time_idx, pred_type, subplot_label):
    Nmax = 120
    y_range = [1e-5, 1e-1]

    labels_fontsize = 16
    ticklabels_fontsize = 14

    # distinguish whether prediction errors or the predicted signals will be plotted along the true signals:
    if pred_type == 'error':
        RMS_str = 'RSS_error'
        line_style = ':'
    elif pred_type == 'signal':
        RMS_str = 'RSS_pred_signal'
        line_style = '--'

    plt.figure()

    for comp in range(len(v.components)):
        with h5py.File(file_prediction, "r") as f:
            subgroup_comp = f[v.test_year + '_1/' + v.components[comp]]
            RSS_true_n = subgroup_comp['RSS_true_signal_t_n'][time_idx, :]
            plt.plot(RSS_true_n, '-', color=colors_components[comp], label='true ' + v.components[comp])
            RSS_pred_n = subgroup_comp[RMS_str + '_t_n'][time_idx, :]
            plt.plot(RSS_pred_n, line_style, color=colors_components[comp],
                     label='pred. ' + pred_type + ' ' + v.components[comp])

    # further plotting specifications:
    plt.grid()
    plt.yscale("log")  # plot on logarithmic scale
    plt.xlabel('SH degree', fontsize=labels_fontsize)
    plt.xlim([0, Nmax])
    plt.ylabel('EWH in m', fontsize=labels_fontsize)
    plt.ylim(y_range)
    plt.legend(bbox_to_anchor=(1, -0.15), loc='upper right', ncol=2, fontsize=labels_fontsize)
    plt.xticks(fontsize=ticklabels_fontsize)
    plt.yticks(fontsize=ticklabels_fontsize)

    plt.gca().text(8, 5e-2, subplot_label, fontsize=18, va='top', ha='left')

    if pred_type == 'signal':
        plt.title('RSS of true and predicted signals for time step ' + str(time_idx))
    elif pred_type == 'error':
        plt.title('RSS of true signal and prediction error for time step ' + str(time_idx))

    plt.savefig(filename, bbox_inches='tight')
    plt.close()

#####

# similar to function RSS_n_plot, but for real data (where no truth for individual components is present)
# ("true sum" = real GRACE/GRACE-FO input data; the plot is skipped if the file filename already exists)

def RSS_n_plot_real(file_prediction, filename, colors_components, time_idx, subplot_label,test_year):

    if os.path.exists(filename):
        return print('Plot already present: ' + filename)

    Nmax = 120
    y_range = [1e-5, 1e-1]

    labels_fontsize = 16
    ticklabels_fontsize = 14


    plt.figure()

    # true and predicted sum:
    with h5py.File(file_prediction, "r") as f:
        subgroup_comp = f[test_year + '/sum']
        RSS_true_n = subgroup_comp['RSS_true_signal_t_n'][time_idx, :]
        plt.plot(RSS_true_n, '-', color='black', label='true sum')
        RSS_pred_n = subgroup_comp['RSS_pred_signal_t_n'][time_idx, :]
        plt.plot(RSS_pred_n, '--', color='black',label='predicted sum')

    # predicted components:
    for comp in range(len(v.components)):
        with h5py.File(file_prediction, "r") as f:
            subgroup_comp = f[test_year + '/' + v.components[comp]]
            RSS_pred_n = subgroup_comp['RSS_pred_signal_t_n'][time_idx, :]
            plt.plot(RSS_pred_n, '--', color=colors_components[comp],label='predicted ' + v.components[comp])

    # further plotting specifications:
    plt.grid()
    plt.yscale("log")  # plot on logarithmic scale
    plt.xlabel('SH degree', fontsize=labels_fontsize)
    plt.xlim([0, Nmax])
    plt.ylabel('EWH in m', fontsize=labels_fontsize)
    plt.ylim(y_range)
    plt.legend(bbox_to_anchor=(1, -0.15), loc='upper right', ncol=2, fontsize=labels_fontsize)
    plt.xticks(fontsize=ticklabels_fontsize)
    plt.yticks(fontsize=ticklabels_fontsize)

    plt.gca().text(8, 5e-2, subplot_label, fontsize=18, va='top', ha='left')

    plt.title('RSS of predicted signals for time step ' + str(time_idx))

    plt.savefig(filename, bbox_inches='tight')
    plt.close()


#####

# function creating spatial plots of signals and errors for a fixed point in time
# (rows: true signals, predicted signals, prediction errors; columns: individual components and their sum; Robinson projection, fixed color range)

def spatial_plots(file_prediction, filename, time_idx):
    fontsize_titles = 20
    fontsize_colorbar = 16
    fontsize_cbar_ticks = 12

    vmin = -0.1
    vmax = 0.1
    deltav = 0.05
    vmin_err = -0.1
    vmax_err = 0.1
    deltav_err = 0.05

    # extract lons_base, lats_global from group "spatial_grid" of file_prediction
    with h5py.File(file_prediction, "r") as f:
        group = f['spatial_grid']
        lons_base = group.attrs['lons_base'][:]
        lats_global = group.attrs['lats_global'][:]

    # global (dim_global x dim_global - 2*P) grid (latitudes x longitudes 0...360 degrees, without padding)
    lonsGeoid, latsGeoid = np.meshgrid(lons_base, lats_global)

    numlats = lats_global.shape[0]
    numlons = lons_base.shape[0]

    # extract predicted and true coordinate grids from hdf5 file for the selected time point:
    lat_lon_pred = np.zeros([numlats, numlons, v.num_comp])
    lat_lon_true = np.zeros([numlats, numlons, v.num_comp])
    for comp in range(v.num_comp):
        with h5py.File(file_prediction, "r") as f:
            subgroup_comp = f[v.test_year + '_1/' + v.components[comp]]
            lat_lon_pred[:, :, comp] = subgroup_comp['pred_signal_lat_lon_t'][:, :, time_idx]
            lat_lon_true[:, :, comp] = subgroup_comp['true_signal_lat_lon_t'][:, :, time_idx]

    # colorbar range specifications for signal:
    #CNT_LINES = np.linspace(vmin, vmax, 101)  # if we want more discrete colors, we need to increase the 101 number.
    #norm = mpl.colors.Normalize(vmax=vmax, vmin=vmin)

    # number of panels per row:
    ncol = v.num_comp + 1

    fig = plt.figure(figsize=(4 * ncol, 8))

    ### true component signals (first row of panels): ###
    for comp in range(v.num_comp):
        ax = fig.add_subplot(3, ncol, comp + 1, projection=ccrs.Robinson(central_longitude=0))
        #im = ax.contourf(lonsGeoid, latsGeoid, lat_lon_true[:, :, comp], CNT_LINES, transform=ccrs.PlateCarree(),
        #                 cmap=plt.get_cmap('bwr'), extend="both", norm=norm)
        im = ax.pcolormesh(lonsGeoid, latsGeoid, lat_lon_true[:, :, comp],transform=ccrs.PlateCarree(),cmap=plt.get_cmap('bwr'),vmin=vmin,vmax=vmax)
        gl = ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
        gl.bottom_labels = False
        gl.right_labels = False
        gl.xlocator = mticker.FixedLocator([-180, -90, 0, 90, 180])
        gl.ylocator = mticker.FixedLocator([-90, -45, 0, 45, 90])
        gl.xlabel_style = {'size': 7}
        gl.ylabel_style = {'size': 7}
        ax.coastlines(resolution="110m")
        plt.title('true ' + v.components[comp], fontsize=fontsize_titles)

    ### true sum of components (first row of panels): ###
    ax = fig.add_subplot(3, ncol, ncol, projection=ccrs.Robinson(central_longitude=0))
    #im = ax.contourf(lonsGeoid, latsGeoid, np.sum(lat_lon_true, axis=2), CNT_LINES, transform=ccrs.PlateCarree(),
    #                 cmap=plt.get_cmap('bwr'), extend="both", norm=norm)
    im = ax.pcolormesh(lonsGeoid, latsGeoid, np.sum(lat_lon_true, axis=2),transform=ccrs.PlateCarree(),cmap=plt.get_cmap('bwr'),vmin=vmin,vmax=vmax)
    gl = ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    gl.bottom_labels = False
    gl.right_labels = False
    gl.xlocator = mticker.FixedLocator([-180, -90, 0, 90, 180])
    gl.ylocator = mticker.FixedLocator([-90, -45, 0, 45, 90])
    gl.xlabel_style = {'size': 7}
    gl.ylabel_style = {'size': 7}
    ax.coastlines(resolution="110m")
    plt.title('true ' + '+'.join(v.components), fontsize=fontsize_titles)

    ### colorbar for first row of panels: ###
    cbar = plt.colorbar(im, fraction=0.035, pad=0.04, ax=ax,extend='both')
    ticks = np.arange(vmin, vmax + deltav, deltav)
    cbar.set_ticks(ticks)
    cbar.set_label(label=v.unit + " (m)", size=fontsize_colorbar)
    cbar.ax.tick_params(labelsize=fontsize_cbar_ticks)

    ### predicted component signals (second row of panels): ###
    for comp in range(v.num_comp):
        ax = fig.add_subplot(3, ncol, ncol + comp + 1, projection=ccrs.Robinson(central_longitude=0))
        #im = ax.contourf(lonsGeoid, latsGeoid, lat_lon_pred[:, :, comp], CNT_LINES, transform=ccrs.PlateCarree(),
        #                 cmap=plt.get_cmap('bwr'), extend="both", norm=norm)
        im = ax.pcolormesh(lonsGeoid, latsGeoid, lat_lon_pred[:, :, comp],transform=ccrs.PlateCarree(),cmap=plt.get_cmap('bwr'),vmin=vmin,vmax=vmax)
        gl = ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
        gl.bottom_labels = False
        gl.right_labels = False
        gl.xlocator = mticker.FixedLocator([-180, -90, 0, 90, 180])
        gl.ylocator = mticker.FixedLocator([-90, -45, 0, 45, 90])
        gl.xlabel_style = {'size': 7}
        gl.ylabel_style = {'size': 7}
        ax.coastlines(resolution="110m")
        plt.title('predicted ' + v.components[comp], fontsize=fontsize_titles)

    ### predicted sum of components (second row of panels): ###
    ax = fig.add_subplot(3, ncol, 2 * ncol, projection=ccrs.Robinson(central_longitude=0))
    #im = ax.contourf(lonsGeoid, latsGeoid, np.sum(lat_lon_pred, axis=2), CNT_LINES, transform=ccrs.PlateCarree(),
    #                 cmap=plt.get_cmap('bwr'), extend="both", norm=norm)
    im = ax.pcolormesh(lonsGeoid, latsGeoid, np.sum(lat_lon_pred, axis=2),transform=ccrs.PlateCarree(),cmap=plt.get_cmap('bwr'),vmin=vmin,vmax=vmax)
    gl = ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    gl.bottom_labels = False
    gl.right_labels = False
    gl.xlocator = mticker.FixedLocator([-180, -90, 0, 90, 180])
    gl.ylocator = mticker.FixedLocator([-90, -45, 0, 45, 90])
    gl.xlabel_style = {'size': 7}
    gl.ylabel_style = {'size': 7}
    ax.coastlines(resolution="110m")
    plt.title('predicted ' + '+'.join(v.components), fontsize=fontsize_titles)

    ### colorbar for second row of panels: ###
    cbar = plt.colorbar(im, fraction=0.035, pad=0.04, ax=ax, extend='both')
    ticks = np.arange(vmin, vmax + deltav, deltav)
    cbar.set_ticks(ticks)
    cbar.set_label(label=v.unit + " (m)", size=fontsize_colorbar)
    cbar.ax.tick_params(labelsize=fontsize_cbar_ticks)

    # colorbar range specifications for error:
    #CNT_LINES = np.linspace(vmin_err, vmax_err,
    #                        101)  # if we want more descrete colors, we need to increase the 101 number.
    #norm = mpl.colors.Normalize(vmax=vmax_err, vmin=vmin_err)

    ### component prediction errors (third row of panels): ###
    for comp in range(v.num_comp):
        ax = fig.add_subplot(3, ncol, 2 * ncol + comp + 1, projection=ccrs.Robinson(central_longitude=0))
        #im = ax.contourf(lonsGeoid, latsGeoid, lat_lon_pred[:, :, comp] - lat_lon_true[:, :, comp], CNT_LINES,
        #                 transform=ccrs.PlateCarree(), cmap=plt.get_cmap('bwr'), extend="both", norm=norm)
        im = ax.pcolormesh(lonsGeoid, latsGeoid, lat_lon_pred[:, :, comp] - lat_lon_true[:, :, comp],transform=ccrs.PlateCarree(),cmap=plt.get_cmap('bwr'),vmin=vmin_err,vmax=vmax_err)
        gl = ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
        gl.bottom_labels = False
        gl.right_labels = False
        gl.xlocator = mticker.FixedLocator([-180, -90, 0, 90, 180])
        gl.ylocator = mticker.FixedLocator([-90, -45, 0, 45, 90])
        gl.xlabel_style = {'size': 7}
        gl.ylabel_style = {'size': 7}
        ax.coastlines(resolution="110m")
        plt.title('error ' + v.components[comp], fontsize=fontsize_titles)

    ### sum prediction errors (third row of panels): ###
    ax = fig.add_subplot(3, ncol, 3 * ncol, projection=ccrs.Robinson(central_longitude=0))
    #im = ax.contourf(lonsGeoid, latsGeoid, np.sum(lat_lon_pred, axis=2) - np.sum(lat_lon_true, axis=2), CNT_LINES,
    #                 transform=ccrs.PlateCarree(), cmap=plt.get_cmap('bwr'), extend="both", norm=norm)
    im = ax.pcolormesh(lonsGeoid, latsGeoid, np.sum(lat_lon_pred, axis=2) - np.sum(lat_lon_true, axis=2),transform=ccrs.PlateCarree(),cmap=plt.get_cmap('bwr'),vmin=vmin_err,vmax=vmax_err)
    gl = ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    gl.bottom_labels = False
    gl.right_labels = False
    gl.xlocator = mticker.FixedLocator([-180, -90, 0, 90, 180])
    gl.ylocator = mticker.FixedLocator([-90, -45, 0, 45, 90])
    gl.xlabel_style = {'size': 7}
    gl.ylabel_style = {'size': 7}
    ax.coastlines(resolution="110m")
    plt.title('error ' + '+'.join(v.components), fontsize=fontsize_titles)

    ### colorbar for third row of panels: ###
    cbar = plt.colorbar(im, fraction=0.035, pad=0.04, ax=ax,extend='both')
    ticks = np.arange(vmin_err, vmax_err + deltav_err, deltav_err)
    cbar.set_ticks(ticks)
    cbar.set_label(label=v.unit + " (m)", size=fontsize_colorbar)
    cbar.ax.tick_params(labelsize=fontsize_cbar_ticks)

    plt.suptitle('time step: ' + str(time_idx))

    plt.tight_layout()

    plt.savefig(filename)
    plt.close()

#####

# function similar to spatial_plots, but for real data results:
# (first row: only the real data input ("true" sum), as no truth for the individual components is available; second row: predicted components and their sum;
#  third row: difference between the sum of the predicted components and the input; the plot is skipped if the file filename already exists)

def spatial_plots_real(file_prediction, filename, time_idx,test_year):

    if os.path.exists(filename):
        return print('Plot already present: ' + filename)

    fontsize_titles = 20
    fontsize_colorbar = 16
    fontsize_cbar_ticks = 12

    vmin = -0.1
    vmax = 0.1
    deltav = 0.05
    vmin_err = -0.1
    vmax_err = 0.1
    deltav_err = 0.05

    # extract lons_base, lats_global from group "spatial_grid" of file_prediction
    with h5py.File(file_prediction, "r") as f:
        group = f['spatial_grid']
        lons_base = group.attrs['lons_base'][:]
        lats_global = group.attrs['lats_global'][:]

    # global (dim_global x dim_global - 2*P) grid (latitudes x longitudes 0...360 degrees, without padding)
    lonsGeoid, latsGeoid = np.meshgrid(lons_base, lats_global)

    numlats = lats_global.shape[0]
    numlons = lons_base.shape[0]

    # extract predicted coordinate grids from hdf5 file for the selected time point:
    lat_lon_pred = np.zeros([numlats, numlons, v.num_comp])
    for comp in range(v.num_comp):
        with h5py.File(file_prediction, "r") as f:
            subgroup_comp = f[test_year + '/' + v.components[comp]]
            lat_lon_pred[:, :, comp] = subgroup_comp['pred_signal_lat_lon_t'][:, :, time_idx]

    with h5py.File(file_prediction, "r") as f:
        subgroup_sum = f[test_year + '/sum']
        true_sum_lat_lon_t = subgroup_sum['true_signal_lat_lon_t'][:,:,time_idx]


    # colorbar range specifications for signal:
    #CNT_LINES = np.linspace(vmin, vmax, 101)  # if we want more discrete colors, we need to increase the 101 number.
    #norm = mpl.colors.Normalize(vmax=vmax, vmin=vmin)

    # number of panels per row:
    ncol = v.num_comp + 1

    fig = plt.figure(figsize=(4 * ncol, 8))

    ### true sum of components (first row of panels): ###
    ax = fig.add_subplot(3, ncol, ncol, projection=ccrs.Robinson(central_longitude=0))
    #im = ax.contourf(lonsGeoid, latsGeoid, true_sum_lat_lon_t, CNT_LINES, transform=ccrs.PlateCarree(),
    #                 cmap=plt.get_cmap('bwr'), extend="both", norm=norm)
    im = ax.pcolormesh(lonsGeoid, latsGeoid, true_sum_lat_lon_t,transform=ccrs.PlateCarree(),cmap=plt.get_cmap('bwr'),vmin=vmin,vmax=vmax)
    gl = ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    gl.bottom_labels = False
    gl.right_labels = False
    gl.xlocator = mticker.FixedLocator([-180, -90, 0, 90, 180])
    gl.ylocator = mticker.FixedLocator([-90, -45, 0, 45, 90])
    gl.xlabel_style = {'size': 7}
    gl.ylabel_style = {'size': 7}
    ax.coastlines(resolution="110m")
    plt.title('true ' + '+'.join(v.components), fontsize=fontsize_titles)

    ### colorbar for first row of panels: ###
    cbar = plt.colorbar(im, fraction=0.035, pad=0.04, ax=ax,extend='both')
    ticks = np.arange(vmin, vmax + deltav, deltav)
    cbar.set_ticks(ticks)
    cbar.set_label(label=v.unit + " (m)", size=fontsize_colorbar)
    cbar.ax.tick_params(labelsize=fontsize_cbar_ticks)

    ### predicted component signals (second row of panels): ###
    for comp in range(v.num_comp):
        ax = fig.add_subplot(3, ncol, ncol + comp + 1, projection=ccrs.Robinson(central_longitude=0))
        #im = ax.contourf(lonsGeoid, latsGeoid, lat_lon_pred[:, :, comp], CNT_LINES, transform=ccrs.PlateCarree(),
        #                 cmap=plt.get_cmap('bwr'), extend="both", norm=norm)
        im = ax.pcolormesh(lonsGeoid, latsGeoid, lat_lon_pred[:, :, comp],transform=ccrs.PlateCarree(),cmap=plt.get_cmap('bwr'),vmin=vmin,vmax=vmax)
        gl = ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
        gl.bottom_labels = False
        gl.right_labels = False
        gl.xlocator = mticker.FixedLocator([-180, -90, 0, 90, 180])
        gl.ylocator = mticker.FixedLocator([-90, -45, 0, 45, 90])
        gl.xlabel_style = {'size': 7}
        gl.ylabel_style = {'size': 7}
        ax.coastlines(resolution="110m")
        plt.title('predicted ' + v.components[comp], fontsize=fontsize_titles)

    ### predicted sum of components (second row of panels): ###
    ax = fig.add_subplot(3, ncol, 2 * ncol, projection=ccrs.Robinson(central_longitude=0))
    #im = ax.contourf(lonsGeoid, latsGeoid, np.sum(lat_lon_pred, axis=2), CNT_LINES, transform=ccrs.PlateCarree(),
    #                 cmap=plt.get_cmap('bwr'), extend="both", norm=norm)
    im = ax.pcolormesh(lonsGeoid, latsGeoid, np.sum(lat_lon_pred, axis=2),transform=ccrs.PlateCarree(),cmap=plt.get_cmap('bwr'),vmin=vmin,vmax=vmax)
    gl = ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    gl.bottom_labels = False
    gl.right_labels = False
    gl.xlocator = mticker.FixedLocator([-180, -90, 0, 90, 180])
    gl.ylocator = mticker.FixedLocator([-90, -45, 0, 45, 90])
    gl.xlabel_style = {'size': 7}
    gl.ylabel_style = {'size': 7}
    ax.coastlines(resolution="110m")
    plt.title('predicted ' + '+'.join(v.components), fontsize=fontsize_titles)

    ### colorbar for second row of panels: ###
    cbar = plt.colorbar(im, fraction=0.035, pad=0.04, ax=ax,extend='both')
    ticks = np.arange(vmin, vmax + deltav, deltav)
    cbar.set_ticks(ticks)
    cbar.set_label(label=v.unit + " (m)", size=fontsize_colorbar)
    cbar.ax.tick_params(labelsize=fontsize_cbar_ticks)

    # colorbar range specifications for error:
    #CNT_LINES = np.linspace(vmin_err, vmax_err,
    #                        101)  # if we want more descrete colors, we need to increase the 101 number.
    #norm = mpl.colors.Normalize(vmax=vmax_err, vmin=vmin_err)

    ### sum prediction errors (third row of panels): ###
    ax = fig.add_subplot(3, ncol, 3 * ncol, projection=ccrs.Robinson(central_longitude=0))
    #im = ax.contourf(lonsGeoid, latsGeoid, np.sum(lat_lon_pred, axis=2) - true_sum_lat_lon_t, CNT_LINES,
    #                 transform=ccrs.PlateCarree(), cmap=plt.get_cmap('bwr'), extend="both", norm=norm)
    im = ax.pcolormesh(lonsGeoid, latsGeoid, np.sum(lat_lon_pred, axis=2) - true_sum_lat_lon_t, transform=ccrs.PlateCarree(),cmap=plt.get_cmap('bwr'),vmin=vmin_err,vmax=vmax_err)
    gl = ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    gl.bottom_labels = False
    gl.right_labels = False
    gl.xlocator = mticker.FixedLocator([-180, -90, 0, 90, 180])
    gl.ylocator = mticker.FixedLocator([-90, -45, 0, 45, 90])
    gl.xlabel_style = {'size': 7}
    gl.ylabel_style = {'size': 7}
    ax.coastlines(resolution="110m")
    plt.title('error ' + '+'.join(v.components), fontsize=fontsize_titles)

    ### colorbar for third row of panels: ###
    cbar = plt.colorbar(im, fraction=0.035, pad=0.04, ax=ax,extend='both')
    ticks = np.arange(vmin_err, vmax_err + deltav_err, deltav_err)
    cbar.set_ticks(ticks)
    cbar.set_label(label=v.unit + " (m)", size=fontsize_colorbar)
    cbar.ax.tick_params(labelsize=fontsize_cbar_ticks)

    plt.suptitle('time step: ' + str(time_idx))

    plt.tight_layout()

    plt.savefig(filename)
    plt.close()


#####

# function creating a plot showing the rms-averaged prediction errors of single components or sums of multiple components

def rms_errors_combinations(file_prediction, filename, num_comp_list, subplot_label):
    labels_fontsize = 16
    ticklabels_fontsize = 14

    # construct all combinations of "num_comp" components:
    combination_list = []

    for num_comp in num_comp_list:
        combination_list.append(list(combinations(v.components, num_comp)))

    combination_list = fhlp.flatten_list(combination_list)

    # compute RMS errors of individual components and of sum of components (all combinations):
    rms_error_absolute = []  # error in m EWH

    for combination in combination_list:
        comp_errors = []

        for comp in combination:
            with h5py.File(file_prediction, "r") as f:
                subgroup_comp = f[v.test_year + '_1/' + comp]
                pred_signal_lat_lon_t = subgroup_comp['pred_signal_lat_lon_t'][:, :, :]
                true_signal_lat_lon_t = subgroup_comp['true_signal_lat_lon_t'][:, :, :]

            comp_errors.append(pred_signal_lat_lon_t - true_signal_lat_lon_t)

        rms_of_error_sum = fhlp.rms(sum(comp_errors))
        rms_error_absolute.append(rms_of_error_sum)

    components_delta = ['Δ' + comp for comp in v.components]
    combination_list_delta = []
    for num_comp in num_comp_list:
        combination_list_delta.append(list(combinations(components_delta, num_comp)))
    combination_list_delta = fhlp.flatten_list(combination_list_delta)

    x_axis_entries = []
    for comb in combination_list_delta:
        x_axis_entries.append('+'.join(list(itertools.chain(comb))))

    # Plot absolute RMS errors of individual components and sum of combinations (in m EWH):
    plt.figure(figsize=(len(combination_list) * 2, 5))
    plt.plot(range(len(combination_list)), rms_error_absolute, '.', markersize=15)
    plt.xticks(range(len(combination_list)), x_axis_entries, fontsize=ticklabels_fontsize)
    plt.ylabel('RMS error in m EWH', fontsize=labels_fontsize)
    plt.title('Absolute RMS errors')
    plt.grid()
    plt.ylim([0, 0.01])
    plt.xlim([-0.5, len(combination_list) - 0.5])
    plt.yticks(fontsize=ticklabels_fontsize)
    plt.gca().text(-0.3, 0.0093, subplot_label, fontsize=20, va='top', ha='left')

    plt.savefig(filename)
    plt.close()

#####

# function similar to rms_errors_combinations, but showing normalized errors
# (RMS of the sum of the component errors divided by the sum of the RMS errors of the components)

def normalized_rms_errors_combinations(file_prediction, filename, num_comp_list, subplot_label):
    labels_fontsize = 16
    ticklabels_fontsize = 14

    # construct all combinations of "num_comp" components:
    combination_list = []

    for num_comp in num_comp_list:
        combination_list.append(list(combinations(v.components, num_comp)))

    combination_list = fhlp.flatten_list(combination_list)

    # compute RMS errors of individual components and of sum of components (all combinations):
    rms_error_normalized = []
    # error between 0 (sum of components correctly predicted / errors are assignment errors)
    # and 1 (sum of components not correctly predicted / absent signal error dominates)

    for combination in combination_list:

        comp_errors = []
        sum_of_rms_errors = 0

        for comp in combination:
            with h5py.File(file_prediction, "r") as f:
                subgroup_comp = f[v.test_year + '_1/' + comp]
                pred_signal_lat_lon_t = subgroup_comp['pred_signal_lat_lon_t'][:, :, :]
                true_signal_lat_lon_t = subgroup_comp['true_signal_lat_lon_t'][:, :, :]

            comp_errors.append(pred_signal_lat_lon_t - true_signal_lat_lon_t)
            sum_of_rms_errors += fhlp.rms(pred_signal_lat_lon_t - true_signal_lat_lon_t)

        rms_of_error_sum = fhlp.rms(sum(comp_errors))
        rms_error_normalized.append(rms_of_error_sum / sum_of_rms_errors)

    components_delta = ['Δ' + comp for comp in v.components]
    combination_list_delta = []
    for num_comp in num_comp_list:
        combination_list_delta.append(list(combinations(components_delta, num_comp)))
    combination_list_delta = fhlp.flatten_list(combination_list_delta)

    x_axis_entries = []
    for comb in combination_list_delta:
        x_axis_entries.append(','.join(list(itertools.chain(comb))))

    # Plot normalized RMS errors of the combinations of components:
    plt.figure(figsize=(len(combination_list) * 2, 5))
    plt.plot(range(len(combination_list)), rms_error_normalized, '.', markersize=15)
    plt.xticks(range(len(combination_list)), x_axis_entries, fontsize=ticklabels_fontsize)
    plt.ylabel('RMS errors of sum / sum of RMS errors', fontsize=labels_fontsize)
    plt.title('Normalized RMS errors')
    plt.grid()
    plt.ylim([0, 1])
    plt.xlim([-0.5, len(combination_list) - 0.5])
    plt.yticks(fontsize=ticklabels_fontsize)
    plt.gca().text(-0.3, 0.93, subplot_label, fontsize=20, va='top', ha='left')

    plt.savefig(filename)
    plt.close()

#####

# function creating a plot showing the prediction errors on the training and test dataset as function of training epoch
# (RMS errors of 100 random samples per epoch, written by ftra.fit; the x axis is limited to the epochs up to the best model; fixed y-axis range)

def train_test_curve_plot(file_prediction, log_dir, filename, colors_components):
    labels_fontsize = 16
    ticklabels_fontsize = 14

    with h5py.File(log_dir + v.model_id + '_training_logs.hdf5', "r") as f:
        RMS_train_comp = f['RMS_train_comp'][:, :]
        RMS_test_comp = f['RMS_test_comp'][:, :]
        epoch_best_model = f['epoch_best_model'][()]

    # compute rms value for each (test year) signal to have a reference mean amplitude:
    year = v.test_year
    rms_signal_comp = np.zeros([v.num_comp, 1])

    for comp in range(v.num_comp):
        # extract RMS vectors for individual components from hdf5 file:
        with h5py.File(file_prediction, "r") as f:
            subgroup_comp = f[year + '_1/' + v.components[comp]]
            RMS_true = subgroup_comp['RMS_true_signal_t'][:]
            rms_signal_comp[comp] = np.sqrt(np.mean(np.square(RMS_true)))

    plt.figure()

    for comp in range(v.num_comp):
        plt.plot(RMS_train_comp[comp, :], ':', color=colors_components[comp],
                 label=v.components[comp] + ' training error')
        plt.plot(RMS_test_comp[comp, :], color=colors_components[comp], label=v.components[comp] + ' test error')
        plt.axhline(y=rms_signal_comp[comp], color=colors_components[comp], linestyle='--',
                    label=v.components[comp] + ' signal (test): ' + '%.3f' % (rms_signal_comp[comp, 0]) + ' m EWH')

    plt.xlim([0, epoch_best_model])
    plt.ylim([0, 0.015])
    plt.title('Error on training and test data')
    plt.xlabel('epoch', fontsize=labels_fontsize)
    plt.ylabel('RMS error in m ' + v.unit, fontsize=labels_fontsize)
    plt.grid()
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    plt.xticks(fontsize=ticklabels_fontsize)
    plt.yticks(fontsize=ticklabels_fontsize)

    plt.savefig(filename, bbox_inches='tight')
    plt.close()
