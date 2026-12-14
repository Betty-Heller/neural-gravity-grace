#!/usr/bin/env python3

### small helper functions that may be used in various contexts ###

# python package imports:
import tensorflow as tf
import os
import numpy as np
import shutil
import glob
import re
from datetime import datetime, timedelta

# import global variables:
import variables as v

#####

# function that creates a list of files in folder:

def file_list(folder):
    tmp = [f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f))]

    files = sorted(tmp)  # sort files according to their file names
    return files

#####

# function that creates a list of subfolders in folder:

def folder_list(folder):
    tmp = [f for f in os.listdir(folder) if os.path.isdir(os.path.join(folder, f))]

    folders = sorted(tmp)  # sort folders according to their names
    return folders

#####

# function that takes a lat-lon-time array and computes 1-d numpy arrays giving the RMS values along the individual axes
# (RMS_lat: one value per latitude (RMS over longitude and time), RMS_lon: one value per longitude, RMS_t: one value per time step;
#  all grid pixels are weighted equally, i.e. no area weighting with cos(latitude); NaN values are ignored, see function rms)

def RMS_along_dim(lat_lon_t):
    RMS_lon_t = rms(lat_lon_t, 0)
    RMS_t = rms(RMS_lon_t, 0)
    RMS_lon = rms(RMS_lon_t, 1)

    RMS_lat_lon = rms(lat_lon_t, 2)
    RMS_lat = rms(RMS_lat_lon, 1)

    return RMS_lat, RMS_lon, RMS_t

#####

# function that builds the RMS of an array along a specific dimension (or, if axis is not specified, of all numbers in the array)
# (NaN values are ignored (np.nanmean); if all values along the axis are NaN, the result is NaN and numpy issues a RuntimeWarning "Mean of empty slice")

def rms(x, axis=None):  # axis specifies which dimension should "disappear" after building the rms
    return np.sqrt(np.nanmean(x ** 2, axis=axis))

#####

# function that converts list of lists to a flat list

def flatten_list(list):
    flat_list = []

    for xs in list:
        for x in xs:
            flat_list.append(x)

    return flat_list

#####

# mean square value of a quantity (along all dimensions of it, or along the dimensions given by axis) -> used for the loss terms in functions_training.py
def MS(y, axis=None):
    return tf.reduce_mean(tf.square(y), axis)

#####

# mean absolute value of a quantity (along all dimensions of it, or along the dimensions given by axis) -> used for the loss terms in functions_training.py
def MA(y, axis=None):
    return tf.reduce_mean(tf.abs(y), axis)

#####

# function for copying the used code to the model folder after running the code:
# (called by main_local.py at the start of a run; the paths are relative, i.e. the code must be run from within the folder Code/;
#  on the cluster, the code is copied by run_cluster.sbatch instead)

def copy_code():

    os.makedirs(v.model_folder + '/Code/functions')
    os.makedirs(v.model_folder + '/Code/pipeline')

    shutil.copy('../Code/main_local.py', v.model_folder + '/Code')
    shutil.copy('../Code/variables.py', v.model_folder + '/Code')

    # copy all python files from folders functions and pipeline:
    for file_path in glob.glob(os.path.join('../Code/functions/', '*.py')):
        shutil.copy(file_path, v.model_folder + '/Code/functions')

    for file_path in glob.glob(os.path.join('../Code/pipeline/', '*.py')):
        shutil.copy(file_path, v.model_folder + '/Code/pipeline')

#####

# function that creates a folder, if not existent already (including all missing parent folders)
def create_folder(path):
    if not os.path.exists(path):
        os.makedirs(path)

#####

# function that extracts time window from gfc file names
# (used by preprocess_real_data.py and fdat.read_file; only the dates are used, hours in the file names (e.g. _00) are ignored, i.e. t_from and t_to are at 00:00)
def extract_time_window(filename):
    """
    Extract start and end times from a filename.

    Supported formats:
      - YYYYDOY-YYYYDOY
      - YYYYMMDD ... YYYYMMDD

    Returns
    -------
    t_from : datetime
    t_to   : datetime
    """

    # --- Pattern 2: YYYYMMDD ... YYYYMMDD (e.g. 19950101_00_19950108_00 or COSTG_RL02_GRAVIS_L2B_20020405_20020430_noATMmass.90) -> checked first
    ymd_pattern = r'(\d{8}).*?(\d{8})'
    match = re.search(ymd_pattern, filename)

    if match:
        d0, d1 = match.groups()

        t_from = datetime.strptime(d0, "%Y%m%d")
        t_to   = datetime.strptime(d1, "%Y%m%d")

        return t_from, t_to

    # --- Pattern 1: YYYYDOY-YYYYDOY (e.g. 2002095-2002120)
    doy_pattern = r'(\d{4})(\d{3})-(\d{4})(\d{3})'
    match = re.search(doy_pattern, filename)

    if match:
        y0, doy0, y1, doy1 = match.groups()

        t_from = datetime(int(y0), 1, 1) + timedelta(days=int(doy0) - 1)
        t_to   = datetime(int(y1), 1, 1) + timedelta(days=int(doy1) - 1)

        return t_from, t_to



    raise ValueError(f"No recognizable date format found in filename: {filename}")



