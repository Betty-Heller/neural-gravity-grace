#!/usr/bin/env python3

# Program to create the noise data files (SH coefficients) needed for training the neural network-based framework
# for signal separation in spatio-temporal gravity data (component G_30d_MC_corr).
# The noise consists of retrieval errors of monthly (30-day) GRACE-type (GRACE-C-like, single polar pair, d/o 120) gravity field solutions,
# computed by Monte Carlo simulations with the reduced-scale simulator of TUM IAPG (data credits: Marius Schlaak, Philipp Zingerle, TUM).
# The Monte Carlo samples are not linked to specific time periods. They are therefore assigned one after the other to the same 30-day time windows
# (shifted by 168 h against each other) as the ESM 3 data created by preprocess_sim_data.py, starting with the first sample of the .mat file.
# Several noise realizations per year can be created (yearly folders <year>_1, <year>_2, ...): after all time windows of realization 1
# have been filled (folders 2007_1 to 2020_1), the following samples are assigned to realization 2 (folders 2007_2 to 2020_2), etc.

# With 727 windows for 2007–2020: _1 gets samples 1–727; _2 gets samples 728–1454; _3 gets samples 1455–2181, and so on. (The .mat file has 53,196 valid samples, enough for up to 73 realizations.)

# Processing steps: assign noise samples to time windows and fill up to d/o 180, remove yearly means, set degree-0 and degree-1 coefficients to zero.

# requirements:
# - noise_file (HDF5 file with the Monte Carlo noise samples used, see step 0), or mat_file to create it in step 0
# - script must be run from within Code/

# python package imports:
import os
import shutil
import datetime
import numpy as np
import h5py
import pyshtools as pysh

from functions.functions_helper import file_list

# -----> select paths where data shall be written to here: <-----
data_folder = '../Data/'


# paths and specifications regarding the noise data:
noise_file = data_folder + 'G_30d_MC_noise/G_30d_MC_noise_samples.h5' # HDF5 file with the Monte Carlo noise samples used (input of this script)
mat_file = data_folder + 'G_30d_MC_noise/GRACE-C-like_Montecarlo_40000samples_do120.mat' # original Monte Carlo file (12 GB, only needed to create noise_file in step 0)
ESM_path = data_folder + 'ESA_ESM/' # output folder (must match v.SH_folder in main_local.py/main_cluster.py)
comp = 'G_30d_MC' # name of the noise component (the final component is called comp + '_corr', must match v.components in variables.py)
num_realizations = 1 # number of noise realizations per year, i.e. yearly folders <year>_1, ..., <year>_<num_realizations> (v.suffixed_components in variables.py must not be larger)
idx_MC_start = 1 # index of the first Monte Carlo sample used (1-based, as in the .mat file)
years_int = np.arange(2007,2021) # years to be processed (must be the same as in preprocess_sim_data.py)
Nmax_orig = 120 # maximum SH d/o of the noise data
Nmax = 180 # maximum SH d/o of the output files (same as for the ESM 3 data)
GM = 3.986005E+14 # gravitational constant times mass of Earth written to the output files
R = 6378137.0 # reference radius written to the output files
deltat = 720 # length of the time windows in hours (must match deltat in variables.py)
shift = 168 # time shift in hours between subsequent time windows (must match the ESM 3 data and latlont_string in variables.py)
delete_intermediate_data = True # delete the intermediate folders <comp>/720h_168h_shifted/ and <comp>/720h_168h_shifted_yearly_mean_subtracted/ at the end (noise_file is kept)

years = []
for year in years_int:
    years.append(str(year))

suffixes = [str(suffix) for suffix in range(1, num_realizations+1)] # suffixes of the yearly folders: '1', '2', ...



# function that creates a folder, if not existent already
def create_folder(path):
    if not os.path.exists(path):
        os.makedirs(path)


# function that returns the list of time windows (start, end, year folder) of length deltat, shifted by "shift" hours,
# starting at 1 January of the first year and ending before or at 1 January after the last year (same as in preprocess_sim_data.py)
# the year folder is defined by the middle time point of each time window
def time_windows():

    deltat_out = datetime.timedelta(hours=deltat)
    deltat_shift = datetime.timedelta(hours=shift)

    start = datetime.datetime(int(years[0]),1,1,0)
    end = datetime.datetime(int(years[-1])+1,1,1,0)

    windows = []
    from_ = start
    to_ = from_ + deltat_out
    while to_ <= end:
        year_folder = (from_ + deltat_out / 2).strftime('%Y')
        windows.append((from_, to_, year_folder))
        from_ = from_ + deltat_shift
        to_ = from_ + deltat_out

    return windows


# function that converts SH coefficients from the linear "scc" format of the .mat file to a pyshtools cilm array of shape (2, Nmax+1, Nmax+1)
# scc ordering: C_l0 for l = 0..Nmax, then for each order m = 1..Nmax: S_lm for l = m..Nmax, followed by C_lm for l = m..Nmax
def scc_2_cilm(scc,Nmax):

    cilm = np.zeros([2, Nmax+1, Nmax+1])
    cilm[0, :, 0] = scc[:Nmax+1]
    i = Nmax + 1

    for m in range(1, Nmax+1):
        n = Nmax - m + 1
        cilm[1, m:, m] = scc[i:i+n] # S_lm
        i = i + n
        cilm[0, m:, m] = scc[i:i+n] # C_lm
        i = i + n

    return cilm


# step 0 (only needed once to create noise_file from the original Monte Carlo file):
# function that extracts the noise samples used (retrieved field minus reference field) from the original .mat file (MATLAB 7.3 = HDF5 format)
# and writes them as cilm arrays together with their Monte Carlo indices to noise_file
def create_noise_file(mat_file,noise_file,idx_start,num_samples):

    create_folder(os.path.dirname(noise_file))

    idx_MC = np.arange(idx_start, idx_start + num_samples) # 1-based Monte Carlo indices
    cilm_all = np.zeros([num_samples, 2, Nmax_orig+1, Nmax_orig+1])

    with h5py.File(mat_file, 'r') as f:
        if idx_MC[-1] > f['sccm'].shape[0]:
            raise RuntimeError(mat_file + ' contains only ' + str(f['sccm'].shape[0]) + ' samples, but ' + str(idx_MC[-1]) + ' are needed. Reduce num_realizations.')
        for i, idx in enumerate(idx_MC):
            scc = f['sccx_pol'][idx-1, :] - f['sccm'][idx-1, :] # retrieval error = retrieved (noisy) field - reference field
            cilm_all[i] = scc_2_cilm(scc, Nmax_orig)

    with h5py.File(noise_file, 'w') as f:
        f.create_dataset('cilm', data=cilm_all, compression='gzip') # shape: (num_samples, 2, Nmax_orig+1, Nmax_orig+1)
        f.create_dataset('idx_MC', data=idx_MC) # 1-based indices of the samples in the original .mat file
        f.attrs['GM'] = GM
        f.attrs['R'] = R
        f.attrs['Nmax'] = Nmax_orig
        f.attrs['description'] = 'Retrieval errors (sccx_pol - sccm) of monthly GRACE-C-like Monte Carlo simulations (TUM IAPG), extracted from GRACE-C-like_Montecarlo_40000samples_do120.mat'


# step 1: function that assigns the noise samples to the time windows (one sample per window, in the order of the Monte Carlo indices;
# realization 1 gets the first len(windows) samples, realization 2 the following len(windows) samples, etc.),
# fills the SH spectrum up to d/o Nmax and writes the files to folder <comp>/720h_168h_shifted/<year>_<suffix>/
def assign_noise_to_time_windows(noise_file,ESM_path):

    windows = time_windows()
    num_samples = num_realizations * len(windows)

    with h5py.File(noise_file, 'r') as f:
        idx_MC = f['idx_MC'][:]
        if idx_MC[0] != idx_MC_start or len(idx_MC) < num_samples:
            raise RuntimeError(noise_file + ' does not contain the samples ' + str(idx_MC_start) + ' to ' + str(idx_MC_start + num_samples - 1) + '. Delete it and run the script again to create it anew (step 0).')
        cilm_all = f['cilm'][:num_samples]

    for k, suffix in enumerate(suffixes):
        print('Realization ' + suffix + ': Monte Carlo samples ' + str(idx_MC[k*len(windows)]) + ' to ' + str(idx_MC[(k+1)*len(windows)-1]))

        for j, (from_, to_, year_folder) in enumerate(windows):

            folder_out = ESM_path + comp + '/' + str(deltat) + 'h_' + str(shift) + 'h_shifted/' + year_folder + '_' + suffix + '/'
            create_folder(folder_out)

            fname_out = 'mtmshc_' + comp + '_' + from_.strftime("%Y%m%d_%H") + '_' + to_.strftime("%Y%m%d_%H") + '.' + str(Nmax)

            # fill up SH spectrum to d/o Nmax with zeros:
            cilm = np.zeros([2, Nmax+1, Nmax+1])
            cilm[:, :Nmax_orig+1, :Nmax_orig+1] = cilm_all[k*len(windows) + j]

            pysh.shio.write_icgem_gfc(folder_out + fname_out, cilm, gm=GM, r0=R)


# step 2: function that computes yearly mean values and subtracts them from the data. Writes output to folder <comp>/720h_168h_shifted_yearly_mean_subtracted/<year>_<suffix>/
def subtract_yearly_mean_shift(ESM_path,shift):

    for suffix in suffixes:
        for year in years:

            folder_in = ESM_path + comp + '/' + str(deltat) + 'h_' + str(shift) + 'h_shifted/' + year + '_' + suffix + '/'
            folder_out = ESM_path + comp + '/' + str(deltat) + 'h_' + str(shift) + 'h_shifted_yearly_mean_subtracted/' + year + '_' + suffix + '/'
            create_folder(folder_out)

            files = file_list(folder_in)
            print(year + '_' + suffix + ': ' + str(len(files)) + ' files')

            # 1. loop through files of a yearly folder to compute yearly mean signal:
            cilm_sum = np.zeros([2,Nmax+1,Nmax+1])

            for file in files:
                cilm, gm, r0 = pysh.shio.read_icgem_gfc(folder_in + file)
                cilm_sum = cilm_sum + cilm

            cilm_mean = cilm_sum / len(files)

            # 2. again loop through files to subtract yearly mean and write result to files in folder_out:
            for file in files:
                cilm, gm, r0 = pysh.shio.read_icgem_gfc(folder_in + file)
                pysh.shio.write_icgem_gfc(folder_out + file, cilm - cilm_mean, gm=gm, r0=r0)


# step 3: function that sets the degree-0 and degree-1 coefficients to zero. Writes output to folder <comp>_corr/720h_168h_shifted_yearly_mean_subtracted/<year>_<suffix>/
def set_degree_0_1_to_zero(ESM_path,shift):

    for suffix in suffixes:
        for year in years:

            folder_in = ESM_path + comp + '/' + str(deltat) + 'h_' + str(shift) + 'h_shifted_yearly_mean_subtracted/' + year + '_' + suffix + '/'
            folder_out = ESM_path + comp + '_corr/' + str(deltat) + 'h_' + str(shift) + 'h_shifted_yearly_mean_subtracted/' + year + '_' + suffix + '/'
            create_folder(folder_out)

            for file in file_list(folder_in):
                cilm, gm, r0 = pysh.shio.read_icgem_gfc(folder_in + file)

                cilm[0,0,0] = 0 # C_00
                cilm[0,1,0] = 0 # C_10
                cilm[0,1,1] = 0 # C_11
                cilm[1,1,1] = 0 # S_11

                file_out = file.replace('mtmshc_' + comp + '_', 'mtmshc_' + comp + '_corr_') # e.g. mtmshc_G_30d_MC_corr_20070101_00_20070131_00.180
                pysh.shio.write_icgem_gfc(folder_out + file_out, cilm, gm=gm, r0=r0)


# step 4: function that deletes the intermediate data of the processed years and realizations (folders <comp>/720h_168h_shifted/<year>_<suffix>/
# and <comp>/720h_168h_shifted_yearly_mean_subtracted/<year>_<suffix>/). Other yearly folders are not touched.
def delete_intermediate(ESM_path,shift):

    for folder in [ESM_path + comp + '/' + str(deltat) + 'h_' + str(shift) + 'h_shifted/', ESM_path + comp + '/' + str(deltat) + 'h_' + str(shift) + 'h_shifted_yearly_mean_subtracted/']:

        for suffix in suffixes:
            for year in years:
                if os.path.exists(folder + year + '_' + suffix):
                    shutil.rmtree(folder + year + '_' + suffix)

        if os.path.exists(folder) and not os.listdir(folder): # remove the folder itself if it is empty now
            os.rmdir(folder)

    if os.path.exists(ESM_path + comp) and not os.listdir(ESM_path + comp): # remove the folder <comp>/ if it is empty now
        os.rmdir(ESM_path + comp)


def main():

    ### step 0: extract the noise samples used from the original Monte Carlo file (only if noise_file does not exist yet):
    if not os.path.exists(noise_file):
        print('Create noise file ' + noise_file + ' from ' + mat_file + '...')
        create_noise_file(mat_file, noise_file, idx_MC_start, num_realizations * len(time_windows()))

    ### step 1: assign noise samples to time windows. Write output to folders 720h_168h_shifted/<year>_<suffix>/
    print('Assign noise samples to time windows...')
    assign_noise_to_time_windows(noise_file,ESM_path)

    ### step 2: remove yearly mean. Write output to folders 720h_168h_shifted_yearly_mean_subtracted/<year>_<suffix>/
    print('Subtract yearly mean...')
    subtract_yearly_mean_shift(ESM_path,shift)

    ### step 3: set degree-0 and degree-1 coefficients to zero. Write output to folders <comp>_corr/720h_168h_shifted_yearly_mean_subtracted/<year>_<suffix>/
    print('Set degree-0 and degree-1 coefficients to zero...')
    set_degree_0_1_to_zero(ESM_path,shift)

    ### step 4: delete the intermediate folders of component <comp> (optional):
    if delete_intermediate_data:
        print('Delete intermediate data...')
        delete_intermediate(ESM_path,shift)


if __name__ == "__main__":
    main()
