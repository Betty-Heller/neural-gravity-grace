#!/usr/bin/env python3

# Program to create the simulated data files (SH coefficients) needed for training the neural network-based framework
# for signal separation in spatio-temporal gravity data, based on the ESA Earth System Model 3.0 (ESA ESM 3).
# This script downloads the 6-hourly SH coefficients of the selected ESM 3 components, converts them to the needed folder structure,
# computes 30-day (720 h) mean fields whose time periods are shifted by 168 h against each other, and removes yearly means.
# Data source: https://isdc-data.gfz.de/future_missions/esaesm/ESAESM3/mtmshc/ (downloaded data in November 2026. years considered: 2007-2020)

# requirements:
# - wget (tested on Linux)
# - Python 3.12 or newer, or a recent patch release of 3.8–3.11, because of tarfile.extractall(..., filter='data')
# - script must be run from within Code/

# Disk space: 
# about 19 GB of unpacked 6h data per component at peak (e.g. about 57 GB if all three components are processed in one run).
# The 6h data is deleted only at the end, because the late-December windows need January of the following year. 
# The final output (folder 720h_168h_shifted_yearly_mean_subtracted/) is about 0.9 GB per component.

# Runtime: 
# roughly 25 minutes per component plus download time

# python package imports:
import os
import shutil
import tarfile
import datetime
import numpy as np
import pyshtools as pysh

from functions.functions_helper import file_list, folder_list

# -----> select paths where data shall be written to here: <-----
data_folder = '../Data/'


# paths and specifications regarding ESM 3 data:
url_path = 'https://isdc-data.gfz.de/future_missions/esaesm/ESAESM3/mtmshc/' # url of the 6-hourly ESM 3 SH coefficients
ESM_path = data_folder + 'ESA_ESM/' # output folder (must match v.SH_folder in main_local.py/main_cluster.py)
components = ['B','H','I'] # ESM 3 components to be downloaded and processed (cf. v.components in variables.py)
years_int = np.arange(2007,2021) # years to be downloaded and processed
ending = '.gfc' # file ending of the original 6-hourly ESM 3 files
Nmax = 180 # maximum SH d/o of the ESM 3 data
deltat_orig = 6 # temporal resolution of the original data in hours
deltat = 720 # temporal resolution of the mean fields in hours (must match deltat in variables.py)
shift = 168 # time shift in hours between subsequent mean fields (should be a multiple of deltat_orig; must be consistent with latlont_string in variables.py)
delete_intermediate_data = True # delete the downloaded 6-hourly data (~1.4 GB per component and year) and the intermediate folder 720h_168h_shifted/ at the end

years = []
for year in years_int:
    years.append(str(year))



# function that creates a folder, if not existent already
def create_folder(path):
    if not os.path.exists(path):
        os.makedirs(path)


# function that downloads the 6-hourly ESM 3 data (one .tar.gz file per component and year), unpacks it and writes the files to folder 6h/<year>/,
# but only if the yearly folder does not exist yet
def download_data(url_path,ESM_path):

    for comp in components:
        for year in years:

            folder = ESM_path + comp + '/' + str(deltat_orig) + 'h/' + year + '/'

            if os.path.exists(folder):
                print('Folder ' + folder + ' already exists -> skip download.')
                continue

            create_folder(folder)
            file = 'mtm_' + year + '_' + comp + '.tar.gz'

            # download .tar.gz file:
            print('Download ' + file + '...')
            status = os.system(f"wget -nv -P {folder} {url_path}{file}")
            if status != 0:
                raise RuntimeError('Download of ' + file + ' failed. Delete the folder ' + folder + ' and run the script again.')

            # unpack the .tar.gz file and remove it:
            print('Unpack ' + file + '...')
            with tarfile.open(folder + file, 'r:gz') as tar:
                tar.extractall(path=folder, filter='data')
            os.remove(folder + file)

            # resolve the monthly subfolders contained in the .tar.gz file:
            for subfolder in folder_list(folder):
                for file_6h in file_list(folder + subfolder):
                    shutil.move(folder + subfolder + '/' + file_6h, folder + file_6h)
                shutil.rmtree(folder + subfolder)

            # check if the year is complete (4 files per day):
            num_days = (datetime.datetime(int(year)+1,1,1) - datetime.datetime(int(year),1,1)).days
            num_files = len(file_list(folder))
            if num_files != num_days * 24 // deltat_orig:
                raise RuntimeError('Folder ' + folder + ' contains ' + str(num_files) + ' files instead of ' + str(num_days * 24 // deltat_orig) + '. Delete the folder and run the script again.')


# function that builds SH coefficient files for a lower temporal resolution (deltat), with the time intervals shifted by "shift" hours (to have a larger amount of samples)
# the output files are written to the yearly folder of the middle time point of their time interval (as for the real GRACE data in preprocess_real_data.py)
def time_average_signals_shift(ESM_path,shift):

    deltat_in = datetime.timedelta(hours=deltat_orig) # temporal resolution of input data (6h)
    deltat_out = datetime.timedelta(hours=deltat) # temporal resolution for which to compute mean fields
    num_6h_interv = deltat/deltat_orig # ratio of time steps (number of 6h intervals in one mean field to compute)
    deltat_shift = datetime.timedelta(hours=shift) # step to make when shifting the deltat_out-period

    # global start and end point:
    start = datetime.datetime(int(years[0]),1,1,0)
    end = datetime.datetime(int(years[-1])+1,1,1,0)

    for comp in components:
        print(comp)

        # start and end of interval of length deltat:
        from_ = start
        to_ = from_ + deltat_out

        # iterate over deltat-intervals over all years (only intervals ending before or at the global end point):
        while to_ <= end:

            interval_new = from_.strftime("%Y%m%d_%H") + '_' + to_.strftime("%Y%m%d_%H")
            fname_out = 'mtmshc_' + comp + '_' + interval_new + '.' + str(Nmax)

            year_folder_out = (from_ + deltat_out / 2).strftime('%Y') # year of deltat-interval middle time point defines output folder
            folder_out = ESM_path + comp + '/' + str(deltat) + 'h_' + str(shift) + 'h_shifted/' + year_folder_out + '/' # folder where newly created deltat icgem files are written to
            create_folder(folder_out)

            cilm_sum = np.zeros([2,Nmax+1,Nmax+1])

            # start and end point of very first 6h-interval
            from_6h = from_
            to_6h = from_6h + deltat_in

            # iterate over 6h intervals within the deltat-interval:
            while from_6h < to_:

                fname_in = 'mtmshc_' + comp + '_' + from_6h.strftime("%Y%m%d_%H") + ending

                year_input = from_6h.strftime('%Y')
                folder_in = ESM_path + comp + '/' + str(deltat_orig) + 'h/' + year_input + '/' # folder with 6h icgem files

                cilm, gm, r0 = pysh.shio.read_icgem_gfc(folder_in + fname_in)
                cilm_sum = cilm_sum + cilm

                # go to next 6h-interval
                from_6h = to_6h
                to_6h = from_6h + deltat_in

            cilm_mean = cilm_sum / num_6h_interv

            pysh.shio.write_icgem_gfc(folder_out + fname_out, cilm_mean, gm=gm, r0=r0)

            # go to next deltat-interval (which is only shifted by "shift" hours compared to the previously considered interval)
            from_ = from_ + deltat_shift
            to_ = from_ + deltat_out


# function that computes yearly mean values and subtracts them from the data (works on the output of time_average_signals_shift)
def subtract_yearly_mean_shift(ESM_path,shift):

    for comp in components:
        print(comp)

        for year in years:

            folder_in = ESM_path + comp + '/' + str(deltat) + 'h_' + str(shift) + 'h_shifted/' + year + '/'
            folder_out = ESM_path + comp + '/' + str(deltat) + 'h_' + str(shift) + 'h_shifted_yearly_mean_subtracted/' + year + '/' # folder where the yearly mean subtracted icgem files are written to
            create_folder(folder_out)

            files = file_list(folder_in)
            print(year + ': ' + str(len(files)) + ' files')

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


# function that deletes the intermediate data of the processed years: the downloaded 6-hourly data (folders 6h/<year>/)
# and the mean fields before the yearly mean subtraction (folders 720h_168h_shifted/<year>/). Other years in these folders are not touched.
def delete_intermediate(ESM_path):

    for comp in components:
        for folder in [ESM_path + comp + '/' + str(deltat_orig) + 'h/', ESM_path + comp + '/' + str(deltat) + 'h_' + str(shift) + 'h_shifted/']:

            for year in years:
                if os.path.exists(folder + year):
                    shutil.rmtree(folder + year)

            if os.path.exists(folder) and not os.listdir(folder): # remove the folder itself if it is empty now
                os.rmdir(folder)



def main():

    ### step 1: download 6-hourly ESM 3 data and write it to folders 6h/<year>/ (only if not downloaded yet):
    print('Download and prepare SH coefficient files...')
    download_data(url_path,ESM_path)

    ### step 2: compute mean fields over deltat, shifted by "shift". Write output to folders 720h_168h_shifted/<year>/
    print('Form temporal averages shifted by ' + str(shift) + ' h...')
    time_average_signals_shift(ESM_path,shift)

    ### step 3: remove yearly mean. Write output to folders 720h_168h_shifted_yearly_mean_subtracted/<year>/
    print('Subtract yearly mean from ' + str(shift) + 'h-shifted data...')
    subtract_yearly_mean_shift(ESM_path,shift)

    ### step 4: delete the 6-hourly data and the folders 720h_168h_shifted/<year>/ (optional):
    if delete_intermediate_data:
        print('Delete intermediate data...')
        delete_intermediate(ESM_path)


if __name__ == "__main__":
    main()
