#!/usr/bin/env python3

# Program to create the data files (SH coefficients) used for testing the neural network-based framework 
# for signal separation in spatio-temporal gravity data on real GRACE/GRACE-FO data

# This script downloads real GRACE/GRACE-FO Level-2B data (COST-G, GravIS) and GFZ GAC data, 
# converts the format & folder structure, removes yearly means and removes the atmospheric mass 
# (C00 of GAC) from the GRACE data.

# data versions used for the paper: GravIS COST-G RL02 L2B version 0001, GAC RL06 (GRACE) and RL06.3 (GRACE-FO)
# downloaded data in November 2026. years considered: 2002-2025

# requirements: 
# - wget and gunzip (tested on Linux)
# - script must be run from within Code/

# python package imports:
import os
import shutil
import numpy as np
import pyshtools as pysh

from functions.functions_helper import extract_time_window, file_list, folder_list

# -----> select path where data shall be written to here: <-----
data_folder = '../Data/' # must match v.real_folder in main_local.py/main_cluster.py


# paths and specifications regarding GRACE data:
# output folder name dataset_real + '_noATMmass' must match dataset_real in variables.py
dataset_real = 'COSTG_RL02_GRAVIS_L2B'
version = 'unfiltered'
url_path = 'https://isdc-data.gfz.de/grace/GravIS/COST-G/Level-2B/NFIL/' # url for version = 'unfiltered'
Nmax_int = 90 # maximum SH d/o of the COST-G data (must match the degree in the files)
deltat = 720 # time resolution in hours (sets the folder name (the data are monthly); must match deltat in variables.py)
local_path = data_folder + dataset_real + '/' + version + '/original/'
data_folder_out1 = data_folder + dataset_real + '/'  + version + '/'+ str(deltat) + 'h/'
data_folder_out2 = data_folder + dataset_real + '/'  + version + '/' + str(deltat) + 'h_yearly_mean_subtracted/'
data_folder_out3 = data_folder + dataset_real + '_noATMmass/' + version + '/' + str(deltat) + 'h_yearly_mean_subtracted/'

# paths and specifications regarding atmosphere data (used to remove the atmospheric mass):
dataset_GAC = 'GAC-2_GFZOP'
url_GAC_GRACE = 'https://isdc-data.gfz.de/grace/Level-2/GFZ/RL06/' # GRACE
url_GAC_GRACEFO = 'https://isdc-data.gfz.de/grace-fo/Level-2/GFZ/RL06.3/' # GRACE-FO
Nmax_GAC = 180 # maximum SH d/o of the GAC data
GAC_folder = data_folder + 'GFZ_GAC/Data/'
local_path_GAC = GAC_folder + 'original/'
data_folder_GAC_formatted = GAC_folder + 'formatted/'
data_folder_ATM = GAC_folder + 'formatted_yearly_mean_subtracted/'

delete_intermediate_data = True # delete the downloaded data and all intermediate folders at the end (only data_folder_out3 is kept)



# function that creates a folder, if not existent already
def create_folder(path):
    if not os.path.exists(path):
        os.makedirs(path)


# function that downloads the GravIS Level-2B data files to local_path, but only if local_path does not exist yet
def download_data(url_path, local_path):
    if os.path.exists(local_path):
        print('Folder ' + local_path + ' already exists -> skip download.')
        return

    print('Download data...')
    create_folder(local_path)
    status = os.system(f"wget -r -np -nd -A '*.gz' -P {local_path} {url_path} && gunzip {local_path}*.gz")
    if status != 0:
        raise RuntimeError('Download failed. Delete the folder ' + local_path + ' and run the script again.')


# function that downloads the GFZ GAC data files of one mission (GRACE or GRACE-FO) from url_path to local_path,
# but only if no GAC files of that mission are present in local_path yet
def download_GAC(url_path, local_path):
    mission = 'GRFO' if 'grace-fo' in url_path else 'GRAC' # mission tag contained in the GAC file names

    if os.path.exists(local_path) and any('_' + mission + '_' in f for f in os.listdir(local_path)):
        print('GAC files of mission ' + mission + ' already present in ' + local_path + ' -> skip download.')
        return

    print('Download GAC data (' + mission + ')...')
    create_folder(local_path)
    status = os.system(f"wget -r -np -nd -A 'GAC-2_*.gz' -P {local_path} {url_path} && gunzip -f {local_path}*.gz")
    if status != 0:
        raise RuntimeError('Download of GAC data failed. Delete the ' + mission + ' files in ' + local_path + ' and run the script again.')


# function reading in original Level-2 files with YAML header (GravIS Level-2B or GFZ GAC files) and write data in icgem format to yearly subfolders
def adjust_format_yaml(data_folder_in,data_folder_out,dataset_name):

    GM = 3.9860044150E+14
    R = 6.3781364600E+06
    
    create_folder(data_folder_out)

    files = file_list(data_folder_in)

    for file_in in files:
    
        a_file = open(data_folder_in + file_in, "r", encoding="latin-1")
        list_of_lines = a_file.readlines()
        a_file.close() 

        # read maximum degree and the end of the header from the file content.
        for num, line in enumerate(list_of_lines):
            if line.strip().startswith("degree                :"):
                Nmax = line.split()[-1]
            if '# End of YAML header' in line: # find line number where actual file content starts
                start_idx = num + 1
                
        a, b = extract_time_window(file_in) # t_from, t_to are datetime objects
        
        mid = a + (b - a) / 2
        
        # create subfolder for each year:
        year = mid.strftime('%Y')
        create_folder(data_folder_out + year)
        
        t0 = a.strftime("%Y%m%d")
        t1 = b.strftime("%Y%m%d")
        
        file_out = dataset_name + '_' + t0 + '_' + t1 + '.' + Nmax
        
        remaining_lines = list_of_lines[start_idx:]
        
        Nmax_file = int(Nmax)
        
        C  = np.zeros((2, Nmax_file+1, Nmax_file+1))
        
        for line in remaining_lines:
        
            parts = line.split()
            l = int(parts[1])
            m = int(parts[2])
        
            C[0, l, m]  = float(parts[3])  # C
            C[1, l, m]  = float(parts[4])  # S
            
        pysh.shio.write_icgem_gfc(data_folder_out + year + '/' + file_out, C ,gm = GM, r0 = R)


# function that computes yearly mean values and subtracts them from the data
def remove_yearly_mean(data_folder_in,data_folder_out,Nmax):

    create_folder(data_folder_out)

    years = folder_list(data_folder_in)

    for year in years:
        files = file_list(data_folder_in+year)

        ## 1. loop through files of a yearly folder to compute yearly mean signal:
        cilm_sum = np.zeros([2, Nmax+1, Nmax+1])
        num_files = len(files)

        print(year + ': ' + str(num_files) + ' files')

        for file in files:
            cilm, gm, r0 = pysh.shio.read_icgem_gfc(data_folder_in + year + '/' + file)
            cilm_sum = cilm_sum + cilm

        cilm_mean = cilm_sum / num_files


        ## 2. again loop through files to subtract yearly mean and write result to files in folder data_folder_out

        create_folder(data_folder_out + year) # create yearly subfolder in data_folder_out

        for file in files:
            cilm, gm, r0 = pysh.shio.read_icgem_gfc(data_folder_in + year + '/' + file)
            cilm_new = cilm - cilm_mean # subtract yearly mean

            pysh.shio.write_icgem_gfc(data_folder_out + year + '/' + file, cilm_new, gm=gm, r0=r0)


# function that renames the formatted GAC files whose time windows differ slightly from the ones of the COST-G files:
# each such GAC file gets the time window (and year folder) of the COST-G file it overlaps most with.
# GAC files whose time window already matches a COST-G file, or that do not overlap with any COST-G file, are not renamed.
def rename_GAC_to_COSTG(data_folder_COSTG,data_folder_GAC,dataset_name):

    # collect time windows (and year folders) of all COST-G files:
    windows_COSTG = [] # list of (t_from, t_to, year)
    for year in folder_list(data_folder_COSTG):
        for file in file_list(data_folder_COSTG + year):
            a, b = extract_time_window(file)
            windows_COSTG.append((a, b, year))
    windows_COSTG_set = set((a, b) for a, b, _ in windows_COSTG)

    targets_used = set() # COST-G time windows that already got a renamed GAC file in this run

    for year in folder_list(data_folder_GAC):
        for file in file_list(data_folder_GAC + year):
            a, b = extract_time_window(file)

            if (a, b) in windows_COSTG_set: # time window matches already -> nothing to do
                continue

            # find COST-G file with largest overlap of time windows:
            best = max(windows_COSTG, key=lambda w: min(b, w[1]) - max(a, w[0]))
            overlap_days = (min(b, best[1]) - max(a, best[0])).days

            if overlap_days <= 0:
                print('GAC file ' + year + '/' + file + ' does not overlap with any COST-G file -> not renamed.')
                continue

            if (best[0], best[1]) in targets_used:
                print('WARNING: GAC file ' + year + '/' + file + ' matches a COST-G time window that already got another GAC file -> not renamed.')
                continue
            targets_used.add((best[0], best[1]))

            file_new = dataset_name + '_' + best[0].strftime('%Y%m%d') + '_' + best[1].strftime('%Y%m%d') + '.' + file.split('.')[-1]

            create_folder(data_folder_GAC + best[2])
            os.replace(data_folder_GAC + year + '/' + file, data_folder_GAC + best[2] + '/' + file_new) # (overwrites an existing file of that name, so that re-running the script doesn't leave duplicate GAC files)
            print('Renamed GAC file ' + year + '/' + file + ' -> ' + best[2] + '/' + file_new)


# subtract C_00 coefficient of GAC files (atmospheric mass) from the data
def remove_atm_mass(data_folder_in,data_folder_out,Nmax,data_folder_ATM,dataset_name_ATM,Nmax_ATM):
    create_folder(data_folder_out)
    
    years = folder_list(data_folder_in)

    for year in years:
        if not os.path.exists(data_folder_ATM + year): # check if atmospheric data is available for that year
            print('Atmospheric data missing for year ' + year + ' -> year skipped.')
            continue

        # check if COST-G and GAC data cover the same time windows in that year (otherwise their yearly means were computed over different months):
        windows_data = sorted(extract_time_window(f) for f in file_list(data_folder_in + year))
        windows_ATM = sorted(extract_time_window(f) for f in file_list(data_folder_ATM + year))
        if windows_data != windows_ATM:
            print('COST-G and GAC data cover different time windows in year ' + year + ' -> year skipped.')
            continue

        create_folder(data_folder_out + year)  # create yearly subfolder in data_folder_out

        files = file_list(data_folder_in + year)

        for file in files:
            cilm, gm, r0 = pysh.shio.read_icgem_gfc(data_folder_in + year + '/' + file)

            a, b = extract_time_window(file)

            t0 = a.strftime("%Y%m%d")
            t1 = b.strftime("%Y%m%d")
            file_atm = dataset_name_ATM + '_' + t0 + '_' + t1 + '.' + str(Nmax_ATM)
            
            cilm_ATM, gm, r0 = pysh.shio.read_icgem_gfc(data_folder_ATM + year + '/' + file_atm)

            # subtract atmospheric mass from the data:
            cilm[0,0,0] -= cilm_ATM[0,0,0] # C_00

            pysh.shio.write_icgem_gfc(data_folder_out + year + '/' + os.path.splitext(file)[0] + '_noATMmass.' + str(Nmax), cilm, gm=gm, r0=r0)



# function that deletes the given folders and afterwards the given parent folders, if they are empty then
def delete_intermediate(folders, parent_folders):

    for folder in folders:
        if os.path.exists(folder):
            shutil.rmtree(folder)

    for folder in parent_folders: # (ordered from the innermost to the outermost folder)
        if os.path.exists(folder) and not os.listdir(folder):
            os.rmdir(folder)


def main():

    ### step 1: download COST-G GRACE Level-2B data (only if not downloaded yet):
    download_data(url_path, local_path)

    ### step 2: adjust file format, file name and folder structure. Write to folder 720h/:
    print('Adjust file format...')
    adjust_format_yaml(local_path,data_folder_out1,dataset_real)

    ### step 3: remove yearly mean. Write output to folder 720h_yearly_mean_subtracted/
    print('Remove yearly mean...')
    remove_yearly_mean(data_folder_out1,data_folder_out2,Nmax_int)

    ### step 4: download GFZ GAC data (GRACE and GRACE-FO, only if not downloaded yet)
    download_GAC(url_GAC_GRACE, local_path_GAC)
    download_GAC(url_GAC_GRACEFO, local_path_GAC)

    ### step 5: adjust file format of GAC data. Write output to folder formatted/
    print('Adjust file format of GAC data...')
    adjust_format_yaml(local_path_GAC,data_folder_GAC_formatted,dataset_GAC)

    ### step 6: rename GAC files whose time windows differ slightly from the COST-G ones (in folder formatted/):
    print('Rename GAC files according to COST-G time windows...')
    rename_GAC_to_COSTG(data_folder_out1,data_folder_GAC_formatted,dataset_GAC)

    ### step 7: remove yearly mean of GAC data. Write output to folder formatted_yearly_mean_subtracted/
    print('Remove yearly mean of GAC data...')
    remove_yearly_mean(data_folder_GAC_formatted,data_folder_ATM,Nmax_GAC)

    ### step 8: remove atmospheric mass from COST-G GRACE data (720h_yearly_mean_subtracted) using GAC data (formatted_yearly_mean_subtracted). 
    print('Remove atmospheric mass...')
    remove_atm_mass(data_folder_out2, data_folder_out3, Nmax_int,data_folder_ATM,dataset_GAC, Nmax_GAC)

    ### step 9: delete the downloaded COST-G and GAC data and all intermediate folders (optional). Only data_folder_out3 is kept:
    if delete_intermediate_data:
        print('Delete downloaded and intermediate data...')
        delete_intermediate([local_path, data_folder_out1, data_folder_out2, local_path_GAC, data_folder_GAC_formatted, data_folder_ATM],
                            [data_folder + dataset_real + '/' + version + '/', data_folder + dataset_real + '/', GAC_folder, data_folder + 'GFZ_GAC/'])

if __name__ == "__main__":
    main()

