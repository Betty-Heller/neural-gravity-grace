#!/usr/bin/env python3

### script to run the signal separation pipeline on a HPC cluster (SLURM)
# -> the script is started by run_cluster.sbatch, which creates a new model folder <model_id>/ (time stamp), copies the code to <model_id>/Code/
#    and runs this script from within the model folder; all outputs are written to the model folder
# -> pipeline: create training data, train model, test model on simulated data, create real GRACE input data, test model on real GRACE data
# -> settings of the pipeline (components, years, network parameters etc.) are defined in variables.py

# The simulated and real data used have to be created first with preprocess_sim_data.py, preprocess_noise_data.py and preprocess_real_data.py
# (their output folder data_folder must match the paths v.SH_folder and v.real_folder defined below).


# python package imports:
from pathlib import Path
import tensorflow as tf

# import python scripts:
from pipeline import create_training_data_01, create_input_data_real_01a, train_model_02, test_model_03, test_model_real_04

# import global variables:
import variables as v

# -----> select path of the data folder on the cluster here (folder data_folder of the preprocessing scripts, copied to the cluster): <-----
data_folder = '/path/to/Data/'




def main():

    ### print TensorFlow version and available GPUs, and allocate GPU memory only as needed:
    print("TF version: ",tf.__version__)
    gpus = tf.config.list_physical_devices('GPU')
    print("Num GPUs Available: ", len(gpus))
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    # use deterministic implementations of all TensorFlow operations (e.g. on the GPU), such that runs with the same random seed (v.seed) give identical results:
    tf.config.experimental.enable_op_determinism()
    tf.keras.utils.set_random_seed(v.seed) # random seeds of Python, NumPy and TensorFlow (with op determinism, TensorFlow random operations require a seed; it is set again in train_model_02 directly before the model is built)

    ### define global variables:

    # the model folder is the current working directory (set by run_cluster.sbatch); all outputs of this run are written to it:
    v.model_folder = '.'
    print(Path.cwd())
    v.model_id = Path.cwd().name # model ID = name of the model folder (time stamp YYYYmmdd-HHMMSS created by run_cluster.sbatch)

    # input data folders (created by the preprocessing scripts and copied to the cluster):
    v.SH_folder = data_folder + 'ESA_ESM/' # simulated data (ESA ESM 3 components and noise), output of preprocess_sim_data.py and preprocess_noise_data.py
    v.real_folder = data_folder + v.dataset_real + '/unfiltered/' # real GRACE/GRACE-FO data, output of preprocess_real_data.py

    ### start the ML pipeline (the code has already been copied to the model folder by run_cluster.sbatch):
    print("Starting ML pipeline...")

    print("Create training data...")
    create_training_data_01.run()

    print("Train model...")
    train_model_02.run()

    print("Test model...")
    test_model_03.run()

    print("Create real GRACE input data...")
    create_input_data_real_01a.run()

    print("Test model on real GRACE data...")
    test_model_real_04.run()

    print("Pipeline completed successfully.")

if __name__ == "__main__":
    main()
