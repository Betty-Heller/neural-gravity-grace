#!/usr/bin/env python3

### script to run the signal separation pipeline locally on a Linux computer
# -> the script must be run from within Code/ (python main_local.py); all outputs are written to a new model folder ../Models/<model_id>/
# -> pipeline: create training data, train model, test model on simulated data, create real GRACE input data, test model on real GRACE data
# -> the main code parts are copied to the model folder for documentation
# -> settings of the pipeline (components, years, network parameters etc.) are defined in variables.py

# The simulated and real data used have to be created first with preprocess_sim_data.py, preprocess_noise_data.py and preprocess_real_data.py
# (their output folder data_folder must match the paths v.SH_folder and v.real_folder defined below).


# python package imports:
import os
import datetime
import tensorflow as tf

# use the Natural Earth shapefiles (coastlines) provided in Code/cartopy_data/ for plotting, so that cartopy does not need to download them:
os.environ["CARTOPY_DATA_DIR"] = os.path.expanduser("cartopy_data")
os.environ["CARTOPY_USER_BACKGROUNDS"] = os.path.expanduser("cartopy_data")

# import python scripts:
from pipeline import create_training_data_01, create_input_data_real_01a, train_model_02, test_model_03, test_model_real_04

# import functions:
import functions.functions_helper as fhlp

# import global variables:
import variables as v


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

    # create a new model ID (time stamp of the start of the run) and write it to variables accessible from other files:
    v.model_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

    v.model_folder = '../Models/' + v.model_id # folder where all outputs of this run are written to
    os.makedirs(v.model_folder, exist_ok=True)

    # input data folders (created by the preprocessing scripts):
    v.SH_folder = '../Data/ESA_ESM/' # simulated data (ESA ESM 3 components and noise), output of preprocess_sim_data.py and preprocess_noise_data.py
    v.real_folder = '../Data/' + v.dataset_real + '/unfiltered/' # real GRACE/GRACE-FO data, output of preprocess_real_data.py

    
    ### copy code to model folder (for documentation of the run) and start the ML pipeline:
    fhlp.copy_code()
 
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