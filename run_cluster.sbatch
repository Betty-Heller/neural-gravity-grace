#!/bin/bash

### SLURM batch script to run the signal separation pipeline (main_cluster.py) on a HPC cluster
# -> submit from within Code/: sbatch run_cluster.sbatch
# -> creates a new model folder <model_id>/ (time stamp), copies the code to <model_id>/Code/ (for documentation of the run)
#    and runs main_cluster.py from within the model folder; all outputs of the run are written to the model folder
# -> the paths code_folder and models_folder below and the requested resources have to be adapted to your cluster

# requested resources (time limit, CPUs, memory per CPU, GPUs) and 
# SLURM log files (these are written to the folder the job is submitted from and moved to the model folder at the end of the job;
# if the file names are changed here, they also have to be changed in the mv command at the end):
#SBATCH --job-name=neural-gravity-grace
#SBATCH --time=2-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=64G
#SBATCH --gpus=1
#SBATCH --output=neural-gravity-grace_%j.out
#SBATCH --error=neural-gravity-grace_%j.err

# -----> select paths on the cluster here: <-----
code_folder=/path/to/neural-gravity-grace/Code # folder with the code, the folder cartopy_data/ and the Python environment .venv/
models_folder=/path/to/Models # folder where the model folders <model_id>/ are created

# use the Natural Earth shapefiles (coastlines) provided in Code/cartopy_data/ for plotting, so that cartopy does not need to download them:
export CARTOPY_USER_BACKGROUNDS=$code_folder/cartopy_data
export CARTOPY_DATA_DIR=$code_folder/cartopy_data

# activate the Python environment (see requirements.txt):
source $code_folder/.venv/bin/activate

echo "Job started: $(date)"
echo ""

# create a new model ID (time stamp) and model folder:
model_id=$(date +"%Y%m%d-%H%M%S")
echo 'New model with ID:' $model_id
model_folder=$models_folder/$model_id
mkdir -p $model_folder

# copy the python code to the model folder to run the code there (relative paths: the job must be submitted from within Code/):
mkdir $model_folder/Code/
cp -r functions $model_folder/Code/
cp -r pipeline $model_folder/Code/
cp main_cluster.py $model_folder/Code/
cp variables.py $model_folder/Code/

# run the pipeline from within the model folder (main_cluster.py takes the model ID from the folder name):
cd $model_folder
python -u $model_folder/Code/main_cluster.py

echo ""
echo "Job completed: $(date)"

# move the SLURM log files to the model folder (must stay the last line; not reached if the job is killed, e.g. by the time limit, then the log files stay in the submission folder):
mv $SLURM_SUBMIT_DIR/neural-gravity-grace_${SLURM_JOB_ID}.out $SLURM_SUBMIT_DIR/neural-gravity-grace_${SLURM_JOB_ID}.err $model_folder/Code/
