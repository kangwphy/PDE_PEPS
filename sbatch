#!/bin/bash

#SBATCH --job-name=peps_opt     # Job name
#SBATCH --nodes=1               # Run on a single node
#SBATCH --ntasks=1              # Run a single task
#SBATCH --cpus-per-task=4       # Number of CPU cores per task (adjust as needed)
#SBATCH --mem=16G               # Memory per node (adjust as needed)
#SBATCH --time=01:00:00         # Time limit hrs:min:sec
#SBATCH --gres=gpu:1            # Request 1 GPU (remove if running on CPU only)
#SBATCH --output=peps_opt_D%a.log # Standard output and error log (%a is array task ID)
#SBATCH --array=0-3             # Array indices (e.g., 0, 1, 2, 3 for 4 D values)

# Define the D values corresponding to the array indices
# Make sure the number of values matches the --array range
D_VALUES=(2 3 4 8)

# Get the D value for the current array task ID
CURRENT_D=${D_VALUES[$SLURM_ARRAY_TASK_ID]}

# Load necessary modules (adjust for your cluster environment)
echo "Loading modules..."
module purge
module load julia/1.9  # Or your Julia version
module load cuda/11.8 # Or your CUDA version (if using GPU)

# Define paths and parameters
JULIA_SCRIPT="peps_optimize.jl"
H5_FILE="da_0.h5"
STEPS=4000
INIT_SCALE=0.5
OUT_PREFIX="results"

# Construct the output filename prefix for this specific job
# (The script itself adds the full details)
OUTPUT_FILE_PREFIX="${OUT_PREFIX}"

# Indicate which D is being run
echo "Running PEPS optimization for D = $CURRENT_D"
echo "Job ID: $SLURM_JOB_ID, Task ID: $SLURM_ARRAY_TASK_ID"
echo "Using GPU: $CUDA_VISIBLE_DEVICES" # Check if Slurm assigned a GPU

# Run the Julia script with command-line arguments
# Add --use_gpu flag if you requested a GPU
julia $JULIA_SCRIPT \
    --D $CURRENT_D \
    --steps $STEPS \
    --init_scale $INIT_SCALE \
    --h5file $H5_FILE \
    --h5slice 1 \
    --outfile_prefix $OUTPUT_FILE_PREFIX \
    --use_gpu # Add this flag if you requested a GPU (--gres=gpu:1)

echo "Job finished for D = $CURRENT_D"