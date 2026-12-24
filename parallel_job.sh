#!/bin/bash
#SBATCH --job-name=nsv2_firedrake
#SBATCH --output=job.out
#SBATCH --error=job.err
#SBATCH --nodes=4
#SBATCH --ntasks=32
#SBATCH --time=40:00:00
#SBATCH --mem=64G

module purge
module load apptainer compiler/gcc/11 openmpi/4.1

set -e

# -------------
# USER SETTINGS
# -------------

PROJECT_DIR=$HOME/projects/Navier_Stokes_Voigt

# set up run
RUN_NAME=test_run   # folder in solutions/; submit the job again with the same name to resume it
PROBLEM=nsv2-fem
ELEMENTS=sv # th or sv (ONLY IF nse2, nsv2 OR comp2 FEM)
MMS=no # yes or no
MESH=bluff_body_chord1_h0.1_bary.msh

# override .yaml settings
SETS=(
    user_settings.alpha=0.5
    # ex: "user_settings.T=10.0"
    # ex: "user_settings.Re=1000"
    # ex: "solver_params.ksp_rtol=1e-8"
)
LIST_SETTINGS=no # yes or no

# -----------------
# ENVIRONMENT SETUP
# -----------------

IMAGE=$PROJECT_DIR/firedrake_2025.10.4.sif
SOLUTIONS_DIR=$PROJECT_DIR/solutions
RUN_DIR=$SOLUTIONS_DIR/$RUN_NAME

cd $PROJECT_DIR || exit 1

export PYTHONPATH=$PROJECT_DIR:$PYTHONPATH
export OMPI_MCA_opal_cuda_support=false

mkdir -p "$SOLUTIONS_DIR"

# ------------------------
# INSTALL PROJECT PACKAGE
# ------------------------

apptainer exec \
    --bind $PROJECT_DIR:$PROJECT_DIR \
    --pwd $PROJECT_DIR \
    $IMAGE \
    bash -c "
        pip install --user -e .
        pip install --user -r requirements.txt
        export PATH=\$HOME/.local/bin:\$PATH
        which mysave
        which myrun
    "

# --------------------
# CREATE RUN DIRECTORY
# --------------------


if [ ! -d "$RUN_DIR" ]; then

    CREATE_CMD="mysave solutions/$RUN_NAME \
        --problem $PROBLEM"

    # FEM NS/NSV problems require element choice
    if [[ "$PROBLEM" == nse2-fem || "$PROBLEM" == nsv2-fem || "$PROBLEM" == comp2-fem ]]; then
        CREATE_CMD="$CREATE_CMD --elements $ELEMENTS"
    fi

    # include mesh if defined
    if [ -n "$MESH" ]; then
        CREATE_CMD="$CREATE_CMD --mesh $MESH"
    fi

    # include MMS flag if declared
    MMS_FLAG=""

    if [ "$MMS" = "yes" ]; then
        MMS_FLAG="--mms"
    fi

    CREATE_CMD="$CREATE_CMD $MMS_FLAG"

    for setting in "${SETS[@]}"; do
        CREATE_CMD="$CREATE_CMD --set $setting"
    done

    if [ "$LIST_SETTINGS" = "yes" ]; then
        apptainer exec \
            --bind $PROJECT_DIR:$PROJECT_DIR \
            --pwd $PROJECT_DIR \
            $IMAGE \
            bash -c "
                export PATH=\$HOME/.local/bin:\$PATH
                mysave dummy \
                    --problem $PROBLEM \
                    ${ELEMENTS:+--elements $ELEMENTS} \
                    --list-settings
            "
        exit 0
    fi

    echo "Creating run directory:"
    echo "$CREATE_CMD"
	
    apptainer exec \
    	--bind $PROJECT_DIR:$PROJECT_DIR \
    	--pwd $PROJECT_DIR \
    	$IMAGE \
    	bash -c "
    	    export PATH=\$HOME/.local/bin:\$PATH
       	    $CREATE_CMD
    	"
fi

# --------------
# RUN SIMULATION
# --------------

cd "$RUN_DIR" || exit 1

# Define a unique, node-local cache directory using the Slurm Job ID
export PYOP2_CACHE_DIR=/tmp/pyop2_cache_${SLURM_JOB_ID}

mpirun --mca mpi_preconnect_all true \
    apptainer exec \
    --bind $PROJECT_DIR:$PROJECT_DIR \
    --pwd "$RUN_DIR" \
    --env PYOP2_CACHE_DIR=$PYOP2_CACHE_DIR \
    $IMAGE \
    bash -c "
        export PATH=\$HOME/.local/bin:\$PATH
        myrun .
    "