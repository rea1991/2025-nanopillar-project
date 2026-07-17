#!/usr/bin/env bash

# The following commands is used to:
# *) stop when something goes wrong (-e)
# *) not tolerate use of undefined variables (-u)
# *) detect failures inside pipelines, not only in the last command (-o pipefail)
set -euo pipefail

############################
# CONFIG HANDLING
############################

# Default config file path:
CONFIG_FILE="${CONFIG_FILE:-data/input/configs/reconstruct.conf}"

# Load config file
# shellcheck source=/dev/null
. "$CONFIG_FILE"

############################
# CONSTANT COLORS
############################
RED=$'\e[31m'
NC=$'\e[0m'

############################
# LOOP OVER ALL NUCLEI FILES
############################

for HEIGHT in "1000nm" "1600nm"; do

  for PITCH in "2umpitch" "3umpitch" "4umpitch" "control"; do

    NUCLEI_DIR="${NUCLEI_BASE_DIR}/${REP}/coordinate_files/nuclei/${TIME}/${HEIGHT}/${PITCH}"

    for NUCLEI_COORD in "$NUCLEI_DIR"/*.npy; do

      # Skip this iteration if glob doesn't match anything
      [ -e "$NUCLEI_COORD" ] || continue

      # Strip directory and extension
      # Example filename: 250911_HeLaHp1_s2_p4_1000nm_2umpitch_1_nuc1_physical_coords.npy
      FILENAME=$(basename "$NUCLEI_COORD" .npy)

      # Remove the trailing `_physical_coords` to get FILE_ID
      FILE_ID="${FILENAME%_physical_coords}"

      ############################
      # DERIVED VARIABLES FROM FILE_ID
      ############################
      BASE_ID="${FILE_ID%_*}"    # everything before last `_nucX`
      NUC_ID="${FILE_ID##*_}"    # nuc1, nuc2, ...
      PITCH=$(echo "$FILE_ID" | cut -d'_' -f7)

      # Base coordinate dir, i.e., the parent of the folder containing pillar coordinates
      BASE_COORD_DIR=${NUCLEI_DIR%/*/*/*/*/*}

      # Pillars coord path constructed from FILE_ID
      PILLARS_COORD="${BASE_COORD_DIR}/pillars/${TIME}/${HEIGHT}/${PITCH}/${FILE_ID}_pillar_physical_coords.npz"

      ############################
      # FOR EACH FILE: RUN WITH AND WITHOUT PILLARS
      ############################

      attempt=1
      start_time=$(date +%s)

      echo
      echo "${RED}Approximating ${FILE_ID} with USE_PILLARS=${USE_PILLARS}${NC}"

      # Final output folder depends on USE_PILLARS
      OUTPUT_FOLDER="${OUTPUT_BASE}/${REP}/${TIME}/${HEIGHT}/${PITCH}/${BASE_ID}/${NUC_ID}/"

      # Make sure output folder exists (needed for logs and results)
      mkdir -p "$OUTPUT_FOLDER"

      ############################
      # RUN COMMAND
      ############################

      cmd=(
        python geometry_processing/helpers/approximate_nucleus_surface.py
        "$NUCLEI_COORD"
      )

      if [ "$USE_PILLARS" = true ]; then
        cmd+=(--pillars-coords "$PILLARS_COORD")
      fi

      cmd+=(
        --output-folder "$OUTPUT_FOLDER"
        --merge-close-vertices-thresh 100
        --apply-surface-subdivision
      )

      while :; do
        echo "Attempt $attempt ..."

        # Put logfile into the OUTPUT_FOLDER
        LOGFILE="${OUTPUT_FOLDER}/cmd_${FILE_ID}_pillars-${USE_PILLARS}_attempt_${attempt}.log"

        if "${cmd[@]}" >"$LOGFILE" 2>&1; then
            if grep -q "\[ERROR\] Failed to close loop" "$LOGFILE"; then
                echo "Detected '[ERROR] Failed to close loop' in output."
            else
                echo "Success on attempt $attempt."
                cat "$LOGFILE"
                break
            fi
        else
            echo "Run failed with exit code $?"
        fi

        if (( attempt >= MAX_RETRIES )); then
            echo "Reached max retries ($MAX_RETRIES). Giving up."
            echo "Last log in $LOGFILE"
        fi

        attempt=$(( attempt + 1 ))
        sleep 1
      done

      # Execution time
      end_time=$(date +%s)
      elapsed=$(( end_time - start_time ))
      minutes=$(( elapsed / 60 ))
      seconds=$(( elapsed % 60 ))
      if [ "$minutes" -gt 0 ]; then
        elapsed_str="${minutes}m $(printf '%02d' "$seconds")s"
      else
        elapsed_str="${seconds}s"
      fi
      echo "Execution time for FILE_ID=${FILE_ID} USE_PILLARS=${USE_PILLARS}: ${elapsed_str}"

    done
  done
done
