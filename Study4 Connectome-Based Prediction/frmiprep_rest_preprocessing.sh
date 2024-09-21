#!/bin/bash

# @Donghui Song

#This Linux shell script was used to preprocess fmri data from inhouse dataset for VMPFC Project in MSN Lab @ Beijing Normal University. 
#Before running fmriprep docker, you need to install docker and fmriprep. 
#For specific parameter settings, please refer to the official documentation from fmriprep （https://fmriprep.org/en/stable/）.

subjlist=$(cat ../../VMPFC_participants.txt | sed s/[[:space:]]//g);

for sub in $subjlist; do

fmriprep-docker /../../VMPFC_BIDS /../../derivatives -w ../../derivatives --write-graph --output-spaces  MNI152NLin2009cAsym T1w  --participant-label $sub - --fs-no-reconall --fs-license-file ../../license.txt 
 
done


