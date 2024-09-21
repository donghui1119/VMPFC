#!/bin/bash

# Donghui Song

# This Linux shell script was used to preprocess DTI data from inhouse dataset for VMPFC Project in MSN Lab @ Beijing Normal University；
# This script calls FSL's top-up and eddy to remove head motion and artifacts from the DTI data；
# topup is a tool for estimating and correcting susceptibility induced distortions（https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/topup）；
# eddy is a tool for correcting eddy currents and movements in diffusion data（https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/eddy）；
# Before running the sript , you need to install FSL (https://fsl.fmrib.ox.ac.uk/fsl/fslwiki). 



bids_dir="../..//VMPFC_BIDS/"

subjlist=$(cat ../../VMPFC_participants.txt | sed s/[[:space:]]//g);

data_dir="../../FSL_DTI_processed/preprocessed/"


for sub in $subjlist; do

{

bids_dwi_dir="dwi" 
bids_fmap_dir="fmap"

BVEC=$sub/$bids_dwi_dir/*.bvec
BVAL=$sub/$bids_dwi_dir/*.bval
DATA=$sub/$bids_dwi_dir/*dwi.nii.gz
AP_fmap=$sub/$bids_fmap_dir/*epi.nii.gz

dwidata="_acq-multiband_dir-PA_run-01_dwi.nii.gz"
bvecs="_acq-multiband_dir-PA_run-01_dwi.bvec"
bvals="_acq-multiband_dir-PA_run-01_dwi.bval"
fmapdata="_acq-multiband_dir-AP_run-01_epi.nii.gz"

# copy DTI data from bids_dir to data_dir

cd $bids_dir

mkdir -p $data_dir/$sub    
sub_data_dir=$data_dir/$sub

cp $BVEC -t $sub_data_dir
cp $BVEC -t $sub_data_dir
cp $BVAL -t $sub_data_dir
cp $DATA -t $sub_data_dir
cp $AP_fmap -t $sub_data_dir


cd $sub_data_dir

# extracting B0 Brain and creating a brain mask

fslroi $sub$dwidata PA1_brain 0 1
fslroi $sub$fmapdata AP1_brain 0 1

bet PA1_brain.nii.gz PA1_brain_bet -m -f 0.2

bet AP1_brain.nii.gz AP1_brain_bet -m -f 0.2


# concatenating images with different encoding directions


fslmerge -t AP1_PA1_brain AP1_brain PA1_brain 

fslmerge -t AP1_PA1_brain_bet AP1_brain_bet PA1_brain_bet


acq_param="acq_param.txt"


if [ ! -f "$acq_param" ]; then


echo -e "0 1 0 0.0428403\n0 -1 0 0.0428403">>acq_param.txt

fi


echo "start topup"

topup --imain=AP1_PA1_brain --datain=acq_param.txt --out=topup_AP1_PA1



index_file="dwi_index.txt"


if [ ! -f "$index_file" ]; then

for i in {1..133}; do echo "2">>dwi_index.txt;done

fi


echo "start applytopup"

applytopup --imain=$sub$dwidata --inindex=2 --datain=acq_param.txt --topup=topup_AP1_PA1 --method=jac --out=applytopup_PA_all


echo "start eddy"

eddy --imain=applytopup_PA_all --mask=PA1_brain_bet_mask --index=dwi_index.txt --acqp=acq_param.txt --bvecs=$sub$bvecs --bvals=$sub$bvals --fwhm=0 --topup=topup_AP1_PA1 --flm=quadratic --out=eddy_unwarped_images_topup


}&

  done