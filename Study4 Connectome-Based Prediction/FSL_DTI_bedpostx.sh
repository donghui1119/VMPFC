#!/bin/bash

# Donghuiui Song

# This Linux shell script was used to perform BEDPOSTX for DTI data from inhouse dataset for VMPFC Project in MSN Lab @ Beijing Normal University；
# BEDPOSTX stands for Bayesian Estimation of Diffusion Parameters Obtained using Sampling Techniques;
# The X stands for modelling Crossing Fibres. BEDPOSTX runs Markov Chain Monte Carlo sampling to build up distributions on diffusion parameters at each voxel;
# This is preparation for us to run probabilistic tractography （https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/FDT/UserGuide#BEDPOSTX); 
# if your computer with NVIDIA GPUs, I advise you instll latest FSL (version > 6.0.6);
# using Bedpostx GPU will offer accelerations dreamily (https://users.fmrib.ox.ac.uk/~moisesf/Bedpostx_GPU/index.html)

# input file including:

# data   -----   A 4-dimensional series of data volumes. This will include diffusion-weighted volumes and volume(s) with no diffusion weighting.
# nodif  -----   3D volume with no diffusion weighting
# nodif_brain_mask  -----  3D binary brain mask volume derived from running bet on nodif
# bvecs  -----  A text file containing a list of gradient directions applied during diffusion weighted volumes. The order of entries in this file must match the order of volumes in data.
# bvals ------  A text file containing a list of bvalues applied during each volume acquisition. The order of entries in this file must match the order of volumes in the input data and entries in the gradient directions text file.

# outpu file including:

# merged_thsamples ----- 4D volume - Samples from the distribution on theta
# merged_phsamples ----- Samples from the distribution on phi theta and phi together represent the principal diffusion direction in spherical polar co-ordinates
# merged_fsamples ----- 4D volume - Samples from the distribution on anisotropic volume fraction (see here).
# mean_thsamples ----- 3D Volume - Mean of distribution on theta
# mean_phsamples ----- 3D Volume - Mean of distribution on phi
# mean_fsamples ----- 3D Volume - Mean of distribution on f anisotropy
# dyadic_vectors ----- Mean of PDD distribution in vector form. Note that this file can be loaded into fslview for easy viewing of diffusion directions
# nodif ----- Single volume with no diffusion weighting - copied from input directory
# nodif_brain ----- brain extracted version of nodif - copied from input directory
# nodif_brain_mask ----- binary mask created from nodif_brain - copied from input directory


# the folder path after top-up and eddy correction
prep_dir="../../FSL_DTI_processed/preprocessed/" 

        
subjlist=$(cat ../../VMPFC_participants.txt | sed s/[[:space:]]//g);


for sub in $subjlist; do


# the folder path after bedpostx
bedpostX_dir="../../DTI_FSL_processed/bedpostx_data" 


# Set locations of files needed for BedpostX

BVEC=$prep_dir/$sub/*.bvec
BVAL=$prep_dir/$sub/*.bval
DATA=$prep_dir/$sub/*eddy_unwarped_images_topup.nii.gz
MASK=$prep_dir/$sub/*PA1_brain_bet_mask.nii.gz

# First we must create the input directory
       
cd $bedpostX_dir # Go to the DTI directory

mkdir -p $sub  # Make the BedpostX input directory

# Now we copy the files we need into that directory

cp $BVEC -t $bedpostX_dir/$sub
cp $BVAL -t $bedpostX_dir/$sub
cp $MASK -t $bedpostX_dir/$sub
cp $DATA -t $bedpostX_dir/$sub


# rename files to run bedpostx

cd $sub

mv *.bvec bvecs
mv *.bval bvals
mv *PA1_brain_bet_mask.nii.gz  nodif_brain_mask.nii.gz

DATA=$bedpostX_dir/$sub/*eddy_unwarped_images_topup.nii.gz

mv $DATA data.nii.gz


cd $bedpostX_dir


# run bedpostX

#bedpostx $sub -n "3" -w "1" -b "1000" # cpu version

bedpostx_gpu $sub -n "3" -w "1" -b "1000" # gpu version

# -n is number of fibers, -w is weight, and -b is the burnin, or number of iterations before starting the sampling

BEDPOSTX_RESULTS="../../DTI_FSL_processed/bedpost_results"

# move BedpostX directory to proper location

mv $sub.bedpostX $BEDPOSTX_RESULTS


done
