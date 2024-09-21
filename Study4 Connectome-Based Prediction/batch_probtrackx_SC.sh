#!/bin/bash

#Donghui Song

subject_list=$(cat ../datasets/vmpfc_participants.txt | sed s/[[:space:]]//g);

for subj in $subject_list

do

echo  $subj 



targetslist=../datasets/targets_list/${subj}_targets_list.txt


sudo sed -i "s|sub-002|${subj}|g" ${targetslist}


if [ ! -d ../datasets/VMPFC2BNA_C_targets_Probtrackx/${subj} ]; then

mkdir ../datasets/VMPFC2BNA_C_targets_Probtrackx/${subj}

fi

echo "probtrackx for ${subj}"

probtrackx2_gpu -x  ../datasets/VMPFC2T1w/${subj}/${subj}_VMPFC2T1w.nii.gz \
-l --onewaycondition -c 0.2 -S 2000 --steplength=0.5 -P 5000 --fibthresh=0.01 --distthresh=0.0 --sampvox=0.0 \
--xfm=../datasets/DTI2T1w/${subj}/${subj}_T1w2DTI.mat \
--invxfm=../datasets/DTI2T1w/${subj}/${subj}_DTI2T1w.mat \
--forcedir --opd -s ../WangLab_VMPFC_Dataset_DTI_Prep/bedpost_results/${subj}.bedpostX/merged \
-m ../datasets/DTI2T1w/${subj}/${subj}_nodif_brain_mask.nii.gz \
--dir=../datasets/VMPFC2BNA_C_targets_Probtrackx/${subj} --targetmasks=${targetslist} --os2t


done
