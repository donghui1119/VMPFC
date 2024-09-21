#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr 27 18:23:56 2023

@author: Donghui Song
"""

import os
import numpy as np
import pandas as pd
import nibabel as nb
from pathlib import Path
from nilearn import maskers
from nilearn.image import resample_to_img


datadir="../WangLab_VMPFC_Dataset_REST_Prep/"
subject_list="../vmpfc_participants.csv"
subjects=pd.read_csv(subject_list).Subject


seed_dir="../datasets/VMPFC2T1w/"


target_list="../datasets/targets_name_list.csv"

target_dir="../datasets/Labeled_BNA_C_T1w"

targets=pd.read_csv(target_list).BNA_target


resultsdir="../datasets/FC_T1w"


for sub in subjects: 
    


    rest_t1w_img=datadir+"/"+sub+"_task-resting_run-01_space-T1w_desc-preproc_bold.nii.gz"

    seed=seed_dir+"/"+sub+"/"+sub+"_VMPFC2T1w.nii.gz"
 
    t1w_img2seed=resample_to_img(rest_t1w_img,seed)

    # ROI_mask_data=nb.load(seed).get_fdata()

    # num_voxel=np.sum(ROI_mask_data>0)

    # # ts_n=nb.load(rest_t1w_img).get_fdata().shape[3]
    # ts_n=240
    # all_vmpfc_ts=np.zeros((ts_n,num_voxel))

    seed_masker=maskers.NiftiMasker(mask_img=seed,smoothing_fwhm=6,standardize=True,
                                       detrend=True,low_pass=0.1, high_pass=0.01,high_variance_confounds=True,
                                       t_r=2,mask_strategy='epi')


    seed_time_series=seed_masker.fit_transform(t1w_img2seed)



    
    for target in targets:
    
        target_img=target_dir+'/'+sub+"_BAS_T1w_Labeled/"+target+".nii.gz"

        result=os.path.join(resultsdir,sub,"seeds_to_"+target+".nii.gz")

        if not Path(os.path.join(resultsdir,sub)).exists():
            os.makedirs(resultsdir+'/'+sub)
        


        target_masker=maskers.NiftiMasker(mask_img=target_img,smoothing_fwhm=6,standardize=True,
                                       detrend=True,low_pass=0.1, high_pass=0.01,high_variance_confounds=True,
                                       t_r=2,mask_strategy='epi')


        target_ts=target_masker.fit_transform(t1w_img2seed)

        mean_target_ts=np.mean(target_ts,axis=1)



        seed_to_target_corr=np.dot(seed_time_series.T,mean_target_ts)/mean_target_ts.shape[0]

        corr_img=seed_masker.inverse_transform(seed_to_target_corr.T)

        corr_img.to_filename(result)
    
    