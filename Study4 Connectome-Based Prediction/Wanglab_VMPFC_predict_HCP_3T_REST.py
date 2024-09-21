#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan  9 00:59:08 2024

@author: DonghuiSong
"""




import numpy as np
import pandas as pd
import nibabel as nb
from sklearn import linear_model
from sklearn import preprocessing
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.model_selection import train_test_split,cross_val_score,cross_val_predict,cross_validate


subject_list="../dataset/vmpfc_participants.csv"
subjects=pd.read_csv(subject_list).Subject

output_path="../Wanglab_VMPFC_prediction_HCP_3T/rest_3T"

filename=pd.ExcelWriter(output_path+"/VMPFC_prediction_real_corr.xlsx")



file_dir="../HCP_3T_Prediction"

seed_list="../datasets/targets_name_list.csv"

seeds=pd.read_csv(seed_list).BNA_target



all_dti_sc=[]

all_sub_dti_sc=[]


all_rest_fc=[]

all_sub_rest_fc=[]


all_social_contrast=[]

all_reward_contrast=[]

all_emotion_contrast=[]



for i, subj in  enumerate(subjects):
    
 
    print(subj)

    sub_rest_fc=[]

    sub_dti_sc=[]


    for i, seed in enumerate(seeds):
    
        mask="../datasets/VMPFC2T1w/"+subj+"/"+subj+"_VMPFC2T1w.nii.gz"

        mask_data=nb.load(mask).get_fdata()


        rest_fc="../datasets/FC_T1w/"+subj+"/seeds_to_"+seed+".nii.gz"
        rest_fc=nb.load(rest_fc).get_fdata()
        rest_masked_T1_seed=rest_fc[mask_data>0]
        sub_rest_fc.append(rest_masked_T1_seed)
        sub_rest_fc2=np.array(sub_rest_fc).T
        

        dti_sc="../datasets/VMPFC2BNA_C_targets_Probtrackx/"+subj+"/seeds_to_"+seed+".nii.gz"
        dti_sc=nb.load(dti_sc).get_fdata()
        dti_masked_T1_seed=dti_sc[mask_data>0]
        sub_dti_sc.append(dti_masked_T1_seed)
        sub_dti_sc2=np.array(sub_dti_sc).T
         

    all_sub_rest_fc.append(sub_rest_fc2) 

    all_sub_dti_sc.append(sub_dti_sc2) 
    
  
    
    mask="../datasets/VMPFC2T1w/"+subj+"/"+subj+"_VMPFC2T1w.nii.gz"

    mask_data=nb.load(mask).get_fdata()



    social_contrast="../WangLab_VMPFC_Dataset_Task_T1w_FSL/tom_2nd/"+subj+".gfeat/cope1.feat/stats/zstat1.nii.gz"
    
    social_contrast_data=nb.load(social_contrast).get_fdata()

    masked_social_contrast=social_contrast_data[mask_data>0]

    all_social_contrast.append(masked_social_contrast.T)



    reward_contrast="../WangLab_VMPFC_Dataset_Task_T1w_FSL/gam_2nd/"+subj+".gfeat/cope1.feat/stats/zstat1.nii.gz"
    
    reward_contrast_data=nb.load(reward_contrast).get_fdata()

    masked_reward_contrast=reward_contrast_data[mask_data>0]

    all_reward_contrast.append(masked_reward_contrast.T)



    emotion_contrast="../WangLab_VMPFC_Dataset_Task_T1w_FSL/ert_2nd/"+subj+".gfeat/cope3.feat/stats/zstat1.nii.gz"
    
    emotion_contrast_data=nb.load(emotion_contrast).get_fdata()

    masked_emotion_contrast=emotion_contrast_data[mask_data>0]

    all_emotion_contrast.append(masked_emotion_contrast.T)









zscore_all_sub_dti_sc=np.vstack((preprocessing.scale(all_sub_dti_sc[0]),preprocessing.scale(all_sub_dti_sc[1]),preprocessing.scale(all_sub_dti_sc[2]),
                                   preprocessing.scale(all_sub_dti_sc[3]),preprocessing.scale(all_sub_dti_sc[4]),preprocessing.scale(all_sub_dti_sc[5]),
                                   preprocessing.scale(all_sub_dti_sc[6]),preprocessing.scale(all_sub_dti_sc[7]),preprocessing.scale(all_sub_dti_sc[8]),
                                   preprocessing.scale(all_sub_dti_sc[9]),preprocessing.scale(all_sub_dti_sc[10]),preprocessing.scale(all_sub_dti_sc[11]),
                                   preprocessing.scale(all_sub_dti_sc[12]),preprocessing.scale(all_sub_dti_sc[13]),preprocessing.scale(all_sub_dti_sc[14]),
                                   preprocessing.scale(all_sub_dti_sc[15]),preprocessing.scale(all_sub_dti_sc[16]),preprocessing.scale(all_sub_dti_sc[17]),
                                   preprocessing.scale(all_sub_dti_sc[18]),preprocessing.scale(all_sub_dti_sc[19]),preprocessing.scale(all_sub_dti_sc[20]),
                                   preprocessing.scale(all_sub_dti_sc[21]),preprocessing.scale(all_sub_dti_sc[22]),preprocessing.scale(all_sub_dti_sc[23]),
                                   preprocessing.scale(all_sub_dti_sc[24]),preprocessing.scale(all_sub_dti_sc[25]),preprocessing.scale(all_sub_dti_sc[26]),
                                   preprocessing.scale(all_sub_dti_sc[27]),preprocessing.scale(all_sub_dti_sc[28]),preprocessing.scale(all_sub_dti_sc[29]),
                                   preprocessing.scale(all_sub_dti_sc[30]),preprocessing.scale(all_sub_dti_sc[31]),preprocessing.scale(all_sub_dti_sc[32]),
                                   preprocessing.scale(all_sub_dti_sc[33]),preprocessing.scale(all_sub_dti_sc[34]),preprocessing.scale(all_sub_rest_fc[35]),
                                   preprocessing.scale(all_sub_rest_fc[36]),preprocessing.scale(all_sub_rest_fc[37]),preprocessing.scale(all_sub_dti_sc[38]),
                                   preprocessing.scale(all_sub_rest_fc[39]),preprocessing.scale(all_sub_rest_fc[40]),preprocessing.scale(all_sub_rest_fc[41])))



zscore_all_sub_rest_fc=np.vstack((preprocessing.scale(all_sub_rest_fc[0]),preprocessing.scale(all_sub_rest_fc[1]),preprocessing.scale(all_sub_rest_fc[2]),
                                   preprocessing.scale(all_sub_rest_fc[3]),preprocessing.scale(all_sub_rest_fc[4]),preprocessing.scale(all_sub_rest_fc[5]),
                                   preprocessing.scale(all_sub_rest_fc[6]),preprocessing.scale(all_sub_rest_fc[7]),preprocessing.scale(all_sub_rest_fc[8]),
                                   preprocessing.scale(all_sub_rest_fc[9]),preprocessing.scale(all_sub_rest_fc[10]),preprocessing.scale(all_sub_rest_fc[11]),
                                   preprocessing.scale(all_sub_rest_fc[12]),preprocessing.scale(all_sub_rest_fc[13]),preprocessing.scale(all_sub_rest_fc[14]),
                                   preprocessing.scale(all_sub_rest_fc[15]),preprocessing.scale(all_sub_rest_fc[16]),preprocessing.scale(all_sub_rest_fc[17]),
                                   preprocessing.scale(all_sub_rest_fc[18]),preprocessing.scale(all_sub_rest_fc[19]),preprocessing.scale(all_sub_rest_fc[20]),
                                   preprocessing.scale(all_sub_rest_fc[21]),preprocessing.scale(all_sub_rest_fc[22]),preprocessing.scale(all_sub_rest_fc[23]),
                                   preprocessing.scale(all_sub_rest_fc[24]),preprocessing.scale(all_sub_rest_fc[25]),preprocessing.scale(all_sub_rest_fc[26]),
                                   preprocessing.scale(all_sub_rest_fc[27]),preprocessing.scale(all_sub_rest_fc[28]),preprocessing.scale(all_sub_rest_fc[29]),
                                   preprocessing.scale(all_sub_rest_fc[30]),preprocessing.scale(all_sub_rest_fc[31]),preprocessing.scale(all_sub_rest_fc[32]),
                                   preprocessing.scale(all_sub_rest_fc[33]),preprocessing.scale(all_sub_rest_fc[34]),preprocessing.scale(all_sub_rest_fc[35]),
                                   preprocessing.scale(all_sub_rest_fc[36]),preprocessing.scale(all_sub_rest_fc[37]),preprocessing.scale(all_sub_rest_fc[38]),
                                   preprocessing.scale(all_sub_rest_fc[39]),preprocessing.scale(all_sub_rest_fc[40]),preprocessing.scale(all_sub_rest_fc[41])))







zscore_social_contrast=np.hstack((preprocessing.scale(all_social_contrast[0]),preprocessing.scale(all_social_contrast[1]),preprocessing.scale(all_social_contrast[2]),
                             preprocessing.scale(all_social_contrast[3]),preprocessing.scale(all_social_contrast[4]),preprocessing.scale(all_social_contrast[5]),
                             preprocessing.scale(all_social_contrast[6]),preprocessing.scale(all_social_contrast[7]),preprocessing.scale(all_social_contrast[8]),
                             preprocessing.scale(all_social_contrast[9]),preprocessing.scale(all_social_contrast[10]),preprocessing.scale(all_social_contrast[11]),
                             preprocessing.scale(all_social_contrast[12]),preprocessing.scale(all_social_contrast[13]),preprocessing.scale(all_social_contrast[14]),
                             preprocessing.scale(all_social_contrast[15]),preprocessing.scale(all_social_contrast[16]),preprocessing.scale(all_social_contrast[17]),
                             preprocessing.scale(all_social_contrast[18]),preprocessing.scale(all_social_contrast[19]),preprocessing.scale(all_social_contrast[20]),
                             preprocessing.scale(all_social_contrast[21]),preprocessing.scale(all_social_contrast[22]),preprocessing.scale(all_social_contrast[23]),
                             preprocessing.scale(all_social_contrast[24]),preprocessing.scale(all_social_contrast[25]),preprocessing.scale(all_social_contrast[26]),
                             preprocessing.scale(all_social_contrast[27]),preprocessing.scale(all_social_contrast[28]),preprocessing.scale(all_social_contrast[29]),
                             preprocessing.scale(all_social_contrast[30]),preprocessing.scale(all_social_contrast[31]),preprocessing.scale(all_social_contrast[32]),
                             preprocessing.scale(all_social_contrast[33]),preprocessing.scale(all_social_contrast[34]),preprocessing.scale(all_social_contrast[35]),
                             preprocessing.scale(all_social_contrast[36]),preprocessing.scale(all_social_contrast[37]),preprocessing.scale(all_social_contrast[38]),
                             preprocessing.scale(all_social_contrast[39]),preprocessing.scale(all_social_contrast[40]),preprocessing.scale(all_social_contrast[41])))



zscore_reward_contrast=np.hstack((preprocessing.scale(all_reward_contrast[0]),preprocessing.scale(all_reward_contrast[1]),preprocessing.scale(all_reward_contrast[2]),
                             preprocessing.scale(all_reward_contrast[3]),preprocessing.scale(all_reward_contrast[4]),preprocessing.scale(all_reward_contrast[5]),
                             preprocessing.scale(all_reward_contrast[6]),preprocessing.scale(all_reward_contrast[7]),preprocessing.scale(all_reward_contrast[8]),
                             preprocessing.scale(all_reward_contrast[9]),preprocessing.scale(all_reward_contrast[10]),preprocessing.scale(all_reward_contrast[11]),
                             preprocessing.scale(all_reward_contrast[12]),preprocessing.scale(all_reward_contrast[13]),preprocessing.scale(all_reward_contrast[14]),
                             preprocessing.scale(all_reward_contrast[15]),preprocessing.scale(all_reward_contrast[16]),preprocessing.scale(all_reward_contrast[17]),
                             preprocessing.scale(all_reward_contrast[18]),preprocessing.scale(all_reward_contrast[19]),preprocessing.scale(all_reward_contrast[20]),
                             preprocessing.scale(all_reward_contrast[21]),preprocessing.scale(all_reward_contrast[22]),preprocessing.scale(all_reward_contrast[23]),
                             preprocessing.scale(all_reward_contrast[24]),preprocessing.scale(all_reward_contrast[25]),preprocessing.scale(all_reward_contrast[26]),
                             preprocessing.scale(all_reward_contrast[27]),preprocessing.scale(all_reward_contrast[28]),preprocessing.scale(all_reward_contrast[29]),
                             preprocessing.scale(all_reward_contrast[30]),preprocessing.scale(all_reward_contrast[31]),preprocessing.scale(all_reward_contrast[32]),
                             preprocessing.scale(all_reward_contrast[33]),preprocessing.scale(all_reward_contrast[34]),preprocessing.scale(all_reward_contrast[35]),
                             preprocessing.scale(all_reward_contrast[36]),preprocessing.scale(all_reward_contrast[37]),preprocessing.scale(all_reward_contrast[38]),
                             preprocessing.scale(all_reward_contrast[39]),preprocessing.scale(all_reward_contrast[40]),preprocessing.scale(all_reward_contrast[41])))



zscore_emotion_contrast=np.hstack((preprocessing.scale(all_emotion_contrast[0]),preprocessing.scale(all_emotion_contrast[1]),preprocessing.scale(all_emotion_contrast[2]),
                             preprocessing.scale(all_emotion_contrast[3]),preprocessing.scale(all_emotion_contrast[4]),preprocessing.scale(all_emotion_contrast[5]),
                             preprocessing.scale(all_emotion_contrast[6]),preprocessing.scale(all_emotion_contrast[7]),preprocessing.scale(all_emotion_contrast[8]),
                             preprocessing.scale(all_emotion_contrast[9]),preprocessing.scale(all_emotion_contrast[10]),preprocessing.scale(all_emotion_contrast[11]),
                             preprocessing.scale(all_emotion_contrast[12]),preprocessing.scale(all_emotion_contrast[13]),preprocessing.scale(all_emotion_contrast[14]),
                             preprocessing.scale(all_emotion_contrast[15]),preprocessing.scale(all_emotion_contrast[16]),preprocessing.scale(all_emotion_contrast[17]),
                             preprocessing.scale(all_emotion_contrast[18]),preprocessing.scale(all_emotion_contrast[19]),preprocessing.scale(all_emotion_contrast[20]),
                             preprocessing.scale(all_emotion_contrast[21]),preprocessing.scale(all_emotion_contrast[22]),preprocessing.scale(all_emotion_contrast[23]),
                             preprocessing.scale(all_emotion_contrast[24]),preprocessing.scale(all_emotion_contrast[25]),preprocessing.scale(all_emotion_contrast[26]),
                             preprocessing.scale(all_emotion_contrast[27]),preprocessing.scale(all_emotion_contrast[28]),preprocessing.scale(all_emotion_contrast[29]),
                             preprocessing.scale(all_emotion_contrast[30]),preprocessing.scale(all_emotion_contrast[31]),preprocessing.scale(all_emotion_contrast[32]),
                             preprocessing.scale(all_emotion_contrast[33]),preprocessing.scale(all_emotion_contrast[34]),preprocessing.scale(all_emotion_contrast[35]),
                             preprocessing.scale(all_emotion_contrast[36]),preprocessing.scale(all_emotion_contrast[37]),preprocessing.scale(all_emotion_contrast[38]),
                             preprocessing.scale(all_emotion_contrast[39]),preprocessing.scale(all_emotion_contrast[40]),preprocessing.scale(all_emotion_contrast[41])))




#LinearRegression



# DTI predictive task


logo=LeaveOneGroupOut()

regr  = linear_model.LinearRegression()

social_regr=regr.fit(zscore_all_sub_dti_sc,zscore_social_contrast)

reward_regr=regr.fit(zscore_all_sub_dti_sc,zscore_reward_contrast)

emotion_regr=regr.fit(zscore_all_sub_dti_sc,zscore_emotion_contrast)


social_regr_rest=regr.fit(zscore_all_sub_rest_fc,zscore_social_contrast)

reward_regr_rest=regr.fit(zscore_all_sub_rest_fc,zscore_reward_contrast)

emotion_regr_rest=regr.fit(zscore_all_sub_rest_fc,zscore_emotion_contrast)




hcp_subject_list="../datasets/HCP_3T_Task_subjlist_n32.csv"

hcp_subjects=pd.read_csv(hcp_subject_list).Subject

hcp_file_dir="../datasets/"


hcp_all_sub_dti_sc=[]
hcp_all_sub_rest_fc=[]

hcp_all_social_contrast=[]

hcp_all_reward_contrast=[]

hcp_all_emotion_contrast=[]

mni_mask="../datasets/VMPFC_mask.nii"

mni_mask_data=nb.load(mni_mask).get_fdata()

for i, hcp_subj in  enumerate(hcp_subjects):
    
    hcp_subj=str(hcp_subj)
    print(hcp_subj)



    hcp_sub_dti_sc=[]
    hcp_sub_rest_fc=[]


    for i, seed in enumerate(seeds):
     

        hcp_dti_sc=file_dir+"/SC_Probtrackx_3T/"+hcp_subj+"/seeds_to_"+seed+".nii.gz"
        hcp_dti_sc=nb.load(hcp_dti_sc).get_fdata()
        hcp_dti_masked_seed=hcp_dti_sc[mni_mask_data>0]
        hcp_sub_dti_sc.append(hcp_dti_masked_seed)
        hcp_sub_dti_sc2=np.array(hcp_sub_dti_sc).T
        
        
        hcp_rest_fc=file_dir+"/FC_3T/"+hcp_subj+"/seeds_to_"+seed+".nii.gz"
        hcp_rest_fc=nb.load(hcp_rest_fc).get_fdata()
        hcp_rest_masked_seed=hcp_rest_fc[mni_mask_data>0]
        hcp_sub_rest_fc.append(hcp_rest_masked_seed)
        hcp_sub_rest_fc2=np.array(hcp_sub_rest_fc).T
         
        
        
         


    hcp_all_sub_dti_sc.append(hcp_sub_dti_sc2)
    hcp_all_sub_rest_fc.append(hcp_sub_rest_fc2) 
    
    
    hcp_social_contrast=hcp_file_dir+"/Task/"+hcp_subj+"/tfMRI_SOCIAL/tfMRI_SOCIAL_hp200_s4.gfeat/cope6.feat/stats/zstat1.nii.gz"
    
    hcp_social_contrast_data=nb.load(hcp_social_contrast).get_fdata()

    hcp_masked_social_contrast=hcp_social_contrast_data[mni_mask_data>0]

    hcp_all_social_contrast.append(hcp_masked_social_contrast.T)
    
    
    
    
    hcp_reward_contrast=file_dir+"/Task/"+hcp_subj+"/tfMRI_GAMBLING/tfMRI_GAMBLING_hp200_s4.gfeat/cope6.feat/stats/zstat1.nii.gz"
    
    hcp_reward_contrast_data=nb.load(hcp_reward_contrast).get_fdata()

    hcp_masked_reward_contrast=hcp_reward_contrast_data[mni_mask_data>0]

    hcp_all_reward_contrast.append(hcp_masked_reward_contrast.T)



    hcp_emotion_contrast=file_dir+"/Task/"+hcp_subj+"/tfMRI_EMOTION/tfMRI_EMOTION_hp200_s4.gfeat/cope1.feat/stats/zstat1.nii.gz"
   
    hcp_emotion_contrast_data=nb.load(hcp_emotion_contrast).get_fdata()

    hcp_masked_emotion_contrast=hcp_emotion_contrast_data[mni_mask_data>0]

    hcp_all_emotion_contrast.append(hcp_masked_emotion_contrast.T)

    
    
    


hcp_zscore_social_contrast=np.hstack((preprocessing.scale(hcp_all_social_contrast[0]),preprocessing.scale(hcp_all_social_contrast[1]),preprocessing.scale(hcp_all_social_contrast[2]),
                             preprocessing.scale(hcp_all_social_contrast[3]),preprocessing.scale(hcp_all_social_contrast[4]),preprocessing.scale(hcp_all_social_contrast[5]),
                             preprocessing.scale(hcp_all_social_contrast[6]),preprocessing.scale(hcp_all_social_contrast[7]),preprocessing.scale(hcp_all_social_contrast[8]),
                             preprocessing.scale(hcp_all_social_contrast[9]),preprocessing.scale(hcp_all_social_contrast[10]),preprocessing.scale(hcp_all_social_contrast[11]),
                             preprocessing.scale(hcp_all_social_contrast[12]),preprocessing.scale(hcp_all_social_contrast[13]),preprocessing.scale(hcp_all_social_contrast[14]),
                             preprocessing.scale(hcp_all_social_contrast[15]),preprocessing.scale(hcp_all_social_contrast[16]),preprocessing.scale(hcp_all_social_contrast[17]),
                             preprocessing.scale(hcp_all_social_contrast[18]),preprocessing.scale(hcp_all_social_contrast[19]),preprocessing.scale(hcp_all_social_contrast[20]),
                             preprocessing.scale(hcp_all_social_contrast[21]),preprocessing.scale(hcp_all_social_contrast[22]),preprocessing.scale(hcp_all_social_contrast[23]),
                             preprocessing.scale(hcp_all_social_contrast[24]),preprocessing.scale(hcp_all_social_contrast[25]),preprocessing.scale(hcp_all_social_contrast[26]),
                             preprocessing.scale(hcp_all_social_contrast[27]),preprocessing.scale(hcp_all_social_contrast[28]),preprocessing.scale(hcp_all_social_contrast[29]),
                             preprocessing.scale(hcp_all_social_contrast[30]),preprocessing.scale(hcp_all_social_contrast[31])))




hcp_zscore_reward_contrast=np.hstack((preprocessing.scale(hcp_all_reward_contrast[0]),preprocessing.scale(hcp_all_reward_contrast[1]),preprocessing.scale(hcp_all_reward_contrast[2]),
                             preprocessing.scale(hcp_all_reward_contrast[3]),preprocessing.scale(hcp_all_reward_contrast[4]),preprocessing.scale(hcp_all_reward_contrast[5]),
                             preprocessing.scale(hcp_all_reward_contrast[6]),preprocessing.scale(hcp_all_reward_contrast[7]),preprocessing.scale(hcp_all_reward_contrast[8]),
                             preprocessing.scale(hcp_all_reward_contrast[9]),preprocessing.scale(hcp_all_reward_contrast[10]),preprocessing.scale(hcp_all_reward_contrast[11]),
                             preprocessing.scale(hcp_all_reward_contrast[12]),preprocessing.scale(hcp_all_reward_contrast[13]),preprocessing.scale(hcp_all_reward_contrast[14]),
                             preprocessing.scale(hcp_all_reward_contrast[15]),preprocessing.scale(hcp_all_reward_contrast[16]),preprocessing.scale(hcp_all_reward_contrast[17]),
                             preprocessing.scale(hcp_all_reward_contrast[18]),preprocessing.scale(hcp_all_reward_contrast[19]),preprocessing.scale(hcp_all_reward_contrast[20]),
                             preprocessing.scale(hcp_all_reward_contrast[21]),preprocessing.scale(hcp_all_reward_contrast[22]),preprocessing.scale(hcp_all_reward_contrast[23]),
                             preprocessing.scale(hcp_all_reward_contrast[24]),preprocessing.scale(hcp_all_reward_contrast[25]),preprocessing.scale(hcp_all_reward_contrast[26]),
                             preprocessing.scale(hcp_all_reward_contrast[27]),preprocessing.scale(hcp_all_reward_contrast[28]),preprocessing.scale(hcp_all_reward_contrast[29]),
                             preprocessing.scale(hcp_all_reward_contrast[30]),preprocessing.scale(hcp_all_reward_contrast[31])))



hcp_zscore_emotion_contrast=np.hstack((preprocessing.scale(hcp_all_emotion_contrast[0]),preprocessing.scale(hcp_all_emotion_contrast[1]),preprocessing.scale(hcp_all_emotion_contrast[2]),
                             preprocessing.scale(hcp_all_emotion_contrast[3]),preprocessing.scale(hcp_all_emotion_contrast[4]),preprocessing.scale(hcp_all_emotion_contrast[5]),
                             preprocessing.scale(hcp_all_emotion_contrast[6]),preprocessing.scale(hcp_all_emotion_contrast[7]),preprocessing.scale(hcp_all_emotion_contrast[8]),
                             preprocessing.scale(hcp_all_emotion_contrast[9]),preprocessing.scale(hcp_all_emotion_contrast[10]),preprocessing.scale(hcp_all_emotion_contrast[11]),
                             preprocessing.scale(hcp_all_emotion_contrast[12]),preprocessing.scale(hcp_all_emotion_contrast[13]),preprocessing.scale(hcp_all_emotion_contrast[14]),
                             preprocessing.scale(hcp_all_emotion_contrast[15]),preprocessing.scale(hcp_all_emotion_contrast[16]),preprocessing.scale(hcp_all_emotion_contrast[17]),
                             preprocessing.scale(hcp_all_emotion_contrast[18]),preprocessing.scale(hcp_all_emotion_contrast[19]),preprocessing.scale(hcp_all_emotion_contrast[20]),
                             preprocessing.scale(hcp_all_emotion_contrast[21]),preprocessing.scale(hcp_all_emotion_contrast[22]),preprocessing.scale(hcp_all_emotion_contrast[23]),
                             preprocessing.scale(hcp_all_emotion_contrast[24]),preprocessing.scale(hcp_all_emotion_contrast[25]),preprocessing.scale(hcp_all_emotion_contrast[26]),
                             preprocessing.scale(hcp_all_emotion_contrast[27]),preprocessing.scale(hcp_all_emotion_contrast[28]),preprocessing.scale(hcp_all_emotion_contrast[29]),
                             preprocessing.scale(hcp_all_emotion_contrast[30]),preprocessing.scale(hcp_all_emotion_contrast[31])))





hcp_zscore_all_sub_dti_sc=np.vstack((preprocessing.scale(hcp_all_sub_dti_sc[0]),preprocessing.scale(hcp_all_sub_dti_sc[1]),preprocessing.scale(hcp_all_sub_dti_sc[2]),
                                   preprocessing.scale(hcp_all_sub_dti_sc[3]),preprocessing.scale(hcp_all_sub_dti_sc[4]),preprocessing.scale(hcp_all_sub_dti_sc[5]),
                                   preprocessing.scale(hcp_all_sub_dti_sc[6]),preprocessing.scale(hcp_all_sub_dti_sc[7]),preprocessing.scale(hcp_all_sub_dti_sc[8]),
                                   preprocessing.scale(hcp_all_sub_dti_sc[9]),preprocessing.scale(hcp_all_sub_dti_sc[10]),preprocessing.scale(hcp_all_sub_dti_sc[11]),
                                   preprocessing.scale(hcp_all_sub_dti_sc[12]),preprocessing.scale(hcp_all_sub_dti_sc[13]),preprocessing.scale(hcp_all_sub_dti_sc[14]),
                                   preprocessing.scale(hcp_all_sub_dti_sc[15]),preprocessing.scale(hcp_all_sub_dti_sc[16]),preprocessing.scale(hcp_all_sub_dti_sc[17]),
                                   preprocessing.scale(hcp_all_sub_dti_sc[18]),preprocessing.scale(hcp_all_sub_dti_sc[19]),preprocessing.scale(hcp_all_sub_dti_sc[20]),
                                   preprocessing.scale(hcp_all_sub_dti_sc[21]),preprocessing.scale(hcp_all_sub_dti_sc[22]),preprocessing.scale(hcp_all_sub_dti_sc[23]),
                                   preprocessing.scale(hcp_all_sub_dti_sc[24]),preprocessing.scale(hcp_all_sub_dti_sc[25]),preprocessing.scale(hcp_all_sub_dti_sc[26]),
                                   preprocessing.scale(hcp_all_sub_dti_sc[27]),preprocessing.scale(hcp_all_sub_dti_sc[28]),preprocessing.scale(hcp_all_sub_dti_sc[29]),
                                   preprocessing.scale(hcp_all_sub_dti_sc[30]),preprocessing.scale(hcp_all_sub_dti_sc[31])))
    


hcp_zscore_all_sub_rest_fc=np.vstack((preprocessing.scale(hcp_all_sub_rest_fc[0]),preprocessing.scale(hcp_all_sub_rest_fc[1]),preprocessing.scale(hcp_all_sub_rest_fc[2]),
                                   preprocessing.scale(hcp_all_sub_rest_fc[3]),preprocessing.scale(hcp_all_sub_rest_fc[4]),preprocessing.scale(hcp_all_sub_rest_fc[5]),
                                   preprocessing.scale(hcp_all_sub_rest_fc[6]),preprocessing.scale(hcp_all_sub_rest_fc[7]),preprocessing.scale(hcp_all_sub_rest_fc[8]),
                                   preprocessing.scale(hcp_all_sub_rest_fc[9]),preprocessing.scale(hcp_all_sub_rest_fc[10]),preprocessing.scale(hcp_all_sub_rest_fc[11]),
                                   preprocessing.scale(hcp_all_sub_rest_fc[12]),preprocessing.scale(hcp_all_sub_rest_fc[13]),preprocessing.scale(hcp_all_sub_rest_fc[14]),
                                   preprocessing.scale(hcp_all_sub_rest_fc[15]),preprocessing.scale(hcp_all_sub_rest_fc[16]),preprocessing.scale(hcp_all_sub_rest_fc[17]),
                                   preprocessing.scale(hcp_all_sub_rest_fc[18]),preprocessing.scale(hcp_all_sub_rest_fc[19]),preprocessing.scale(hcp_all_sub_rest_fc[20]),
                                   preprocessing.scale(hcp_all_sub_rest_fc[21]),preprocessing.scale(hcp_all_sub_rest_fc[22]),preprocessing.scale(hcp_all_sub_rest_fc[23]),
                                   preprocessing.scale(hcp_all_sub_rest_fc[24]),preprocessing.scale(hcp_all_sub_rest_fc[25]),preprocessing.scale(hcp_all_sub_rest_fc[26]),
                                   preprocessing.scale(hcp_all_sub_rest_fc[27]),preprocessing.scale(hcp_all_sub_rest_fc[28]),preprocessing.scale(hcp_all_sub_rest_fc[29]),
                                   preprocessing.scale(hcp_all_sub_rest_fc[30]),preprocessing.scale(hcp_all_sub_rest_fc[31])))



social_DTI_corr_pre_real_task=[]

reward_DTI_corr_pre_real_task=[]

emotion_DTI_corr_pre_real_task=[]



social_REST_corr_pre_real_task=[]

reward_REST_corr_pre_real_task=[]

emotion_REST_corr_pre_real_task=[]



for i, hcp_subj in enumerate(hcp_subjects):
    
    hcp_subj=str(hcp_subj)
    
    hcp_dti_sc=preprocessing.scale(hcp_all_sub_dti_sc[i])
    
    social_ynew=social_regr.predict(hcp_dti_sc)
    
    reward_ynew=reward_regr.predict(hcp_dti_sc)
    
    emotion_ynew=emotion_regr.predict(hcp_dti_sc)
  
    social_corr=pd.DataFrame(preprocessing.scale(hcp_all_social_contrast[i])).corrwith(pd.DataFrame(social_ynew),axis=0)
    social_DTI_corr_pre_real_task.append(social_corr)
    
    reward_corr=pd.DataFrame(preprocessing.scale(hcp_all_reward_contrast[i])).corrwith(pd.DataFrame(reward_ynew),axis=0)
    reward_DTI_corr_pre_real_task.append(reward_corr)
    
    emotion_corr=pd.DataFrame(preprocessing.scale(hcp_all_emotion_contrast[i])).corrwith(pd.DataFrame(emotion_ynew),axis=0)
    emotion_DTI_corr_pre_real_task.append(emotion_corr)
    


    hcp_rest_fc=preprocessing.scale(hcp_all_sub_rest_fc[i])
    
    social_y_rest=social_regr_rest.predict(hcp_rest_fc)
    
    reward_y_rest=reward_regr_rest.predict(hcp_rest_fc)
    
    emotion_y_rest=emotion_regr_rest.predict(hcp_rest_fc)
    
  
    social_corr_rest=pd.DataFrame(preprocessing.scale(hcp_all_social_contrast[i])).corrwith(pd.DataFrame(social_y_rest),axis=0)
    social_REST_corr_pre_real_task.append(social_corr_rest)
    
    reward_corr_rest=pd.DataFrame(preprocessing.scale(hcp_all_reward_contrast[i])).corrwith(pd.DataFrame(reward_y_rest),axis=0)
    reward_REST_corr_pre_real_task.append(reward_corr_rest)
    
    emotion_corr_rest=pd.DataFrame(preprocessing.scale(hcp_all_emotion_contrast[i])).corrwith(pd.DataFrame(emotion_y_rest),axis=0)
    emotion_REST_corr_pre_real_task.append(emotion_corr_rest)
    





    
 
social_DTI_corr_pre_real_task=pd.DataFrame(social_DTI_corr_pre_real_task)
social_DTI_corr_pre_real_task.to_excel(filename,'DTI_social')

reward_DTI_corr_pre_real_task=pd.DataFrame(reward_DTI_corr_pre_real_task)
reward_DTI_corr_pre_real_task.to_excel(filename,'DTI_reward')  

emotion_DTI_corr_pre_real_task=pd.DataFrame(emotion_DTI_corr_pre_real_task)
emotion_DTI_corr_pre_real_task.to_excel(filename,'DTI_emotion')






social_REST_corr_pre_real_task=pd.DataFrame(social_REST_corr_pre_real_task)
social_REST_corr_pre_real_task.to_excel(filename,'REST_social')

reward_REST_corr_pre_real_task=pd.DataFrame(reward_REST_corr_pre_real_task)
reward_REST_corr_pre_real_task.to_excel(filename,'REST_reward')  

emotion_REST_corr_pre_real_task=pd.DataFrame(emotion_REST_corr_pre_real_task)
emotion_REST_corr_pre_real_task.to_excel(filename,'REST_emotion')


filename.close()
#filename.save()