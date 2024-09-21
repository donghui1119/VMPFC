#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue May 23 03:56:07 2023

@author: dh
"""


import os
import numpy as np
import pandas as pd
import nibabel as nb
from pathlib import Path
from sklearn import linear_model
from sklearn import preprocessing
from nilearn.image import  math_img
from nilearn.plotting import plot_img_on_surf
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.model_selection import train_test_split,cross_val_score,cross_val_predict,cross_validate


subject_list="/home/dh/mynas/Public/VMPFC_Prediction/T1w_Space/codes/vmpfc_subjlist2.csv"

subjects=pd.read_csv(subject_list).Subject

output_path="/home/dh/mynas/Public/VMPFC_Prediction/cerebellum_king/BNA_C_VMPFC_Prediction"

filename=pd.ExcelWriter(output_path+"/VMPFC_prediction_real_corr3.xlsx")
    



seed_list="/home/dh/mynas/Public/VMPFC_Prediction/cerebellum_king/codes/targets_name_list.csv"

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
    
        mask="/home/dh/mynas/Public/VMPFC_Prediction/cerebellum_king/VMPFC2T1w/"+subj+"/"+subj+"_VMPFC2T1w.nii.gz"

        mask_data=nb.load(mask).get_fdata()


        rest_fc="/home/dh/mynas/Public/VMPFC_Prediction/cerebellum_king/FC_T1w/"+subj+"/seeds_to_"+seed+".nii.gz"
        rest_fc=nb.load(rest_fc).get_fdata()
        rest_masked_T1_seed=rest_fc[mask_data>0]
        sub_rest_fc.append(rest_masked_T1_seed)
        sub_rest_fc2=np.array(sub_rest_fc).T
        

        dti_sc="/home/dh/mynas/Public/VMPFC_Prediction/cerebellum_king/VMPFC2BNA_C_targets_Probtrackx/"+subj+"/seeds_to_"+seed+".nii.gz"
        dti_sc=nb.load(dti_sc).get_fdata()
        dti_masked_T1_seed=dti_sc[mask_data>0]
        sub_dti_sc.append(dti_masked_T1_seed)
        sub_dti_sc2=np.array(sub_dti_sc).T
         

    all_sub_rest_fc.append(sub_rest_fc2) 

    all_sub_dti_sc.append(sub_dti_sc2) 
    
  
    
    mask="/home/dh/mynas/Public/VMPFC_Prediction/cerebellum_king/VMPFC2T1w/"+subj+"/"+subj+"_VMPFC2T1w.nii.gz"

    mask_data=nb.load(mask).get_fdata()

    
    social_contrast=r"/home/dh/mynas/Public/VMPFC_Prediction/T1w_Space/Task_T1w/tom_2nd/"+subj+".gfeat/cope1.feat/stats/zstat1.nii.gz"
    
    social_contrast_data=nb.load(social_contrast).get_fdata()

    masked_social_contrast=social_contrast_data[mask_data>0]

    all_social_contrast.append(masked_social_contrast.T)



    reward_contrast=r"/home/dh/mynas/Public/VMPFC_Prediction/T1w_Space/Task_T1w/gam_2nd/"+subj+".gfeat/cope1.feat/stats/zstat1.nii.gz"
    
    reward_contrast_data=nb.load(reward_contrast).get_fdata()

    masked_reward_contrast=reward_contrast_data[mask_data>0]

    all_reward_contrast.append(masked_reward_contrast.T)



    emotion_contrast=r"/home/dh/mynas/Public/VMPFC_Prediction/T1w_Space/Task_T1w/ert_2nd/"+subj+".gfeat/cope3.feat/stats/zstat1.nii.gz"
    
    emotion_contrast_data=nb.load(emotion_contrast).get_fdata()

    masked_emotion_contrast=emotion_contrast_data[mask_data>0]

    all_emotion_contrast.append(masked_emotion_contrast.T)



   

all_sub_dti_sc42=np.vstack((all_sub_dti_sc[0],all_sub_dti_sc[1],all_sub_dti_sc[2],all_sub_dti_sc[3],all_sub_dti_sc[4],all_sub_dti_sc[5],
                       all_sub_dti_sc[6],all_sub_dti_sc[7],all_sub_dti_sc[8],all_sub_dti_sc[9],all_sub_dti_sc[10],all_sub_dti_sc[11],
                       all_sub_dti_sc[12],all_sub_dti_sc[13],all_sub_dti_sc[14],all_sub_dti_sc[15],all_sub_dti_sc[16],all_sub_dti_sc[17],
                       all_sub_dti_sc[18],all_sub_dti_sc[19],all_sub_dti_sc[20],all_sub_dti_sc[21],all_sub_dti_sc[22],all_sub_dti_sc[23],
                       all_sub_dti_sc[24],all_sub_dti_sc[25],all_sub_dti_sc[26],all_sub_dti_sc[27],all_sub_dti_sc[28],all_sub_dti_sc[29],
                       all_sub_dti_sc[30],all_sub_dti_sc[31],all_sub_dti_sc[32],all_sub_dti_sc[33],all_sub_dti_sc[34],all_sub_dti_sc[35],
                       all_sub_dti_sc[36],all_sub_dti_sc[37],all_sub_dti_sc[38],all_sub_dti_sc[39],all_sub_dti_sc[40],all_sub_dti_sc[41]))



all_sub_rest_fc42=np.vstack((all_sub_rest_fc[0],all_sub_rest_fc[1],all_sub_rest_fc[2],all_sub_rest_fc[3],all_sub_rest_fc[4],all_sub_rest_fc[5],
                           all_sub_rest_fc[6],all_sub_rest_fc[7],all_sub_rest_fc[8],all_sub_rest_fc[9],all_sub_rest_fc[10],all_sub_rest_fc[11],
                           all_sub_rest_fc[12],all_sub_rest_fc[13],all_sub_rest_fc[14],all_sub_rest_fc[15],all_sub_rest_fc[16],all_sub_rest_fc[17],
                           all_sub_rest_fc[18],all_sub_rest_fc[19],all_sub_rest_fc[20],all_sub_rest_fc[21],all_sub_rest_fc[22],all_sub_rest_fc[23],
                           all_sub_rest_fc[24],all_sub_rest_fc[25],all_sub_rest_fc[26],all_sub_rest_fc[27],all_sub_rest_fc[28],all_sub_rest_fc[29],
                           all_sub_rest_fc[30],all_sub_rest_fc[31],all_sub_rest_fc[32],all_sub_rest_fc[33],all_sub_rest_fc[34],all_sub_rest_fc[35],
                           all_sub_rest_fc[36],all_sub_rest_fc[37],all_sub_rest_fc[38],all_sub_rest_fc[39],all_sub_rest_fc[40],all_sub_rest_fc[41]))



social_contrast42=np.hstack((all_social_contrast[0],all_social_contrast[1],all_social_contrast[2],all_social_contrast[3],all_social_contrast[4],
	                       all_social_contrast[5],all_social_contrast[6],all_social_contrast[7],all_social_contrast[8],all_social_contrast[9],
	                       all_social_contrast[10],all_social_contrast[11],all_social_contrast[12],all_social_contrast[13],all_social_contrast[14], 
	                       all_social_contrast[15],all_social_contrast[16],all_social_contrast[17],all_social_contrast[18],all_social_contrast[19],
	                       all_social_contrast[20],all_social_contrast[21],all_social_contrast[22],all_social_contrast[23],all_social_contrast[24],
	                       all_social_contrast[25],all_social_contrast[26],all_social_contrast[27],all_social_contrast[28],all_social_contrast[29],
	                       all_social_contrast[30],all_social_contrast[31],all_social_contrast[32],all_social_contrast[33],all_social_contrast[34],
	                       all_social_contrast[35],all_social_contrast[36],all_social_contrast[37],all_social_contrast[38],all_social_contrast[39],
	                       all_social_contrast[40],all_social_contrast[41]))


reward_contrast42=np.hstack((all_reward_contrast[0],all_reward_contrast[1],all_reward_contrast[2],all_reward_contrast[3],all_reward_contrast[4],
	                       all_reward_contrast[5],all_reward_contrast[6],all_reward_contrast[7],all_reward_contrast[8],all_reward_contrast[9],
	                       all_reward_contrast[10],all_reward_contrast[11],all_reward_contrast[12],all_reward_contrast[13],all_reward_contrast[14], 
	                       all_reward_contrast[15],all_reward_contrast[16],all_reward_contrast[17],all_reward_contrast[18],all_reward_contrast[19],
	                       all_reward_contrast[20],all_reward_contrast[21],all_reward_contrast[22],all_reward_contrast[23],all_reward_contrast[24],
	                       all_reward_contrast[25],all_reward_contrast[26],all_reward_contrast[27],all_reward_contrast[28],all_reward_contrast[29],
	                       all_reward_contrast[30],all_reward_contrast[31],all_reward_contrast[32],all_reward_contrast[33],all_reward_contrast[34],
                           all_reward_contrast[35],all_reward_contrast[36],all_reward_contrast[37],all_reward_contrast[38],all_reward_contrast[39],
                           all_reward_contrast[40],all_reward_contrast[41]))


emotion_contrast42=np.hstack((all_emotion_contrast[0],all_emotion_contrast[1],all_emotion_contrast[2],all_emotion_contrast[3],all_emotion_contrast[4],
	                        all_emotion_contrast[5],all_emotion_contrast[6],all_emotion_contrast[7],all_emotion_contrast[8],all_emotion_contrast[9],
	                        all_emotion_contrast[10],all_emotion_contrast[11],all_emotion_contrast[12],all_emotion_contrast[13],all_emotion_contrast[14],
                            all_emotion_contrast[15],all_emotion_contrast[16],all_emotion_contrast[17],all_emotion_contrast[18],all_emotion_contrast[19],
                            all_emotion_contrast[20],all_emotion_contrast[21],all_emotion_contrast[22],all_emotion_contrast[23],all_emotion_contrast[24],
                            all_emotion_contrast[25],all_emotion_contrast[26],all_emotion_contrast[27],all_emotion_contrast[28],all_emotion_contrast[29],
                            all_emotion_contrast[30],all_emotion_contrast[31],all_emotion_contrast[32],all_emotion_contrast[33],all_emotion_contrast[34],
                            all_emotion_contrast[35],all_emotion_contrast[36],all_emotion_contrast[37],all_emotion_contrast[38],all_emotion_contrast[39],
                            all_emotion_contrast[40],all_emotion_contrast[41]))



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
                                   preprocessing.scale(all_sub_dti_sc[33]),preprocessing.scale(all_sub_dti_sc[34]),preprocessing.scale(all_sub_dti_sc[35]),
                                   preprocessing.scale(all_sub_dti_sc[36]),preprocessing.scale(all_sub_dti_sc[37]),preprocessing.scale(all_sub_dti_sc[38]),
                                   preprocessing.scale(all_sub_dti_sc[39]),preprocessing.scale(all_sub_dti_sc[40]),preprocessing.scale(all_sub_dti_sc[41])))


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




groups = np.hstack((np.ones(len(all_social_contrast[0])),np.ones(len(all_social_contrast[1]))*2,np.ones(len(all_social_contrast[2]))*3,
                    np.ones(len(all_social_contrast[3]))*4,np.ones(len(all_social_contrast[4]))*5,np.ones(len(all_social_contrast[5]))*6,
                    np.ones(len(all_social_contrast[6]))*7,np.ones(len(all_social_contrast[7]))*8,np.ones(len(all_social_contrast[8]))*9,
                    np.ones(len(all_social_contrast[9]))*10,np.ones(len(all_social_contrast[10]))*11,np.ones(len(all_social_contrast[11]))*12,
                    np.ones(len(all_social_contrast[12]))*13,np.ones(len(all_social_contrast[13]))*14,np.ones(len(all_social_contrast[14]))*15,
                    np.ones(len(all_social_contrast[15]))*16,np.ones(len(all_social_contrast[16]))*17,np.ones(len(all_social_contrast[17]))*18,
                    np.ones(len(all_social_contrast[18]))*19,np.ones(len(all_social_contrast[19]))*20,np.ones(len(all_social_contrast[20]))*21,
                    np.ones(len(all_social_contrast[21]))*22,np.ones(len(all_social_contrast[22]))*23,np.ones(len(all_social_contrast[23]))*24,
                    np.ones(len(all_social_contrast[24]))*25,np.ones(len(all_social_contrast[25]))*26,np.ones(len(all_social_contrast[26]))*27,
                    np.ones(len(all_social_contrast[27]))*28,np.ones(len(all_social_contrast[28]))*29,np.ones(len(all_social_contrast[29]))*30,
                    np.ones(len(all_social_contrast[30]))*31,np.ones(len(all_social_contrast[31]))*32,np.ones(len(all_social_contrast[32]))*33,
                    np.ones(len(all_social_contrast[33]))*34,np.ones(len(all_social_contrast[34]))*35,np.ones(len(all_social_contrast[35]))*36,
                    np.ones(len(all_social_contrast[36]))*37, np.ones(len(all_social_contrast[37]))*38,np.ones(len(all_social_contrast[38]))*39,
                    np.ones(len(all_social_contrast[39]))*40,np.ones(len(all_social_contrast[40]))*41,np.ones(len(all_social_contrast[41]))*42))




#LinearRegression



# DTI predictive task


logo=LeaveOneGroupOut()
regr  = linear_model.LinearRegression()


  
dti_sc_social_predictions=cross_val_predict(regr,zscore_all_sub_dti_sc,zscore_social_contrast,cv=logo,groups=groups)

social_leaveone_DTI_corr_pre_real_task=[]

for i, subj in enumerate(subjects):
  
    social_leaveone_corr=pd.DataFrame(dti_sc_social_predictions[groups==i+1]).corrwith(pd.DataFrame(all_social_contrast[i]),axis=0)
    social_leaveone_DTI_corr_pre_real_task.append(social_leaveone_corr)
    
    
    
    
    mask="/home/dh/mynas/Public/VMPFC_Prediction/cerebellum_king/VMPFC2T1w/"+subj+"/"+subj+"_VMPFC2T1w.nii.gz"
    mask_image=nb.load(mask)
    mask_image_data=mask_image.get_fdata()
    
    real_shape_array=np.zeros(mask_image_data.shape)
    
    real_shape_array[mask_image_data>0] = all_social_contrast[i]
    
   
    prediction_shape_array=np.zeros(mask_image_data.shape)

    prediction_shape_array[mask_image_data>0] = dti_sc_social_predictions[groups==i+1]
    
    
    real_shape_array_zscore=np.zeros(mask_image_data.shape)
    real_shape_array_zscore[mask_image_data>0] = preprocessing.scale(all_social_contrast[i])
    real_zscore_nii = nb.nifti1.Nifti1Image(real_shape_array_zscore, mask_image.affine, mask_image.header) 
    
    
    prediction_shape_array_zscore=np.zeros(mask_image_data.shape)
    
    prediction_shape_array_zscore[mask_image_data>0] = preprocessing.scale(dti_sc_social_predictions[groups==i+1])
    
    predict_zscore_nii = nb.nifti1.Nifti1Image(prediction_shape_array_zscore, mask_image.affine, mask_image.header) 
  
    
    real_nii = nb.nifti1.Nifti1Image(real_shape_array, mask_image.affine, mask_image.header) 
    
    
    predict_nii = nb.nifti1.Nifti1Image(prediction_shape_array, mask_image.affine, mask_image.header) 
    
   
    
    
 

    if not Path(os.path.join(output_path,subj)).exists():
        os.makedirs(output_path+"/"+subj)
        
        
    real_niiname=output_path+"/"+subj+"/"+subj+"_social_real.nii"

    real_nii.to_filename(real_niiname)
    
   

    predict_niiname=output_path+"/"+subj+"/"+subj+"_DTI_social_prediction.nii"

    predict_nii.to_filename(predict_niiname)
    
    
    
    real_zscore_niiname=output_path+"/"+subj+"/"+subj+"_social_real_zscore.nii"

    real_zscore_nii.to_filename(real_zscore_niiname)
    
    
    predict_zscore_niiname=output_path+"/"+subj+"/"+subj+"_DTI_social_prediction_zscore.nii"
    
    predict_zscore_nii.to_filename(predict_zscore_niiname)
    
    
social_leaveone_DTI_corr_pre_real_task=pd.DataFrame(social_leaveone_DTI_corr_pre_real_task)
social_leaveone_DTI_corr_pre_real_task.to_excel(filename,'DTI_social_cope1')


dti_sc_reward_predictions=cross_val_predict(regr,zscore_all_sub_dti_sc,zscore_reward_contrast,cv=logo,groups=groups)

reward_leaveone_DTI_corr_pre_real_task=[]

for i, subj in enumerate(subjects):
  
    reward_leaveone_corr=pd.DataFrame(dti_sc_reward_predictions[groups==i+1]).corrwith(pd.DataFrame(all_reward_contrast[i]),axis=0)
    reward_leaveone_DTI_corr_pre_real_task.append(reward_leaveone_corr)
    
    
    mask="/home/dh/mynas/Public/VMPFC_Prediction/cerebellum_king/VMPFC2T1w/"+subj+"/"+subj+"_VMPFC2T1w.nii.gz"
    mask_image=nb.load(mask)
    mask_image_data=mask_image.get_fdata()
    
    real_shape_array=np.zeros(mask_image_data.shape)
    real_shape_array[mask_image_data>0] = all_reward_contrast[i]
    real_nii = nb.nifti1.Nifti1Image(real_shape_array, mask_image.affine, mask_image.header) 
    
    prediction_shape_array=np.zeros(mask_image_data.shape)
    prediction_shape_array[mask_image_data>0] = dti_sc_reward_predictions[groups==i+1]
    predict_nii = nb.nifti1.Nifti1Image(prediction_shape_array, mask_image.affine, mask_image.header) 
    
    real_shape_array_zscore=np.zeros(mask_image_data.shape)
    real_shape_array_zscore[mask_image_data>0] = preprocessing.scale(all_reward_contrast[i])
    real_zscore_nii = nb.nifti1.Nifti1Image(real_shape_array_zscore, mask_image.affine, mask_image.header) 
      
    prediction_shape_array_zscore=np.zeros(mask_image_data.shape)
    prediction_shape_array_zscore[mask_image_data>0] = preprocessing.scale(dti_sc_reward_predictions[groups==i+1]) 
    predict_zscore_nii = nb.nifti1.Nifti1Image(prediction_shape_array_zscore, mask_image.affine, mask_image.header) 
  

    if not Path(os.path.join(output_path,subj)).exists():
        os.makedirs(output_path+"/"+subj)
        
        
    real_niiname=output_path+"/"+subj+"/"+subj+"_reward_real.nii"
    real_nii.to_filename(real_niiname)

    predict_niiname=output_path+"/"+subj+"/"+subj+"_DTI_reward_prediction.nii"
    predict_nii.to_filename(predict_niiname)
    
    
    real_zscore_niiname=output_path+"/"+subj+"/"+subj+"_reward_real_zscore.nii"
    real_zscore_nii.to_filename(real_zscore_niiname)
    
    
    predict_zscore_niiname=output_path+"/"+subj+"/"+subj+"_DTI_reward_prediction_zscore.nii"   
    predict_zscore_nii.to_filename(predict_zscore_niiname)
    
    
reward_leaveone_DTI_corr_pre_real_task=pd.DataFrame(reward_leaveone_DTI_corr_pre_real_task)
reward_leaveone_DTI_corr_pre_real_task.to_excel(filename,'DTI_reward_cope1')


dti_sc_emotion_predictions=cross_val_predict(regr,zscore_all_sub_dti_sc,zscore_emotion_contrast,cv=logo,groups=groups)

emotion_leaveone_DTI_corr_pre_real_task=[]

for i, subj in enumerate(subjects):
  
    emotion_leaveone_corr=pd.DataFrame(dti_sc_emotion_predictions[groups==i+1]).corrwith(pd.DataFrame(all_emotion_contrast[i]),axis=0)
    emotion_leaveone_DTI_corr_pre_real_task.append(emotion_leaveone_corr)
    
    
    
    
    mask="/home/dh/mynas/Public/VMPFC_Prediction/cerebellum_king/VMPFC2T1w/"+subj+"/"+subj+"_VMPFC2T1w.nii.gz"
    mask_image=nb.load(mask)
    mask_image_data=mask_image.get_fdata()
    
    real_shape_array=np.zeros(mask_image_data.shape)
    real_shape_array[mask_image_data>0] = all_emotion_contrast[i]
    real_nii = nb.nifti1.Nifti1Image(real_shape_array, mask_image.affine, mask_image.header) 
   
    prediction_shape_array=np.zeros(mask_image_data.shape)
    prediction_shape_array[mask_image_data>0] = dti_sc_emotion_predictions[groups==i+1]
    predict_nii = nb.nifti1.Nifti1Image(prediction_shape_array, mask_image.affine, mask_image.header) 
   
    
    
    real_shape_array_zscore=np.zeros(mask_image_data.shape)
    real_shape_array_zscore[mask_image_data>0] = preprocessing.scale(all_emotion_contrast[i])
    real_zscore_nii = nb.nifti1.Nifti1Image(real_shape_array_zscore, mask_image.affine, mask_image.header) 
    
    
    prediction_shape_array_zscore=np.zeros(mask_image_data.shape)    
    prediction_shape_array_zscore[mask_image_data>0] = preprocessing.scale(dti_sc_emotion_predictions[groups==i+1])   
    predict_zscore_nii = nb.nifti1.Nifti1Image(prediction_shape_array_zscore, mask_image.affine, mask_image.header) 
  
    
    if not Path(os.path.join(output_path,subj)).exists():
        os.makedirs(output_path+"/"+subj)
        
        
    real_niiname=output_path+"/"+subj+"/"+subj+"_emotion_real.nii"
    real_nii.to_filename(real_niiname)

    predict_niiname=output_path+"/"+subj+"/"+subj+"_DTI_emotion_prediction.nii"
    predict_nii.to_filename(predict_niiname)
    
    real_zscore_niiname=output_path+"/"+subj+"/"+subj+"_emotion_real_zscore.nii"
    real_zscore_nii.to_filename(real_zscore_niiname)
       
    predict_zscore_niiname=output_path+"/"+subj+"/"+subj+"_DTI_emotion_prediction_zscore.nii"    
    predict_zscore_nii.to_filename(predict_zscore_niiname)
    
emotion_leaveone_DTI_corr_pre_real_task=pd.DataFrame(emotion_leaveone_DTI_corr_pre_real_task)
emotion_leaveone_DTI_corr_pre_real_task.to_excel(filename,'DTI_emotion_cope3')
#REST predictive task
 
rest_fc_social_predictions=cross_val_predict(regr,zscore_all_sub_rest_fc,zscore_social_contrast,cv=logo,groups=groups)

social_leaveone_REST_corr_pre_real_task=[]


for i, subj in enumerate(subjects):

    social_leaveone_corr=pd.DataFrame(rest_fc_social_predictions[groups==i+1]).corrwith(pd.DataFrame(all_social_contrast[i]),axis=0)
    social_leaveone_REST_corr_pre_real_task.append(social_leaveone_corr)
    
    mask="/home/dh/mynas/Public/VMPFC_Prediction/cerebellum_king/VMPFC2T1w/"+subj+"/"+subj+"_VMPFC2T1w.nii.gz"
    mask_image=nb.load(mask)
    mask_image_data=mask_image.get_fdata()  
    
    
    prediction_shape_array=np.zeros(mask_image_data.shape)
    prediction_shape_array[mask_image_data>0] =rest_fc_social_predictions[groups==i+1]   
    predict_nii = nb.nifti1.Nifti1Image(prediction_shape_array, mask_image.affine, mask_image.header) 
    
    
    prediction_shape_array_zscore=np.zeros(mask_image_data.shape)    
    prediction_shape_array_zscore[mask_image_data>0] = preprocessing.scale(rest_fc_social_predictions[groups==i+1])   
    predict_zscore_nii = nb.nifti1.Nifti1Image(prediction_shape_array_zscore, mask_image.affine, mask_image.header) 
    

    if not Path(os.path.join(output_path,subj)).exists():
        os.makedirs(output_path+"/"+subj)
        
    predict_niiname=output_path+"/"+subj+"/"+subj+"_REST_social_prediction.nii"
    predict_nii.to_filename(predict_niiname)

    predict_zscore_niiname=output_path+"/"+subj+"/"+subj+"_REST_social_prediction_zscore.nii"    
    predict_zscore_nii.to_filename(predict_zscore_niiname)


social_leaveone_REST_corr_pre_real_task=pd.DataFrame(social_leaveone_REST_corr_pre_real_task)
social_leaveone_REST_corr_pre_real_task.to_excel(filename,'REST_social_cope1')

rest_fc_reward_predictions=cross_val_predict(regr,zscore_all_sub_rest_fc,zscore_reward_contrast,cv=logo,groups=groups)

reward_leaveone_REST_corr_pre_real_task=[]


for i, subj in enumerate(subjects):


    reward_leaveone_corr=pd.DataFrame(rest_fc_reward_predictions[groups==i+1]).corrwith(pd.DataFrame(all_reward_contrast[i]),axis=0)
    reward_leaveone_REST_corr_pre_real_task.append(reward_leaveone_corr)
    
    
    mask="/home/dh/mynas/Public/VMPFC_Prediction/cerebellum_king/VMPFC2T1w/"+subj+"/"+subj+"_VMPFC2T1w.nii.gz"
    mask_image=nb.load(mask)
    mask_image_data=mask_image.get_fdata()  
    
    prediction_shape_array=np.zeros(mask_image_data.shape)
    prediction_shape_array[mask_image_data>0] =rest_fc_reward_predictions[groups==i+1]   
    predict_nii = nb.nifti1.Nifti1Image(prediction_shape_array, mask_image.affine, mask_image.header) 
    
    
    prediction_shape_array_zscore=np.zeros(mask_image_data.shape)
    prediction_shape_array_zscore[mask_image_data>0] = preprocessing.scale(rest_fc_reward_predictions[groups==i+1])
    predict_zscore_nii = nb.nifti1.Nifti1Image(prediction_shape_array_zscore, mask_image.affine, mask_image.header) 
    

    if not Path(os.path.join(output_path,subj)).exists():
        os.makedirs(output_path+"/"+subj)
        
    predict_niiname=output_path+"/"+subj+"/"+subj+"_REST_reward_prediction.nii"

    predict_nii.to_filename(predict_niiname)
    
    predict_zscore_niiname=output_path+"/"+subj+"/"+subj+"_REST_reward_prediction_zscore.nii"
    
    predict_zscore_nii.to_filename(predict_zscore_niiname)


reward_leaveone_REST_corr_pre_real_task=pd.DataFrame(reward_leaveone_REST_corr_pre_real_task)
reward_leaveone_REST_corr_pre_real_task.to_excel(filename,'REST_reward_cope1')



rest_fc_emotion_predictions=cross_val_predict(regr,zscore_all_sub_rest_fc,zscore_emotion_contrast,cv=logo,groups=groups)

emotion_leaveone_REST_corr_pre_real_task=[]


for i, subj in enumerate(subjects):


    emotion_leaveone_corr=pd.DataFrame(rest_fc_emotion_predictions[groups==i+1]).corrwith(pd.DataFrame(all_emotion_contrast[i]),axis=0)
    emotion_leaveone_REST_corr_pre_real_task.append(emotion_leaveone_corr)
    
    
    mask="/home/dh/mynas/Public/VMPFC_Prediction/cerebellum_king/VMPFC2T1w/"+subj+"/"+subj+"_VMPFC2T1w.nii.gz"
    mask_image=nb.load(mask)
    mask_image_data=mask_image.get_fdata()  
    
    
    prediction_shape_array=np.zeros(mask_image_data.shape)
    prediction_shape_array[mask_image_data>0] =rest_fc_emotion_predictions[groups==i+1]   
    predict_nii = nb.nifti1.Nifti1Image(prediction_shape_array, mask_image.affine, mask_image.header) 
    
    
    prediction_shape_array_zscore=np.zeros(mask_image_data.shape)
    prediction_shape_array_zscore[mask_image_data>0] = preprocessing.scale(rest_fc_emotion_predictions[groups==i+1])
    predict_zscore_nii = nb.nifti1.Nifti1Image(prediction_shape_array_zscore, mask_image.affine, mask_image.header) 
    
    

    if not Path(os.path.join(output_path,subj)).exists():
        os.makedirs(output_path+"/"+subj)
        
    predict_niiname=output_path+"/"+subj+"/"+subj+"_REST_emotion_prediction.nii"

    predict_nii.to_filename(predict_niiname)
    
    predict_zscore_niiname=output_path+"/"+subj+"/"+subj+"_REST_emotion_prediction_zscore.nii"
    
    predict_zscore_nii.to_filename(predict_zscore_niiname)
    
    
emotion_leaveone_REST_corr_pre_real_task=pd.DataFrame(emotion_leaveone_REST_corr_pre_real_task)
emotion_leaveone_REST_corr_pre_real_task.to_excel(filename,'REST_emotion_cope3')

filename.save()






#####################################

###### write B value to brain #######

#####################################



target_name="/home/dh/mynas/Public/VMPFC_Prediction/cerebellum_king/codes/targets_name_list.csv"

target_name_data=pd.read_csv(target_name,header=0)


#DTI Social 

DTI_social_regr=linear_model.LinearRegression().fit(zscore_all_sub_dti_sc,zscore_social_contrast)

DTI_social_b=DTI_social_regr.coef_


if not Path(os.path.join(output_path+"/B_value")).exists():
        os.makedirs(output_path+"/B_value")

social_dti=pd.concat([target_name_data,pd.DataFrame(DTI_social_b)],axis=1)

social_dti.to_excel(output_path+"/B_value/DTI_social_cope1_b_value.xlsx")






# write mean b value to brain





ROI_file="/home/dh/mynas/Public/VMPFC_Prediction/cerebellum_king/Atlas/BNA_cerebellum_king_labeled/"

# BNA=r"Y:\Public\VMPFC_Predictive\ATLAS\BAS\BN_Atlas_246_2mm.nii.gz"

# BNAmask=math_img('img>0',img=BNA)
 
# BNAmask_name=os.path.join(r"Y:\Public\VMPFC_Predictive\ATLAS\BAS\BN_Atlas_mask.nii.gz")

# BNAmask.to_filename(BNAmask_name)


BNAmask="/home/dh/mynas/Public/VMPFC_Prediction/cerebellum_king/Atlas/BNA_cerebllum_king_mask.nii"


if not Path(os.path.join(output_path+"/B_value/DTI_Social_cope1")).exists():
        os.makedirs(output_path+"/B_value/DTI_Social_cope1")


for i, ROI in enumerate(social_dti['BNA_target'][0:]):
    
    roi_nii=ROI_file+ROI+'.nii.gz'
    b_value=social_dti[0][i]
    
    new_roi_nii=math_img('%.4g*imgs'% b_value,imgs=roi_nii)
    new_name=os.path.join(output_path+"/B_value/DTI_Social_cope1","b_value_"+ROI+".nii.gz")
    new_roi_nii.to_filename(new_name)    
    BNAmask=math_img('img1+(%.4g*img2)'% b_value,img1=BNAmask,img2=roi_nii)
    
img2="/home/dh/mynas/Public/VMPFC_Prediction/cerebellum_king/Atlas/BNA_cerebllum_king_mask.nii"

social_dti_b_value_mapping=math_img('(img-1)*img2', img=BNAmask,img2=img2)
 
social_dti_b_value_mapping.to_filename(output_path+"/B_value/DTI_Social_cope1/dti_social_cope1_b_value_mapping.nii.gz")
    






#DTI Reward

DTI_reward_regr=linear_model.LinearRegression().fit(zscore_all_sub_dti_sc,zscore_reward_contrast)

DTI_reward_b=DTI_reward_regr.coef_


reward_dti=pd.concat([target_name_data,pd.DataFrame(DTI_reward_b)],axis=1)

reward_dti.to_excel(output_path+"/B_value/DTI_reward_cope1_b_value.xlsx")


BNAmask="/home/dh/mynas/Public/VMPFC_Prediction/cerebellum_king/Atlas/BNA_cerebllum_king_mask.nii"




if not Path(os.path.join(output_path+"/B_value/DTI_Reward_cope1")).exists():
        os.makedirs(output_path+"/B_value/DTI_Reward_cope1")


for i, ROI in enumerate(reward_dti['BNA_target'][0:]):
    
    roi_nii=ROI_file+ROI+'.nii.gz'
    b_value=reward_dti[0][i]
    
    new_roi_nii=math_img('%.4g*imgs'% b_value,imgs=roi_nii)
    new_name=os.path.join(output_path+"/B_value/DTI_Reward_cope1","b_value_"+ROI+".nii.gz")
    new_roi_nii.to_filename(new_name)    
    BNAmask=math_img('img1+(%.4g*img2)'% b_value,img1=BNAmask,img2=roi_nii)
    
    BNAmask=math_img('img1+(%.4g*img2)'% b_value,img1=BNAmask,img2=roi_nii)
    
img2="/home/dh/mynas/Public/VMPFC_Prediction/cerebellum_king/Atlas/BNA_cerebllum_king_mask.nii"
reward_dti_b_value_mapping=math_img('(img-1)*img2', img=BNAmask,img2=img2)
 
reward_dti_b_value_mapping.to_filename(output_path+"/B_value/DTI_Reward_cope1/dti_reward_cope1_b_value_mapping.nii.gz")


#DTI Emotion


DTI_emotion_regr=linear_model.LinearRegression().fit(zscore_all_sub_dti_sc,zscore_emotion_contrast)

DTI_emotion_b=DTI_emotion_regr.coef_


emotion_dti=pd.concat([target_name_data,pd.DataFrame(DTI_emotion_b)],axis=1)

emotion_dti.to_excel(output_path+"/B_value/DTI_emotion_cope3_b_value.xlsx")



BNAmask="/home/dh/mynas/Public/VMPFC_Prediction/cerebellum_king/Atlas/BNA_cerebllum_king_mask.nii"

if not Path(os.path.join(output_path+"/B_value/DTI_Emotion_cope3")).exists():
        os.makedirs(output_path+"/B_value/DTI_Emotion_cope3")


for i, ROI in enumerate(emotion_dti['BNA_target'][0:]):
    
    roi_nii=ROI_file+ROI+'.nii.gz'
    b_value=emotion_dti[0][i]
    
    new_roi_nii=math_img('%.4g*imgs'% b_value,imgs=roi_nii)
    new_name=os.path.join(output_path+"/B_value/DTI_Emotion_cope3","b_value_"+ROI+".nii.gz")
    new_roi_nii.to_filename(new_name)    
    BNAmask=math_img('img1+(%.4g*img2)'% b_value,img1=BNAmask,img2=roi_nii)
    
    BNAmask=math_img('img1+(%.4g*img2)'% b_value,img1=BNAmask,img2=roi_nii)
    
img2="/home/dh/mynas/Public/VMPFC_Prediction/cerebellum_king/Atlas/BNA_cerebllum_king_mask.nii"


emotion_dti_b_value_mapping=math_img('(img-1)*img2', img=BNAmask,img2=img2)
 
emotion_dti_b_value_mapping.to_filename(output_path+"/B_value/DTI_Emotion_cope3/dti_emotion_cope3_b_value_mapping.nii.gz")




#REST Social 


REST_social_regr=linear_model.LinearRegression().fit(zscore_all_sub_rest_fc,zscore_social_contrast)

REST_social_b=REST_social_regr.coef_


social_rest=pd.concat([target_name_data,pd.DataFrame(REST_social_b)],axis=1)

social_rest.to_excel(output_path+"/B_value/REST_social_cope1_b_value.xlsx")


# write mean b value to brain


BNAmask="/home/dh/mynas/Public/VMPFC_Prediction/cerebellum_king/Atlas/BNA_cerebllum_king_mask.nii"




if not Path(os.path.join(output_path+"/B_value/REST_Social_cope1")).exists():
        os.makedirs(output_path+"/B_value/REST_Social_cope1")




for i, ROI in enumerate(social_rest['BNA_target'][0:]):
    
    roi_nii=ROI_file+ROI+'.nii.gz'
    b_value=social_rest[0][i]
    
    
    new_roi_nii=math_img('%.4g*imgs'% b_value,imgs=roi_nii)
    
    new_name=os.path.join(output_path+"/B_value/REST_Social_cope1","b_value_"+ROI+".nii.gz")
    new_roi_nii.to_filename(new_name)    
    BNAmask=math_img('img1+(%.4g*img2)'% b_value,img1=BNAmask,img2=roi_nii)


img2="/home/dh/mynas/Public/VMPFC_Prediction/cerebellum_king/Atlas/BNA_cerebllum_king_mask.nii"    

social_rest_b_value_mapping=math_img('(img-1)*img2', img=BNAmask,img2=img2)
 
social_rest_b_value_mapping.to_filename(output_path+"/B_value/REST_Social_cope1/rest_social_cope1_b_value_mapping.nii.gz")
    


#REST Reward

REST_reward_regr=linear_model.LinearRegression().fit(zscore_all_sub_rest_fc,zscore_reward_contrast)
REST_reward_b=REST_reward_regr.coef_


reward_rest=pd.concat([target_name_data,pd.DataFrame(REST_reward_b)],axis=1)
reward_rest.to_excel(output_path+"/B_value/REST_reward_cope1_b_value.xlsx")

# write mean b value to brain
BNAmask="/home/dh/mynas/Public/VMPFC_Prediction/cerebellum_king/Atlas/BNA_cerebllum_king_mask.nii"


if not Path(os.path.join(output_path+"/B_value/REST_Reward_cope1")).exists():
        os.makedirs(output_path+"/B_value/REST_Reward_cope1")




for i, ROI in enumerate(reward_rest['BNA_target'][0:]):
    
    roi_nii=ROI_file+ROI+'.nii.gz'
    b_value=reward_rest[0][i]
    
    
    new_roi_nii=math_img('%.4g*imgs'% b_value,imgs=roi_nii)
    
    new_name=os.path.join(output_path+"/B_value/REST_Reward_cope1","b_value_"+ROI+".nii.gz")
    new_roi_nii.to_filename(new_name)    
    BNAmask=math_img('img1+(%.4g*img2)'% b_value,img1=BNAmask,img2=roi_nii)
    


img2="/home/dh/mynas/Public/VMPFC_Prediction/cerebellum_king/Atlas/BNA_cerebllum_king_mask.nii"

reward_rest_b_value_mapping=math_img('(img-1)*img2', img=BNAmask,img2=img2)
 
reward_rest_b_value_mapping.to_filename(output_path+"/B_value/REST_Reward_cope1/rest_reward_cope1_b_value_mapping.nii.gz")




#REST Emotion

REST_emotion_regr=linear_model.LinearRegression().fit(zscore_all_sub_rest_fc,zscore_emotion_contrast)
REST_emotion_b=REST_emotion_regr.coef_


emotion_rest=pd.concat([target_name_data,pd.DataFrame(REST_emotion_b)],axis=1)
emotion_rest.to_excel(output_path+"/B_value/REST_emotion_cope3_b_value.xlsx")


# write mean b value to brain

# ROI_file="/home/dh/mynas/Public/VMPFC_Prediction/cerebellum_king/Atlas/BNA_cerebellum_king_labeled/"

BNAmask="/home/dh/mynas/Public/VMPFC_Prediction/cerebellum_king/Atlas/BNA_cerebllum_king_mask.nii"

if not Path(os.path.join(output_path+"/B_value/REST_Emotion_cope3")).exists():
        os.makedirs(output_path+"/B_value/REST_Emotion_cope3")


for i, ROI in enumerate(emotion_rest['BNA_target'][0:]):
    
    roi_nii=ROI_file+ROI+'.nii.gz'
    b_value=emotion_rest[0][i]
    
    new_roi_nii=math_img('%.4g*imgs'% b_value,imgs=roi_nii)
    
    new_name=os.path.join(output_path+"/B_value/REST_Emotion_cope3","b_value_"+ROI+".nii.gz")
    new_roi_nii.to_filename(new_name)    
    BNAmask=math_img('img1+(%.4g*img2)'% b_value,img1=BNAmask,img2=roi_nii)
    
    
img2="/home/dh/mynas/Public/VMPFC_Prediction/cerebellum_king/Atlas/BNA_cerebllum_king_mask.nii"   
    
emotion_rest_b_value_mapping=math_img('(img-1)*img2', img=BNAmask,img2=img2)
 
emotion_rest_b_value_mapping.to_filename(output_path+"/B_value/REST_Emotion_cope3/rest_emotion_cope3_b_value_mapping.nii.gz")
                                         




#plotting B value


dti_social=output_path+"/B_value/DTI_Social_cope1/dti_social_cope1_b_value_mapping.nii.gz"

from nilearn import plotting

view1=plotting.view_img_on_surf(dti_social,cmap='jet',black_bg=False,threshold='90%')

view1.save_as_html(output_path+"/B_value/DTI_Social_cope1/dti_social_cope1_b_value_mapping.html")

plotting.plot_stat_map(dti_social,cmap='jet',display_mode='x',draw_cross=False,black_bg=False,threshold=0.01,output_file=output_path+'/B_value/DTI_Social_cope1/dti_social_cope1_b_value_mapping.svg')


# view1.open_in_browser()

# view1=plot_img_on_surf(dti_social,inflate=True,threshold=0.05)
# view1.open_in_brower()


dti_reward=output_path+"/B_value/DTI_Reward_cope1/dti_reward_cope1_b_value_mapping.nii.gz"

view2=plotting.view_img_on_surf(dti_reward,cmap='jet',black_bg=False,threshold='90%')

view2.save_as_html(output_path+"/B_value/DTI_Reward_cope1/dti_reward_cope1_b_value_mapping.html")


#plot_img_on_surf(dti_reward,output_file=output_path+"/B_value/DTI_Reward_cope1/dti_reward_cope1_b_value_mapping.svg")

plotting.plot_stat_map(dti_reward,cmap='jet',display_mode='x',draw_cross=False,black_bg=False,threshold=0.01,output_file=output_path+"/B_value/DTI_Reward_cope1/dti_reward_cope1_b_value_mapping.svg")




dti_emotion=output_path+"/B_value/DTI_Emotion_cope3/dti_emotion_cope3_b_value_mapping.nii.gz"

#plot_img_on_surf(dti_emotion,output_file=output_path+"/B_value/DTI_Emotion_cope3/dti_emotion_cope3_b_value_mapping.svg")

view3=plotting.view_img_on_surf(dti_emotion,cmap='jet',black_bg=False,threshold='90%')

view3.save_as_html(output_path+"/B_value/DTI_Emotion_cope3/dti_emotion_cope3_b_value_mapping.html")


plotting.plot_stat_map(dti_emotion,cmap='jet',display_mode='x',draw_cross=False,black_bg=False,threshold=0.01,output_file=output_path+"/B_value/DTI_Emotion_cope3/dti_emotion_cope3_b_value_mapping.svg")



rest_social=output_path+"/B_value/REST_Social_cope1/rest_social_cope1_b_value_mapping.nii.gz"
#plot_img_on_surf(rest_social,output_file=output_path+"/B_value/REST_Social_cope1/rest_social_cope1_b_value_mapping.svg")

view4=plotting.view_img_on_surf(rest_social,cmap='jet',black_bg=False,threshold='90%')

view4.save_as_html(output_path+"/B_value/REST_Social_cope1/rest_social_cope1_b_value_mapping.html")

plotting.plot_stat_map(rest_social,cmap='jet',display_mode='x',draw_cross=False,black_bg=False,threshold=0.1,output_file=output_path+"/B_value/REST_Social_cope1/rest_social_cope1_b_value_mapping.svg")




rest_reward=output_path+"/B_value/REST_Reward_cope1/rest_reward_cope1_b_value_mapping.nii.gz"

#plot_img_on_surf(rest_reward,output_file=output_path+"/B_value/REST_Reward_cope1/rest_reward_cope1_b_value_mapping.svg")

view5=plotting.view_img_on_surf(rest_reward,cmap='jet',black_bg=False,threshold='90%')

view5.save_as_html(output_path+"/B_value/REST_Reward_cope1/rest_reward_cope1_b_value_mapping.html")


plotting.plot_stat_map(rest_reward,cmap='jet',display_mode='x',draw_cross=False,black_bg=False,threshold=0.1,output_file=output_path+"/B_value/REST_Reward_cope1/rest_reward_cope1_b_value_mapping.svg")


rest_emotion=output_path+"/B_value/REST_Emotion_cope3/rest_emotion_cope3_b_value_mapping.nii.gz"
#plot_img_on_surf(rest_emotion,output_file=output_path+"/B_value/REST_Emotion_cope3/rest_emotion_cope3_b_value_mapping.svg")

view6=plotting.view_img_on_surf(rest_emotion,cmap='jet',black_bg=False,threshold='90%')

view6.save_as_html(output_path+"/B_value/REST_Emotion_cope3/rest_emotion_cope3_b_value_mapping.html")

plotting.plot_stat_map(rest_emotion,cmap='jet',display_mode='x',draw_cross=False,black_bg=False,threshold=0.1,output_file=output_path+"/B_value/REST_Emotion_cope3/rest_emotion_cope3_b_value_mapping.svg")

