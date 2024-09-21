#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun May 21 10:41:15 2023

@author: dh
"""


import nilearn
import numpy as np
import pandas as pd
import nibabel as nb
from sklearn.cluster import KMeans
from nilearn import plotting as nplt
from sklearn.metrics import silhouette_score
from matplotlib.colors import ListedColormap

datadir="../vmpfc_fslvbm"

subjlist_file="../vmpfc_subjlist.csv"


ROI_mask="../codes/vmpfc_mask.nii"

resultsdir="../VBM_Parcellation/VMPFC_GMV"





gm_mask="/home/dh/mynas/Public/VMPFC_BEN/codes/GM_mask.nii"


subjlist=pd.read_csv(subjlist_file,dtype=str).participant_id

all_BEN_vmpfc_masked=[]


mask_data=nb.load(ROI_mask).get_fdata()>0

gm_data=nb.load(unvmpfc_mask).get_fdata()>0


all_sgm_vmpfc_masked=[]

all_sgm_unvmpfc_masked=[]

for i , sub in enumerate(subjlist):
    
    
    GMV=datadir+"/"+sub+"_T1w_struc_GM_to_template_GM_mod.nii.gz"


    sGMV=nilearn.image.smooth_img(GMV,fwhm=10)
    
    sGMV_data=sGMV.get_fdata()

    vmpfc_masked_sGMV=sGMV_data[mask_data]
    gm_masked_sBEN=sGMV_data[gm_data]
    
    
    all_sGMV_vmpfc_masked.append(vmpfc_masked_sGMV)
    
    all_sGMV_unvmpfc_masked.append(unvmpfc_masked_sGMV)
    
    
    
    
    




from sklearn.metrics import pairwise_distances




all_sGMV_vmpfc_masked_data=np.array(all_sGMV_vmpfc_masked)
all_sGMV_unvmpfc_masked_data=np.array(all_sGMV_unvmpfc_masked)



vmpfc_unvmpfc_corr=pairwise_distances(all_sBEN_vmpfc_masked_data.T,all_sBEN_unvmpfc_masked_data.T,metric='correlation')


# corr_metrix=np.zeros((1784,224756))

# from multiprocessing import Pool

# def clc_corr(i,j):
    
#      return np.corrcoef(all_sBEN_vmpfc_masked_data[:,i],all_sBEN_unvmpfc_masked_data[:,j])[0,1]
     
     
# pool=Pool()     

# for i in range(all_sBEN_vmpfc_masked_data.shape[1]):
#     for j in range(all_sBEN_unvmpfc_masked_data.shape[1]):
        
#         corr_metrix[i,j]=pool.apply(clc_corr,args=(i,j))
        
        
# pool.close()
# pool.join()


all_sBEN_vmpfc_corr=np.corrcoef(vmpfc_unvmpfc_corr.T,rowvar=0)


slabels=[KMeans(n_clusters=n).fit_predict(all_sBEN_vmpfc_corr)+1 for n in range(2,6)]
    
    
ssil_avg = [silhouette_score(all_sBEN_vmpfc_corr, label) for label in slabels]


images=[np.zeros([91,109,91]) for label in slabels]
img2=np.zeros(nb.load(ROI_mask).shape)
    
header=nb.load(ROI_mask).header
affine=nb.load(ROI_mask).affine
    
for i,label in enumerate(slabels):
    header['cal_max']=label.max()
    header['cal_min']=label.min()
        
    img2[mask_data]=label
    voxel_labels=img2
    images[i]=nb.nifti1.Nifti1Image(voxel_labels,affine,header)
    images[i].to_filename(resultsdir+'/ourdata_GMV_VMPFC_wholebrain_k%s_s10.nii' % str(i+2))
    k_nii=resultsdir+'/ourdata_GMV_VMPFC_wholebrain_k%s_s10.nii'% str(i+2)
    plotting_name=resultsdir+'/ourdata_GMV_VMPFC_wholebrain_k%s_s10.svg'% str(i+2)
    nplt.plot_roi(k_nii,black_bg=False,cut_coords=[-5,-2,0,2,5],display_mode='x',
              draw_cross=False,cmap=ListedColormap(['red','gold','mediumblue']),output_file=plotting_name)