# -*- coding: utf-8 -*-
"""
Created on Sun Jul  4 02:01:03 2021

@author: Dong-Hui Song
"""

#Parcellation Based on Meta-analytic Co-activation (MACA)

import os
import numpy as np
import seaborn as sns
import nibabel as nb
import neurosynth as ns
from neurosynth import Dataset
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from nilearn import plotting as nplt
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
from matplotlib.colors import ListedColormap
from sklearn.cluster import SpectralClustering
from sklearn.cluster import AgglomerativeClustering
from neurosynth.analysis.cluster import Clusterable
from sklearn.metrics import pairwise_distances,silhouette_score


#%matplotlib inline
#sns.set()



# loading dataset and mask


dataset =Dataset.load("../dataset.pkl")

# VMPFC mask and co-activation region (whole brain or region after removing ROI)

VMPFC_mask="../VMPFC_mask.nii.gz"
unVMPFC_mask="../unVMPFC_mask.nii.gz"




# setting parametters and dimension reduction


# setting min studies reporting activation in voxels of VMPFC

roi = Clusterable(dataset, mask=VMPFC_mask,min_studies=150)

# Using remaining voxels to compare to  voxels of VMPFC and set min studies reporting activations in remaining voxels

reference = Clusterable(dataset,mask=unVMPFC_mask,min_studies=150)

# PCA is used as dimension reduction since correlating mask voxels with remaining voxels is computationally intensive (large matrix)

pca_reference = reference.transform(PCA(n_components=100,svd_solver='randomized'),transpose=True)



# parcellation



# Finding the Pearson r between voxels of VMPFC  and PCA components

distances = pairwise_distances(roi.data,reference.data,metric='correlation')

# Performing k-means (or other algorithms) clustering 

labels = [KMeans(n_clusters=n).fit_predict(distances) + 1 for n in range(2,6)]

#labels = [SpectralClustering(n_clusters=n).fit_predict(distances) + 1 for n in range(2,6)]
#labels = [AgglomerativeClustering(n_clusters=n).fit_predict(distances) + 1 for n in range(2,6)]
#labels = [MiniBatchKMeans(n_clusters=n).fit_predict(distances) + 1 for n in range(2,6)]




# Validity measure of clusters - higher is better

sil_avg = [silhouette_score(distances, label) for label in labels]
x = np.arange(2,6)
plt.scatter(x,sil_avg)
plt.xlabel('Parcellation Based on Meta-analytic Co-activation')




# Visualization



VMPFC_img=nb.load(VMPFC_mask)
VMPFC_data=VMPFC_img.get_fdata()

images = [np.zeros(VMPFC_data.shape) for label in labels]
header = roi.masker.get_header()
affine = VMPFC_img.affine


# saving results of parcellation to nifti files

for i,label in enumerate(labels):
    header['cal_max'] = label.max()
    header['cal_min'] = label.min()
    voxel_labels = roi.masker.unmask(label)
    images[i] = nib.nifti1.Nifti1Image(voxel_labels, affine, header=header) 
    images[i].to_filename('VMPFC_k%s.nii' % str(i+2))
    
colors = ListedColormap(sns.color_palette('Set1',n_colors=6))

for img in images:
    nplt.plot_roi(img,draw_cross=False,cmap=colors)

for n in range(2,6):
    nplt.plot_roi('VMPFC_k'+str(n)+'.nii', display_mode='x', 
                  cut_coords=range(-10, 12, 2), cmap=colors, draw_cross=False, 
                  title='MACA parcellation: k-'+str(n))  