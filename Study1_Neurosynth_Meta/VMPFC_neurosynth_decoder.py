#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Mar 13 22:48:39 2021

@author: donghui
"""

# Analysis tools for image decoding (https://github.com/neurosynth/neurosynth)

from neurosynth import Dataset
from neurosynth import decode

# neurosynth database

dataset=Dataset('../database.txt')
dataset.add_features('../features.txt')

# decoding
decoder = decode.Decoder(dataset, features=['autobiographical','reward','social','emotion','autobiographical memory','emotional','value','social cognition','decision making','affective','fear','theory mind','choice','depression','mind','motivation','decision','valence'])
data = decoder.decode(['../aVMPFC.nii.gz', '../mVMPFC.nii.gz', '../pVMPFC.nii.gz'], save='../decoding_results.txt')
