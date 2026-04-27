# -*- coding: utf-8 -*-
"""
Created on Tue Oct  1 03:41:11 2024

@author: Olek
"""
from multiprocessing import shared_memory
import numpy as np
from scipy import sparse as sp
from scipy.linalg import expm, logm, sqrtm
from scipy import special
from numpy import linalg as LA
import scipy.optimize
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import pickle
from matplotlib.font_manager import FontProperties
import math
from scipy.io import loadmat
import qutip
import csv
import random as rnd
import time
from sklearn.metrics import r2_score
import warnings
from qutip.utilities import clebsch
from mpl_toolkits import mplot3d
start = time.time()
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
import os
import ast
from pympler import asizeof
import sys
import psutil
import multiprocessing
import concurrent.futures

import csr
import numba as nb
from numba.typed import Dict
from numba import types
from scipy.io import savemat
import struct

def savetobin(name,array):
    with open(name, "wb") as f:
        for number in array:
            f.write(struct.pack('f', number))


nqubits=12
Obs_name='ObsT10mid'
tofp16=False

with open('.//pickles//'+Obs_name+'Q='+str(nqubits)+'OperatorObsBasisSplitassembleSavebyM_PartialLHS.pickle', 'rb') as f:
    Obs_basis=pickle.load(f)  
    

# Obs_basis=np.transpose(Obs_basis)
Obs_basis=Obs_basis.tocsr()
#Obs_basis=Obs_basis.atype(np.float32)

#Obs_basis.data.tofile("PartialLHS_data.bin")
savetobin('.//pickles//'+str(nqubits)+"PartialLHS_data.bin",Obs_basis.data )
Obs_basis.indices.tofile('.//pickles//'+str(nqubits)+"PartialLHS_indices.bin")
Obs_basis.indptr.tofile('.//pickles//'+str(nqubits)+"PartialLHS_indptr.bin")

# np.savez("Obs_basis_csr_matrix.npz", data=Obs_basis.data, indices=Obs_basis.indices, indptr=Obs_basis.indptr, Obs_basis=csr.shape)
# data = {
#     'A_data': Obs_basis.data,
#     'A_indices': Obs_basis.row,
#     'A_indptr': Obs_basis.col,
#     'A_shape': Obs_basis.shape
# }

# # Save to .mat file
# savemat('Obs_basis.mat', data)


# del data
del Obs_basis
    
    
print('loading partial rhs')
with open('.//pickles//'+Obs_name+'Q='+str(nqubits)+'OperatorObsBasisSplitassembleSavebyM_PartialRHS.pickle', 'rb') as f:
    Obs_basis_i= pickle.load(f)  
    

#Obs_basis_i=Obs_basis_i.atype(np.float32)

#Obs_basis_i.data.tofile("PartialRHS_data.bin")
savetobin('.//pickles//'+str(nqubits)+"PartialRHS_data.bin",Obs_basis_i.data )

Obs_basis_i.indices.tofile('.//pickles//'+str(nqubits)+"PartialRHS_indices.bin")
Obs_basis_i.indptr.tofile('.//pickles//'+str(nqubits)+"PartialRHS_indptr.bin")

# np.savez("Obs_basis_i_csr_matrix.npz", data=Obs_basis_i.data, indices=Obs_basis_i.indices, indptr=Obs_basis_i.indptr, Obs_basis_i=csr.shape)
# Obs_basis_i=Obs_basis_i.tocoo()
# data = {
#     'B_data': Obs_basis_i.data,
#     'B_indices': Obs_basis_i.row,
#     'B_indptr': Obs_basis_i.col,
#     'B_shape': Obs_basis_i.shape
# }
del Obs_basis_i
# Save to .mat file
# savemat('Obs_basis_i.mat', data)