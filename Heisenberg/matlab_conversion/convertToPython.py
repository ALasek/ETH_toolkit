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
# from pympler import asizeof
import sys
import psutil
import multiprocessing
import concurrent.futures

# import csr
# import numba as nb
# from numba.typed import Dict
# from numba import types
from scipy.io import savemat
import struct


def savetobin(name,array):
    with open(name, "wb") as f:
        for number in array:
            f.write(struct.pack('f', number))

def read_long_long_array(filename):
    # Read the binary file into a NumPy array of 64-bit integers
    long_long_array = np.fromfile(filename, dtype=np.int64)
    return long_long_array

def read_floats(filename):
    # Read the binary file into a NumPy array of floats
    float_array = np.fromfile(filename, dtype=np.float32)
    return float_array

def read_single_int(filename, offset=0, int_size=8):
    with open(filename, 'rb') as file:
        file.seek(offset)  # Move to the specified offset if needed
        int_data = file.read(int_size)  # Read 4 bytes (32-bit integer)
        integer = struct.unpack('i', int_data)[0]  # 'i' is for 32-bit int
    return integer



nqubits=18

dim=2**nqubits
Obs_name='ObsT10mid'


file_nnz = ('.//pickles//'+str(nqubits)+'Output_nnz.bin') 

nnz = read_single_int(file_nnz)

file_data= ('.//pickles//'+str(nqubits)+'Output_data.bin') 
data = read_floats(file_data)
    
file_cols= ('.//pickles//'+str(nqubits)+'Output_cols.bin') 
cols = read_long_long_array(file_cols)

file_indptr= ('.//pickles//'+str(nqubits)+'Output_indptr.bin') 
indptr = read_long_long_array(file_indptr)    

Obs_basis = sp.csr_matrix((data, cols, indptr), shape=(dim, dim))
    
Obs_basis=sp.triu(Obs_basis,format='csr')
with open('.//pickles//'+Obs_name+'Q='+str(nqubits)+'OperatorObsBasisSplitassembleSavebyM_MKL.pickle', 'wb') as f:
    pickle.dump(Obs_basis,f)  
    

# with open('.//pickles//'+Obs_name+'Q='+str(nqubits)+'OperatorObsBasisSplitassembleSavebyM.pickle', 'rb') as f:
#     Obs_basis_good = pickle.load(f)  
    
# with open('.//pickles//'+Obs_name+'Q='+str(nqubits)+'OperatorObsBasisSplitassembleSavebyM_PartialLHS.pickle', 'rb') as f:
#     LHS_good = pickle.load(f)  

# with open('.//pickles//'+Obs_name+'Q='+str(nqubits)+'OperatorObsBasisSplitassembleSavebyM_PartialRHS.pickle', 'rb') as f:
#     RHS_good = pickle.load(f)  
    
    
# Obs_basis_direct = np.transpose(LHS_good)@RHS_good
