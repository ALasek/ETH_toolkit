# -*- coding: utf-8 -*-
"""
Created on Mon May 19 16:02:44 2025

@author: Olek
"""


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
# from sklearn.metrics import r2_score
import warnings
from qutip.utilities import clebsch
from mpl_toolkits import mplot3d
start = time.time()
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter

from scipy.fftpack import fft, ifft

import glob

import re
import os

import random




nqubitsA=[12]


Obsname='ObsT00midJD'


for nqubits in nqubitsA:
    
    
    try:
    
        with open('.//pickles//'+str(nqubits)+'betascan02.pickle', 'rb') as f:
            [betas,Es] = pickle.load(f)
            
        plt.plot(Es,betas)
        plt.xlabel('E')
        plt.ylabel('beta')
        plt.show()
        
    except:
        print("betascan doesn't exist")
        
        
    try: 
        with open('.//pickles//'+str(nqubits)+'betascanS02.pickle', 'rb') as f:
            [betas,Ss] = pickle.load(f)
            
        plt.plot(Ss,betas)
        plt.xlabel('E')
        plt.ylabel('<S>')
        plt.show()
            
    except:
        print("betascanS doesn't exist")
        
    
    # Obsfolder="Heis_"+Obsname
        
    Obsfiles = glob.glob('.//FDT//Heis_'+Obsname+'_Q='+str(nqubits)+'f2_E_omegas_s='+'*'+' E0='+'*'+'nu='+'*'+'.pickle')
     
    
    
    pattern = re.compile(re.escape('E0=') + r'([-+]?\d*\.?\d+)' + re.escape('nu='))
    
    # Set to store unique numbers
    unique_numbers = set()
    
    # Search through file names
    for name in Obsfiles:
        match = pattern.search(name)
        if match:
            unique_numbers.add(float(match.group(1)))  # convert to float for numerical use
    
    # Result as sorted list
    result = sorted(unique_numbers)
    
    print(result)
     
    # with open('FDT//Heis_'+Obs1_name+'_Q='+str(nqubits)+'f2_E_omegas_s='+str(j)+' E0='+str(E0)+'nu='+str(nu)+'.pickle', 'wb') as f:
    #     pickle.dump([f2_1,omegasf2,j,omega2_step,dvalf2], f)
        
        
        
    
    
    