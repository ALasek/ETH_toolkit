# -*- coding: utf-8 -*-
"""
Created on Wed May 14 10:43:22 2025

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


nqubits=[12,14,16]
Obs_name='ObsT00midJD'



for nqubit in nqubits:
    
    with open('.//pickles//'+str(nqubit)+'Q_EsolvedHeisBlockD_Delta'+str(1)+'splitMSavebyM.pickle', 'rb') as f:
        [enrgy_val_i, E_S2_m] = pickle.load(f)    
        
    filesNATS = glob.glob('.//FDT//Heis_'+Obs_name+'fitlinbetaNATS_Q='+str(nqubit)+'eigindex=*.pickle')
    
    filesEQ = glob.glob('.//FDT//Heis_'+Obs_name+'fitlinbeta_Q='+str(nqubit)+'eigindex=*.pickle')
    
    for fileNATS in filesNATS:
        
        match = re.search(r'eigindex=(\d+)',fileNATS)
        
        eigind=int(match.group(1))
        
        E=enrgy_val_i[eigind]
    
        with open(fileNATS, 'rb') as f:
            [omegasNATS,beta_fitlin_NATS] = pickle.load(f)
            
            
        print('NATS beta = ' +str(beta_fitlin_NATS) +' for N= ' +str(nqubit)+' E='+str(E))
            

    for fileEQ in filesEQ:
        
        match = re.search(r'eigindex=(\d+)',fileEQ)
        
        eigind=int(match.group(1))
        
        E=enrgy_val_i[eigind]
    
        with open(fileEQ, 'rb') as f:
            [omegasEQ,beta_fitlin_EQ] = pickle.load(f)
            
            
        print('EQ beta = ' +str(beta_fitlin_EQ) +' for N= ' +str(nqubit)+' E='+str(E))