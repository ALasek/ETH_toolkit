# -*- coding: utf-8 -*-
"""
Created on Mon Apr  3 21:16:58 2023

@author: OlekAdmin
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
from sklearn.metrics import r2_score

from mpl_toolkits import mplot3d



nqubitsA=[10,12,14]


A=np.zeros([3,8,2])

nq=0

for nqubits in nqubitsA:

    with open('Q='+str(nqubits)+'DOS.pickle', 'rb') as f:
       [densityOSall,DiagGaussFits, DOSwindow] =  pickle.load(f)
       
       for e in DiagGaussFits:
           ind=e[0]
           A[nq,ind-1,0]=e[1]
           
       for e in densityOSall:
           ind=e[2]
           A[nq,ind-1,1]=max(e[0])
           
    nq=nq+1
    
    

# variance vs nr of qubits for each s
for i in range(0, 8):
    
    ploty=np.zeros(3)
    
    ploty[:]=A[:,i,0]
    
    plt.scatter(nqubitsA,ploty, label='s='+str(i+1))

plt.xlabel('Number of qubits')
plt.ylabel('Diagonal elements variance')
plt.ylim((0.00,0.14))
plt.legend()
plt.savefig('DOS_var_vsQ.jpg',dpi=300)
plt.show()
    

# DOS max vs nr of qubits for each s

for i in range(0, 8):
    
    ploty=np.zeros(3)
    
    ploty[:]=A[:,i,1]/DOSwindow
    
    plt.scatter(nqubitsA,ploty, label='s='+str(i+1))

plt.xlabel('Number of qubits')
plt.ylabel('DOS maximum')
plt.ylim((1,100))
plt.legend()
plt.savefig('DOS_DOS_vsQ.jpg',dpi=300)
plt.show()



# variance * DOS max vs nr of qubits for each s
for i in range(0, 8):
    
    ploty1=np.zeros(3)
    ploty2=np.zeros(3)
    ploty1[:]=A[:,i,0]
    ploty2[:]=A[:,i,1]*DOSwindow
    
    plt.scatter(nqubitsA,ploty1/ploty2, label='s='+str(i+1))

plt.xlabel('Number of qubits')
plt.ylabel('Diagonal elements variance * DOS max')
#plt.ylim((0.01,0.14))
plt.legend()
plt.savefig('DOS_varTimesDOS_vsQ.jpg',dpi=300)
plt.show()
    

#individual nq = 14, variance vs DOS for each s
ploty1=np.zeros(8)
ploty2=np.zeros(8)


ploty1[:]=A[2,:,0]
ploty2[:]=A[2,:,1]/DOSwindow

plt.scatter(np.arange(0,8),ploty1*ploty2 ) #, label='s='+str(i+1))

plt.xlabel('s')
plt.ylabel('Diagonal elements variance * DOS max, N=14')
#plt.ylim((0.01,0.14))
plt.legend()
plt.savefig('DOS_varTimesDOS_Q14.jpg',dpi=300)
plt.show()
    


