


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
from scipy.optimize import fsolve
from scipy.optimize import root_scalar

import sys

def part_tr_sp(rho,n,m):
    #trace-out all but 1st m qubits
    #up=np.array([1,0])
    #dwn=np.array([0,1])
    #t1=...np.kron(np.identity(2),np.kron(np.identity(2),up))
    #t2=...np.kron(np.identity(2),np.kron(np.identity(2),dwn))
    outvar=rho
    for ll in range(n,m,-1):
        t1=sp.lil_matrix((2**(ll-1),2**ll))
        t2=sp.lil_matrix((2**(ll-1),2**ll))
        for kk in range(2**(ll-1)):
            t1[kk,2*kk]=1
            t2[kk,2*kk+1]=1
        #endfor
        outvar=t1@outvar@t1.transpose() + t2@outvar@t2.transpose()
    #endfor
    return outvar



def measureSsingle(direction,qubitnr,nqubits):
    eye=np.array([[1,0],[0,1]])
    z = np.array([[1,0],[0,-1]])
    x = np.array([[0,1],[1,0]])
    y = np.array([[0,-1j],[1j,0]])
    out=[1]
    if direction=='x':
        m=x
    elif direction=='y':
        m=y
    elif direction=='z':
        m=z
        
    
    for i in range(0,nqubits):
        if (i)==qubitnr:
            out=np.kron(m,out)
        else:
            out=np.kron(eye,out)
    return out
   

def rotateSsingle(angle,direction,qubitnr,nqubits):
    eye=np.array([[1,0],[0,1]])
    Ry = np.array([[np.cos(angle/2),-1*np.sin(angle/2)],[np.sin(angle/2),np.cos(angle/2)]])
    Rx = np.array([[np.cos(angle/2),-1j*np.sin(angle/2)],[-1j*np.sin(angle/2),np.cos(angle/2)]])
    Rz = np.array([[np.exp(-1j * angle/2),0],[0,np.exp(1j * angle/2)]])
    out=[1]
    if direction=='x':
        Rm=Rx
    elif direction=='y':
        Rm=Ry
    elif direction=='z':
        Rm=Rz
        
    
    for i in range(0,nqubits):
        if (i)==qubitnr:
            out=np.kron(Rm,out)
        else:
            out=np.kron(eye,out)
    return out
        
def rotateSall(angle,direction,nqubits):
    eye=np.array([[1,0],[0,1]], dtype=np.complex64)
    Ry = np.array([[np.cos(angle/2),-1*np.sin(angle/2)],[np.sin(angle/2),np.cos(angle/2)]], dtype=np.complex64)
    Rx = np.array([[np.cos(angle/2),-1j*np.sin(angle/2)],[-1j*np.sin(angle/2),np.cos(angle/2)]], dtype=np.complex64)
    Rz = np.array([[np.exp(-1j * angle/2),0],[0,np.exp(1j * angle/2)]], dtype=np.complex64)
    out=[1]
    if direction=='x':
        Rm=Rx
    elif direction=='y':
        Rm=Ry
    elif direction=='z':
        Rm=Rz
        
    
    for i in range(0,nqubits):
        out=np.kron(Rm,out)

    return out
     


def pauli_sum(sigma,n):
    #works only for 5 or more qubits
    outvar=np.zeros((2**n,2**n))+(1j)*np.zeros((2**n,2**n), dtype=np.complex64)
    for ll in range(n):
        arr=[np.array([[1,0],[0,1]], dtype=np.complex64)]*n
        arr[ll]=sigma
        temp=arr[0]
        for kk in range(1,n):
            temp=np.kron(temp,arr[kk])
        outvar=outvar+temp
    return outvar

def pauli_single(sigma,ind,n):
    #works only for 5 or more qubits
    
    arr=[np.array([[1,0],[0,1]], dtype=np.complex64)]*n
    arr[ind]=sigma
    temp=arr[0]
    for kk in range(1,n):
        temp=np.kron(temp,arr[kk])
    
    return temp


def pauli_kron(sigma,n,pair):
    arr=[np.array([[1,0],[0,1]],dtype=np.complex64)]*n
    arr[pair[0]]=sigma
    arr[pair[1]]=sigma
    outvar=arr[0]
    for ll in range(1,n):
            outvar=np.kron(outvar,arr[ll])
    return outvar




def pauli_kron_sp(sigma,n,pair):
    sigma=sp.bsr_matrix(sigma)
    i1=pair[0]
    i2=pair[1]
    
    if abs(i2-i1)>1:
        eye1=sp.eye(2**(n-i2-1),dtype=np.int8)
        eye2=sp.eye(2**(i2-i1-1),dtype=np.int8)
        eye3=sp.eye(2**(i1),dtype=np.int8)
        return sp.kron(eye3,sp.kron(sigma,sp.kron(eye2,sp.kron(sigma,eye1))))
    else:
        eye1=sp.eye(2**(n-i2-1),dtype=np.int8)
        eye3=sp.eye(2**(i2-1),dtype=np.int8)
        return sp.kron(eye3,sp.kron(sigma,sp.kron(sigma,eye1)))


def pauli_kron_two(sigma1,sigma2,n,pair):
    arr=[np.array([[1,0],[0,1]],dtype=np.complex64)]*n
    arr[pair[0]]=sigma1
    arr[pair[1]]=sigma2
    outvar=arr[0]
    for ll in range(1,n):
            outvar=np.kron(outvar,arr[ll])
    return outvar


def pauli_kron_two_sp(sigma1,sigma2,n,pair):
    sigma1=sp.bsr_matrix(sigma1)
    sigma2=sp.bsr_matrix(sigma2)
    i1=pair[0]
    i2=pair[1]
    
    if abs(i2-i1)>1:
        eye1=sp.eye(2**(n-i2-1),dtype=np.int8)
        eye2=sp.eye(2**(i2-i1-1),dtype=np.int8)
        eye3=sp.eye(2**(i1),dtype=np.int8)
        return sp.kron(eye3,sp.kron(sigma2,sp.kron(eye2,sp.kron(sigma1,eye1))))
    else:
        eye1=sp.eye(2**(n-i2-1),dtype=np.int8)
        eye3=sp.eye(2**(i2-1),dtype=np.int8)
        return sp.kron(eye3,sp.kron(sigma2,sp.kron(sigma1,eye1)))


def F_C(opt_var):
    global Heff
    global nqubits
    global eigenstate_E
    opVec=np.array([Heff-np.real(eigenstate_E)*np.identity(2**nqubits)])
    rho=expm(-opt_var[0]*opVec[0])#+0.0001*np.identity(2**nqubits)
    return np.log(np.real(np.trace(rho)))

def F_C_Sav(opt_var):
    global Heff
    global nqubits
    global eigenstate_E
    global S
    global targetS
    opVec=np.array([Heff-np.real(eigenstate_E)*np.identity(2**nqubits), S-targetS*np.identity(2**nqubits)])
    rho=expm(-opt_var[0]*opVec[0]-opt_var[1]*opVec[1])#+0.0001*np.identity(2**nqubits)
    return np.log(np.real(np.trace(rho)))

def F_GC(opt_var):
    global Heff
    global z_tot
    global Sz_tot
    global nqubits
    global eigenstate_E
    opVec=np.array([Heff-np.real(eigenstate_E)*np.identity(2**nqubits),z_tot-np.real(Sz_tot)*np.identity(2**nqubits)])
    rho=expm(-opt_var[0]*opVec[0]-opt_var[1]*opVec[1])#+0.0001*np.identity(2**nqubits)
    return np.log(np.real(np.trace(rho)))

def F_GC_nonlog(opt_var):
    global Heff
    global z_tot
    global Sz_tot
    global nqubits
    global eigenstate_E
    opVec=np.array([Heff-np.real(eigenstate_E)*np.identity(2**nqubits),z_tot-np.real(Sz_tot)*np.identity(2**nqubits)])
    rho=expm(-opt_var[0]*opVec[0]-opt_var[1]*opVec[1])#+0.0001*np.identity(2**nqubits)
    return np.real(np.trace(rho))

def F_NATS(opt_var):
    opVec=np.array([Heff-np.real(eigenstate_E)*np.identity(2**nqubits),x_tot-np.real(Sx_tot)*np.identity(2**nqubits),y_tot-np.real(Sy_tot)*np.identity(2**nqubits),z_tot-np.real(Sz_tot)*np.identity(2**nqubits)])
    rho=expm(-opt_var[0]*opVec[0]-opt_var[1]*opVec[1]-opt_var[2]*opVec[2]-opt_var[3]*opVec[3])#+0.0001*np.identity(2**nqubits)
    return np.log(np.real(np.trace(rho)))


def cfitlin(x,a,b):
    return a*np.float64(x)+b

def cfit(x,a,b):
    return a*x**b

def cfit2(x,a,b,c):
    return (a*x**b)+c

def cfitNorm(x,a,mu,var):
    return a*np.exp(-((x-mu)**2)/var)

def GOE_beta1(x,a,b):
    return a*x*np.exp(-b*x**2)

def GOE_beta2(x,a,b):
    return a*(x**2)*np.exp(-b*x**2)

def Poisson(x,a,b):
    return a*np.exp(-b*x)

def fidelity(rho,sigma):
    return np.real(np.trace(sqrtm(sqrtm(rho)@sigma@sqrtm(rho))))

def find_nearest(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return [array[idx],idx]


def norm_comm(A,B):
    return np.count_nonzero(A@B-B@A)

def CoarsegrainAvSqAlt(Xaxis,Yaxis,inputA,outputA,windowX,windowY):
    sizeX=inputA.shape[0]
    sizeY=inputA.shape[1]
    
    i=0
    j=0
    
    avsizebotX=find_nearest(Xaxis,Xaxis[sizeX//2]-windowX/2)[1]
    avsizetopX=find_nearest(Xaxis,Xaxis[sizeX//2]+windowX/2)[1]
    avsizebotY=find_nearest(Yaxis,Yaxis[sizeY//2]-windowY/2)[1]
    avsizetopY=find_nearest(Yaxis,Yaxis[sizeY//2]+windowY/2)[1]

    # avsizeX=(avsizetopX-avsizebotX)//2
    # avsizeY=(avsizetopY-avsizebotY)//2
        
    #np.mean
    prevAv=np.sum((inputA[0:avsizetopX,0:avsizetopY].ravel())**2)
    prevAv=prevAv/np.count_nonzero(inputA[0:avsizetopX,0:avsizetopY].ravel())
    outputA[0,0]=prevAv

    step=1


    # avsizebotYprev=avsizebotY
    # avsizetopYprev=avsizetopY
    # avsizebotXprev=avsizebotX
    # avsizetopXprev=avsizetopX
    for i in range(0,sizeX):
        for j in range(0,sizeY):
            #np.mean
            outputA[i,j]=np.sum(abs(inputA[max(i-avsizebotX,0):min(i+avsizebotX,sizeX-1),max(j-avsizebotY,0):min(j+avsizebotY,sizeY-1)].ravel())**2)
            outputA[i,j]= outputA[i,j]/np.count_nonzero(abs(inputA[max(i-avsizebotX,0):min(i+avsizebotX,sizeX-1),max(j-avsizebotY,0):min(j+avsizebotY,sizeY-1)].ravel()))

def RemoveFraction(frac, elements, X, Y):
    out=[]
    Xout=[]
    Yout=[]
    for e in range(0,len(elements)):
        if rnd.random()<=frac:
            out.append(elements[e])
            Xout.append(X[e])
            Yout.append(Y[e])
    return [out,Xout,Yout]
    

def densityOS(energies, out, window):
    for i in range(0, len(out)):
        
        window_min= energies[i] - window/2
        window_max= energies[i] + window/2
        for j in range(0, len(energies)):
            if energies[j]>=window_min and  energies[j]<=window_max:
                out[i]=out[i]+1

def smooth_plot(x, y, window_size):
    window = np.ones(window_size) / window_size
    smoothed_y = np.convolve(y, window, mode='same')
    
    # plt.plot(x, y, label='Original')
    # plt.plot(x, smoothed_y, label='Smoothed')
    # plt.show()

    return smoothed_y



def fft_derivative(x, y):
    n = len(x)
    dx = x[1] - x[0]
    k = np.fft.fftfreq(n, d=dx) * 2j * np.pi  # Frequency domain derivative operator
    y_hat = fft(y)
    dy_dx_hat = k * y_hat
    return np.real(ifft(dy_dx_hat))


def findGamma(gamma, beta_target, Sav):
    global Heff
    global S
    rho_NATS = sp.linalg.expm(-beta_target * Heff - gamma * S)
    return np.trace(S @ rho_NATS)/(rho_NATS.diagonal().sum()) - Sav


J=1

hbar=1
# stateS=3

# stateMSdiff=0

# betas=np.arange(-0.5,0.5,0.05)

# betas=[-0.2,0.0,0.2]
# betas=[-0.2,-0.1,0.0,0.1,0.2]
# betas=np.linspace(-0.2,0.2,16)

#10=60s
#12=

nqubitsA=[8,10,12]

justSop=False




betas=[0.0]

# targetSs=[1,2,3,4]
# targetSs=[0,1,2,3]

#est for 12

# gamma2=x

# gamma1=x

# gamma0=x

#est for 10

gamma2=0.07

# gamma1=x

# gamma0=x


#est for 8

gamma2=-0.2

gamma1=1.13

gamma0=35



# EsLaplace=[10.751157760000002,0.0, -10.055564890000001] #-0.2

# EsLaplace=[0.0]

# EsLaplace=[0.0] #-0.2

mu_target=0

    




#nqubitsA=[6,7,8,9,10,11,12]

Delta=1

random_frac=0.3

hist_size=35

hist_size_gaps=50



# with open('FDT//Heis_'+Obs1_name+'_Q='+str(nqubits)+'f2_E_omegas_s='+str([2,2])+' E0='+str(Es[0])+'nu='+str(abs(0))+'.pickle', 'rb') as f:
#     [f2_E_omega_ex,omegasf2_ex,j_ex,omega2_step_ex] = pickle.load(f)


# omega_resolution=int((omegasf2_ex[-1] - omegasf2_ex[0])/omega2_step_ex) + 1

DOSwindow=0.3

E_window=2
CGwindow=0.2


# with open("DataPath.txt", "r") as file: #make a text file containing your data directory, probobly just .//
#     DataPath = file.read()




rnd.seed(0)

NbetaS=np.zeros((len(nqubitsA),max(nqubitsA)//2))

NgammaS=np.zeros((len(nqubitsA),max(nqubitsA)//2))

for [ni,nqubits] in enumerate(nqubitsA):
        #qubits=10

    
    
    
    for [bi,beta_target] in enumerate(betas):
        

 
 
        with open('.//pickles//'+str(nqubits)+'_beta='+str(beta_target)+'betascanS_betasOutTh.pickle', 'rb') as f:
            [thermalsOut,beta_target,targetSs] = pickle.load(f)
            
            NbetaS[ni,0:len(thermalsOut[:,0])]=thermalsOut[:,0]
            NgammaS[ni,0:len(thermalsOut[:,1])]=thermalsOut[:,1]
            
            
            
  
    
plt.plot(nqubitsA, NbetaS[:,2])


with open('.//pickles//'+str(14)+'_beta='+str(0.0)+'betascanS_betasOutThPARTIAL.pickle', 'rb') as f:
    [thermalsOutP,beta_targetP,targetSsP] = pickle.load(f)

with open('.//pickles//'+str(14)+'_beta='+str(0.0)+'betascanS_betasOutThPARTIAL2.pickle', 'rb') as f:
    [thermalsOutP2,beta_targetP2,targetSsP2] = pickle.load(f)
