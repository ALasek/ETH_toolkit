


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

from multiprocessing import shared_memory
import multiprocessing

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
    global Etot
    
    opVec=np.array([Heff-np.real(Etot)*np.identity(2**nqubits)],dtype=np.float64)
    rho=expm(-opt_var[0]*opVec[0])#+0.0001*np.identity(2**nqubits)
    return np.log(np.real(np.trace(rho)))

def F_GC(opt_var):
    global Heff
    global z_tot
    global Sz_tot
    global nqubits
    global Etot
    opVec=np.array([Heff-np.real(Etot)*np.identity(2**nqubits),z_tot-np.real(Sz_tot)*np.identity(2**nqubits)])
    rho=expm(-opt_var[0]*opVec[0]-opt_var[1]*opVec[1])#+0.0001*np.identity(2**nqubits)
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


def fill_zeros_linear(arr):
    arr = np.asarray(arr, dtype=float)
    filled = arr.copy()
    n = len(arr)

    start = 0
    while start < n:
        if filled[start] == 0:
            end = start
            while end < n and filled[end] == 0:
                end += 1

            left = start - 1
            right = end

            left_val = filled[left] if left >= 0 else None
            right_val = filled[right] if right < n else None

            if left_val is not None and right_val is not None:
                # Linear interpolation
                num_points = end - start + 1
                interp_vals = np.linspace(left_val, right_val, num_points + 1)[1:-1]
                filled[start:end] = interp_vals
            else:
                # Skip filling if segment touches the edge
                pass

            start = end
        else:
            start += 1

    return filled


def ffunctrescale(f2, Sav):
    return (np.sqrt(f2)/( np.sqrt(2*Sav +1) ))

def linear_model(x, a, b):
    return a * x + b

def CorrSumTask(oind,PsiEs,psisoutAllStack,eigenstate_ED,nqubits,omega,deltaOmega,ObsBasisPrecalc,Q):
    
    localsum=0
    Eiii=0
    for Eprime in PsiEs:
        if (abs(Eprime-(eigenstate_ED*nqubits)-omega) <= deltaOmega/2 ) :#and int(E_S2_m_unsorted[Eiii,1])==s0*(s0+1): #Filter for S=0 or other value?
            
            psiprime=psisoutAllStack[:,Eiii].toarray()
    
            localsum=localsum+  abs(np.transpose(np.conjugate(psiprime))@ObsBasisPrecalc)**2
        Eiii=Eiii+1
    
    Q.put([oind,localsum])
    
    
def clearLog(n,logid):
    with open('.//logs//LOGSABe'+str(n)+str(logid)+'.txt', 'w') as f:
        f.write('start')
    
def writeLog(string,n,logid):
    with open('.//logs//LOGSABe'+str(n)+str(logid)+'.txt', 'a') as f:
        f.write('\n')
        f.write(str(string))
  
    
def interpolate_missing(arr):
    arr = np.asarray(arr, dtype=float)
    mask = ~np.isfinite(arr)  # True where arr is inf or nan
    
    if mask.all():
        raise ValueError("All values are inf or nan; cannot interpolate.")
    
    x = np.arange(len(arr))
    arr[mask] = np.interp(x[mask], x[~mask], arr[~mask])
    
    return arr

if __name__ == "__main__":
    
    logid = random.randint(0, 9999)
    
    varname = str(random.randint(1000, 9999))
    
    J=1
    
    hbar=1
    # stateS=3

    
    nqubits=18
    
    dim=2**nqubits

    betas=[-0.2]
    
    
    
    

    with open('.//pickles//'+str(nqubits)+'Q_EsolvedHeisBlockD_Delta'+str(1)+'splitMSavebyM.pickle', 'rb') as f:
        [enrgy_val_i, E_S2_m] = pickle.load(f)
    
    
    enrgy_val_i_unsorted=enrgy_val_i
    E_S2_m_unsorted=E_S2_m
            
    Esort=np.argsort(enrgy_val_i)
    
    enrgy_val_i=enrgy_val_i[Esort]
    # enrgy_vec=enrgy_vec[:,Esort]
    E_S2_m=E_S2_m[Esort,:]
   
    with open('.//pickles//'+str(nqubits)+'Q_HeisBlockD_BlockcountsSavebyM.pickle', 'rb') as f:
        blockcounts = pickle.load(f)
 
    
    
    validS=(np.arange(0,nqubits//2+0.01,1))
    
    validS=validS.astype(int)
    

    
    
    for [beteind, beta] in enumerate(betas):
        
        

        
    
        plotS=[]
        for vS in validS:
            
            num=0
            den=0
            
            for Eline in E_S2_m:
                if Eline[1]==vS*(vS+1):
                   
            
                    num+=Eline[0]*np.exp(-beta*Eline[0])
                    den+=np.exp(-beta*Eline[0])
                
              

            plotS.append(num/den)
            
        with open('.//pickles//'+str(nqubits)+'EthermalByS_beta='+str(beta)+'.pickle', 'wb') as f:
            pickle.dump([validS,plotS],f)
            
        plt.scatter(validS,plotS,label='$\\beta=$'+str(beta))
    plt.legend()
    plt.title('N='+str(nqubits)+' E thermal average by S')
    plt.xlabel('S')
    plt.ylabel('E')
    plt.savefig('FDT_plots//'+'Q'+str(nqubits)+'S_E_ThermAverage.jpg',dpi=300)
    plt.show()

    

    # with open('.//pickles//'+str(nqubits)+'_beta='+str(beta)+'betascanS_betasOutTh.pickle', 'rb') as f:
    #     [thermalsOut,beta_target,targetSs] = pickle.load(f)
        
    # plt.scatter(validS,plotS,label='1. Project onto S subspace ')
    # plt.scatter(targetSs,thermalsOut[:,0]*nqubits,label='2. $-\\beta (H -  \\gamma S)$ ')
    # plt.axhline(y=E0, color='r', linestyle='--', linewidth=2, label='3. $-\\beta H $ -ignoring S')
    # plt.xlabel('S')
    # plt.ylabel('E')
    # plt.title('N='+str(nqubits)+' method of finding E: comparison for $\\beta=$'+str(beta))
    # plt.legend()
    # plt.savefig('FDT_plots//'+'Q'+str(nqubits)+'_beta='+str(beta)+'S_E_COMPARISON.jpg',dpi=300)
    # plt.show()