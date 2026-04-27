
"""Plotting script for STEP4 `f2` and `R_AB` outputs.

This file reads the function pickles produced by the STEP4 transition /
correlation analysis and creates the final `omega`-dependent plots.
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
from sklearn.metrics import r2_score
import warnings
from qutip.utilities import clebsch
from mpl_toolkits import mplot3d
start = time.time()
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D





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

def pauli_kron_two(sigma1,sigma2,n,pair):
    arr=[np.array([[1,0],[0,1]],dtype=np.complex64)]*n
    arr[pair[0]]=sigma1
    arr[pair[1]]=sigma2
    outvar=arr[0]
    for ll in range(1,n):
            outvar=np.kron(outvar,arr[ll])
    return outvar



def cfitlin(x,a,b):
    return a*np.float64(x)+b

def cfit(x,a,b):
    return a*x**b

def cfit2(x,a,b,c):
    return (a*x**b)+c

def cfitNorm(x,a,mu,var):
    return a*np.exp(-((x-mu)**2)/var)

def cfitLorentz(x,a,mu,var):
    return a*(1/np.pi)*(var/((x-mu)**2+var**2))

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

def BackgroundAvOpt(Xaxis,Yaxis,inputA,outputA,windowX,windowY):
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
    prevAv=np.sum((inputA[0:avsizetopX,0:avsizetopY].ravel()))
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
            outputA[i,j]=sum(abs(inputA[max(i-avsizebotX,0):min(i+avsizebotX,sizeX-1),max(j-avsizebotY,0):min(j+avsizebotY,sizeY-1)].ravel()))
            #prevAv=outputA[i,j]
            outputA[i,j]= outputA[i,j]/np.count_nonzero(abs(inputA[max(i-avsizebotX,0):min(i+avsizebotX,sizeX-1),max(j-avsizebotY,0):min(j+avsizebotY,sizeY-1)].ravel()))


def BackgroundAv(Xaxis,Yaxis,inputA,outputA,windowX,windowY):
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
    prevAv=np.sum((inputA[0:avsizetopX,0:avsizetopY].ravel()))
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
            outputA[i,j]=np.sum(abs(inputA[max(i-avsizebotX,0):min(i+avsizebotX,sizeX-1),max(j-avsizebotY,0):min(j+avsizebotY,sizeY-1)].ravel()))
            outputA[i,j]= outputA[i,j]/np.count_nonzero(abs(inputA[max(i-avsizebotX,0):min(i+avsizebotX,sizeX-1),max(j-avsizebotY,0):min(j+avsizebotY,sizeY-1)].ravel()))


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

def RemoveFraction(frac, elements):
    out=[]
    for e in elements:
        if rnd.random()>=frac:
            out.append(e)
    return out
    

def densityOS(energies, out, window):
    for i in range(0, len(out)):
        
        window_min= energies[i] - window/2
        window_max= energies[i] + window/2
        for j in range(0, len(energies)):
            if energies[j]>=window_min and  energies[j]<=window_max:
                out[i]=out[i]+1
            
            
        
# plt.rcParams['text.usetex'] = True
timePerStep=15*0.001/36

steps=range(28,36+1)


Ts=[ 15*0.001]
#Ts=np.zeros(len(steps))


J=1
#h=0.5
#g=1.05

#for s in range(len(steps)):
#    Ts[s] = steps[s]*timePerStep

DoHamiltonian=False


Es=[0]

FitOffdiag='G'
Obs1_name='ObsT10mid'
Obs2_name='ObsT10mid'
SolveH=False
DoCG=False
nqubitsA=[10]
#nqubitsA=[6,7,8,9,10,11,12]

Delta=1

random_frac=0.3

hist_size=35

hist_size_gaps=50

Bfield_z=0.00

Bfield_y=0.00

Bfield_x=0.00

S2_pick=[0,2,6,12,20,30,42,56]  #0,2,6,12,20

M_pick=[0]

#E_windows=[0.03,0.05,0.075,0.1,0.15,0.2]

E_window=2
HistWindowL=0.1
HistWindowW=0.1
HistWindowBGOffset=0.6

CGwindow=0.1

DOSwindow=0.3


diag_hists=np.empty([len(nqubitsA),hist_size+1])  
offdiag_hists=np.empty([len(nqubitsA),hist_size+1])    
diag_counts=np.empty([len(nqubitsA),hist_size])  
offdiag_counts=np.empty([len(nqubitsA),hist_size])  


vars_diag=np.zeros([len(nqubitsA)])
vars_offdiag=np.zeros([len(nqubitsA)])

vars_err_diag=np.zeros([len(nqubitsA)])
vars_err_offdiag=np.zeros([len(nqubitsA)])

vars_ratio=np.zeros([len(nqubitsA)])


for kkk in range(0,len(nqubitsA)):
    nqubits=nqubitsA[kkk]
    
    # with open(str(nqubits)+'Q_EsolvedHeisBlockD_Delta'+str(Delta)+'.pickle', 'rb') as f:
    #     [enrgy_val, enrgy_vec, E_S2_m] = pickle.load(f)
 
    # enrgy_vec=np.array(enrgy_vec, dtype=np.float16)


    with open('Q='+str(nqubits)+'DOS.pickle', 'rb') as f:
        [densityOSall,DiagGaussFits, DOSwindow] = pickle.load(f)

    with open('Heis_'+Obs1_name+'\\Q='+str(nqubits)+'jjs_Delta='+str(Delta)+'.pickle', 'rb') as f:
        [unique_jj1,actual_jj1]=pickle.load(f)   
    
    actual_jj1=np.sort(actual_jj1,0)
    
    with open('Heis_'+Obs2_name+'\\Q='+str(nqubits)+'jjs_Delta='+str(Delta)+'.pickle', 'rb') as f:
        [unique_jj2,actual_jj2]=pickle.load(f)   
    
    actual_jj2=np.sort(actual_jj2,0)
    

    # if actual_jj1==actual_jj2:
    #     print('actual_jj equal')
    # else:
    #     print('actual_jj not equal!!!!!!!!!!!!!!')
    
    OffdiagGaussFits=[]
    
    for j in range(0, len(actual_jj1)):
        
        
        
        
        # title ='Q='+str(nqubits)+' '+str(Obs1_name)+ 'Scatter offdiagonal  elements s=' +str(list(actual_jj1[j]))+'_transition_Delta'+str(Delta)
        # with open('Heis_'+Obs1_name+'\\'+title+'.pickle', 'rb') as f:
        #     [Obs_offdiag_filterM_EsX1, Obs_offdiag_filterM_EsY1,Obs_offdiag_filterM1]=pickle.load(f)
            
            
        # title ='Q='+str(nqubits)+' '+str(Obs2_name)+ 'Scatter offdiagonal  elements s=' +str(list(actual_jj2[j]))+'_transition_Delta'+str(Delta)
        # with open('Heis_'+Obs2_name+'\\'+title+'.pickle', 'rb') as f:
        #     [Obs_offdiag_filterM_EsX2, Obs_offdiag_filterM_EsY2,Obs_offdiag_filterM2]=pickle.load(f)
    
    
    
    
    
    #f2 calculation
    
    
        for Ef2 in Es:
    
            with open('Heis_'+Obs1_name+'\\'+'f2_1_s='+str(actual_jj1[j][0])+' E='+str(Ef2)+'.pickle', 'rb') as f:
                [f2_1,omegasf2,actual_jj1[j]] =pickle.load(f)
                
            omegasf2=np.concatenate((np.flip(-omegasf2[1:]) ,omegasf2))
            f2_1=np.concatenate((np.flip(f2_1[1:]) ,f2_1))
            plt.plot(omegasf2,f2_1, label=r'$\mathcal{E}$='+str(Ef2))
             
            # plt.show()
        title='Q= '+str(nqubits)+' f2 '+' s='+str(actual_jj1[j][0])+' ' + str(Obs1_name)
        plt.ylabel('|f|^2 ')
        plt.xlabel('Omega')
        plt.title(title)
        plt.legend()
        plt.savefig('Heis_'+Obs1_name+'_plots\\'+title+'.jpg',dpi=300)    
        plt.show()
        
        for Ef2 in Es:
    
            with open('Heis_'+Obs2_name+'\\'+'f2_2s='+str(actual_jj2[j][0])+' E='+str(Ef2)+'.pickle', 'rb') as f:
                [f2_2,omegasf2,actual_jj2[j]]=pickle.load( f)
            
            omegasf2=np.concatenate((np.flip(-omegasf2[1:]) ,omegasf2))
            f2_2=np.concatenate((np.flip(f2_2[1:]) ,f2_2))
                
            plt.plot(omegasf2,f2_2, label=r'$\mathcal{E}$='+str(Ef2))
             
            # plt.show()
        title='Q= '+str(nqubits)+' f2'+ 's='+str(actual_jj2[j][0]) +' '+ str(Obs2_name)
        plt.ylabel('|f|^2 ')
        plt.xlabel('Omega')
        plt.title(title)
            
        plt.legend()
        plt.savefig('Heis_'+Obs2_name+'_plots\\'+title+'.jpg',dpi=300) 
        plt.show()   
        
    
        for Ef2 in Es:
    
            with open('Heis_'+Obs1_name+'\\'+'R_AB_s='+str(actual_jj1[j][0])+' E='+str(Ef2)+'.pickle', 'rb') as f:
                [R_AB,omegasf2,actual_jj1[j]] = pickle.load( f)
                
            omegasf2=np.concatenate((np.flip(-omegasf2[1:]) ,omegasf2))
            R_AB=np.concatenate((np.flip(R_AB[1:]) ,R_AB))
            plt.plot(omegasf2,R_AB, label=r'$\mathcal{E}$='+str(Ef2))

        title='Q= '+str(nqubits)+' s='+str(actual_jj1[j][0]) +' Corr' +str(Obs1_name) + str(Obs2_name)
        plt.ylabel('R_AB ')
        plt.xlabel('Omega')
        plt.title(title)
        plt.legend()
        plt.savefig('Heis_'+Obs1_name+'_plots\\'+title+'.jpg',dpi=300) 
        plt.savefig('Heis_'+Obs2_name+'_plots\\'+title+'.jpg',dpi=300) 
        plt.show()   
        
           
                

    
    
 
