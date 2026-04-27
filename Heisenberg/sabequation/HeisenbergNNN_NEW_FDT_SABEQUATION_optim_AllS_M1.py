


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
    
    # stateMSdiff=0
    
    # time.sleep(60*60)
    
    nqubitsA=[12]
    
    METHOD='Projected'

    # betas=[-0.2,0.0,0.2]
    betas=[0.2]
    
    if len(betas)>0:
        Es=betas
    
    skipCorr=True
    
    thresholdMult=0.07
    
    OmegaRange=8
    
    DualObs=False
        
    doHeff=False
    
    checkrange=500
    
    ErangeAveraging=0.1
    deltaOmegaFfunction=0.2
    
    
    
    # omega_resolution=45
    Obs1_name_readf2='ObsT00midJD'
    Obs1_name='ObsT20mid'
    
    
    DeltaS=2
    
    if DualObs:
        Obs2_name='ObsT1m1mid'
    else:
        Obs2_name=Obs1_name
        
    
    
    q=int(Obs1_name[5])
    k=int(Obs1_name[4])
    
    
    
    # s0chooses=-[1]
  
    
    statem=0
    
    deltaOmega=0.1
    
    timeSAB=True
    Tsteps=150
    
    findBeta=False
    
    SolveH=False
    #nqubitsA=[6,7,8,9,10,11,12]
    
    Delta=1
    
    random_frac=0.3
    
    hist_size=35
    
    hist_size_gaps=50
    
    

    
    DOSwindow=0.3
    
    E_window=2
    CGwindow=0.2
    
    
    # with open("DataPath.txt", "r") as file: #make a text file containing your data directory, probobly just .//
    #     DataPath = file.read()

    
    
    #(y2z)u(x2y)u(z2x)u
    #"""
    #############################
    # one qubit paulis
    eye=np.array([[1,0],[0,1]], dtype=np.complex64)
    z = np.array([[1,0],[0,-1]], dtype=np.complex64)
    x = np.array([[0,1],[1,0]], dtype=np.complex64)
    y = np.array([[0,-1j],[1j,0]], dtype=np.complex64)
    
    zm=np.array([0,1], dtype=np.complex64)
    xm=np.array([1,-1], dtype=np.complex64)/np.sqrt(2)
    ym=np.array([1,-1j], dtype=np.complex64)/np.sqrt(2)
    
    zp=np.array([1,0], dtype=np.complex64)
    xp=np.array([1,1], dtype=np.complex64)/np.sqrt(2)
    yp=np.array([1,1j], dtype=np.complex64)/np.sqrt(2)
    
    sigVec=np.array([eye,x,y,z])
    
    
    
    
       
    for nqubits in nqubitsA:
        clearLog(nqubits,logid)
        
                
     
            
        
        smoothingparam=int(10*nqubits/8)
        rnd.seed(0)
        
        
            #qubits=10
        dim=2**nqubits
       
        with open('.//pickles//'+str(nqubits)+'Q_EsolvedHeisBlockD_Delta'+str(1)+'splitMSavebyM.pickle', 'rb') as f:
            [enrgy_val_i, E_S2_m] = pickle.load(f)
        
        
        enrgy_val_i_unsorted=enrgy_val_i
        E_S2_m_unsorted=E_S2_m
                
        Esort=np.argsort(enrgy_val_i)
        
        enrgy_val_i=enrgy_val_i[Esort]
        # enrgy_vec=enrgy_vec[:,Esort]
        E_S2_m=E_S2_m[Esort,:]
        
        # del(Esort)
        
        
        
        E_mean=np.mean(enrgy_val_i)
        E_std=np.std(enrgy_val_i)
        
        
        GOEfits=[]
        
        densityOSall=[]
        
        
        with open('.//pickles//'+'Q='+str(nqubits)+'DOS.pickle', 'rb') as f:
            [densityOSall, DOSwindow] = pickle.load(f)
        # del(enrgy_vec)
        
            
        S2_pick=[]
        
        for iii in range(nqubits//2 +1):
            S2_pick.append(iii*(iii+1))
            
        

        
        
        for [betaind,beta] in enumerate(betas):
            
        
                
            with open('FDT//Heis_'+Obs1_name_readf2+'_Q='+str(16)+'f2_E_omegas_s='+str([2,2])+' E0='+str(0.0)+'nu='+str(abs(0))+'.pickle', 'rb') as f:
                [f2_E_omega_ex,omegasf2_ex,j_ex,omega2_step_ex,omega_dvalf2] = pickle.load(f)
            
            
            omega_resolution=int((omegasf2_ex[-1] - omegasf2_ex[0])/omega2_step_ex) + 1
        
            
            
         

            if METHOD=='GammaS':
                with open('.//pickles//'+str(nqubits)+'_beta='+str(beta)+'betascanS_betasOutTh.pickle', 'rb') as f:
                    [thermalsOut,beta_read,targetSs] = pickle.load(f)
                s0chooses=targetSs
            
            #projected
            elif METHOD=='Projected':
                with open('.//pickles//'+str(nqubits)+'EthermalByS_beta='+str(beta)+'.pickle', 'rb') as f:
                    [validS_read,plotS]= pickle.load(f)
                s0chooses=validS_read
            
            
            for [sindex,s0] in enumerate(s0chooses):
                
                start_time = time.time()
                    
                EaveragingStates=[]
                EaveragingStates_inds=[]
            
                if METHOD=='GammaS':
                    E0=thermalsOut[sindex,0]
                elif  METHOD=='Projected':
                    E0=plotS[sindex]/nqubits
                
               
                
                
                        
                index = np.abs(enrgy_val_i/nqubits - E0).argmin()
                
                index_low=  np.abs((enrgy_val_i)/nqubits - (E0-ErangeAveraging/2)).argmin()
                
                index_hi=  np.abs((enrgy_val_i)/nqubits - (E0+ErangeAveraging/2)).argmin()
            
                Eactual=enrgy_val_i[index]/nqubits

                checkvals=E_S2_m[index-checkrange:index+checkrange]
                
                Erangevals=E_S2_m[index_low:index_hi]
                
                checkind=0
                for vals in Erangevals:
                    # print(abs(vals[0]/nqubits - dosEs[index]))
                    if round(0.5 *(np.sqrt(4 *vals[1] + 1) - 1))  == s0 and vals[2]==statem :
                        EaveragingStates.append(vals)
                        EaveragingStates_inds.append(index_low+checkind)
                    checkind+=1
                
                checkind=0
                
                EaveragingStatesLen=len(EaveragingStates)
                
                # Edeltascheck=  abs(checkvals[:,0]/nqubits - Eactual)
                
                valid_states=[]
                valid_states_inds=[]
                #and vals[0]/nqubits - Eactual == min(Edeltascheck)
                
                # and (abs(E0-vals[0])<=maxEnergy*0.2)
                
                for vals in checkvals:
                    # print(abs(vals[0]/nqubits - dosEs[index]))
                    if round(0.5 *(np.sqrt(4 *vals[1] + 1) - 1))  == s0 and vals[2]==statem  :
                        valid_states.append(vals)
                        valid_states_inds.append(index-checkrange+checkind)
                        # eigenstate_ED=vals[0]/nqubits
                        # eigenstate_index=index-checkrange+checkind
            
                    checkind+=1
                
                Edeltamin=999
                
                if len(valid_states)>0:
                
                    for iii in range(len(valid_states)):
                        if abs(valid_states[iii][0]/nqubits - Eactual )<Edeltamin:
                            eigenstate_ED=valid_states[iii][0]/nqubits
                            eigenstate_index=valid_states_inds[iii]
                            
                            eigenstate_state=valid_states[iii]
                            
                            Edeltamin= abs(valid_states[iii][0]/nqubits - Eactual )
      
                    
                    S_AB=np.zeros([omega_resolution,1])
    
                
    
                    #Do time correlation
                    
                    
                    
                    if timeSAB or findBeta:
                        
                       
                    
                        with open('.//pickles//'+Obs1_name+'Q='+str(nqubits)+'OperatorObsBasisSplitassembleSavebyM.pickle', 'rb') as f:
                            Obs_basis = pickle.load(f)   
                    
                        # Obs_basis_t=Obs_basis
                        
                        
                        #not needed ?
                        # eigenvalues, eigenvectors = np.linalg.eigh(Heff.toarray())
                        
                        
                        # eigenstate_vec=eigenvectors[:,eigenstate_index]
                        # eigenstate_ED_direct = 
                        
                        with open('.//pickles//'+str(nqubits)+'Q_HeisBlockD_BlockcountsSavebyM.pickle', 'rb') as f:
                            blockcounts = pickle.load(f)
                        
                        with open('.//pickles//'+str(nqubits)+'Q_HeisBlockD_S='+str(int(s0))+'M='+str(statem)+'splitMSavebyM.pickle', 'rb') as f:
                            psisout = pickle.load(f)
                        
                        
                        s0=int(s0)
                        
                        Esort_sort=np.argsort(Esort)
                        
                        indunsort=np.where(Esort_sort==eigenstate_index)[0]
                        
                        indexblock=-1
                        
                        for si  in range(0,s0+1):
                            if si != s0:
                                indexblock=indexblock+(2*si+1) 
                            else:
                                indexblock=indexblock+ (2*si+1 -(s0)+statem)
                        
                        eigenstate_vec=psisout[:,indunsort[0]-blockcounts[indexblock]].toarray()
                        
                        eigenstate_vec=eigenstate_vec.reshape([dim])
                        
                        if timeSAB:
                            
                            
                            # validS=(np.arange(0,nqubits//2+0.01,1))
                            
                            # validS=validS.astype(int)
                            
                            psisoutAll=[]
                            psisoutAllLens=[0]
                            
                            
                            EindsAll=[]
                            #!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!! just over whatever delta S gives
                            
                            if (s0+DeltaS)<=nqubits//2:
                            
                                for vS in [s0+DeltaS]:
                                    with open('.//pickles//'+str(nqubits)+'Q_HeisBlockD_S='+str(int(vS))+'M='+str(statem+q)+'splitMSavebyM.pickle', 'rb') as f:
                                        psisout = pickle.load(f)
                                    
                                    psilen=psisout.shape[1]
                                    
                                    psisoutAllLens.append(psilen)
                                    
                                    psisoutAll.append(psisout)
                                        
                                    indexblock=-1
                                    
                                    for si  in range(0,vS+1):
                                        if si != vS:
                                            indexblock=indexblock+(2*si+1) 
                                        else:
                                            indexblock=indexblock+ (2*si+1 -(si)+statem+q)
                                            
                                    Einds=(np.arange(blockcounts[indexblock],blockcounts[indexblock+1],1))
                                    Einds=Einds.astype(int)
                                    EindsAll.append(list(Einds))
                                
                                psisoutAllStack=sp.lil_matrix((dim, np.sum(psisoutAllLens)))
                                
                                EindsAll=[item for sublist in EindsAll for item in sublist]
                                
                                iii=0
                                for psi in psisoutAll:
                                    psi=psi.tolil()
                                    if nqubits>16:
                                        divpsi=10
                                        lenpsi=psisoutAllLens[iii+1]-np.sum(psisoutAllLens[0:iii+1])
                                        
                                        for divi in range(divpsi):
                                            if divi==(divpsi-1):
                                                psisoutAllStack[:,np.sum(psisoutAllLens[0:iii+1])+divi*(psisoutAllLens[iii+1]//divpsi):np.sum(psisoutAllLens[0:iii+1])+psisoutAllLens[iii+1]]=psi[:,divi*(psisoutAllLens[iii+1]//divpsi):]
                                            else:
                                                psisoutAllStack[:,np.sum(psisoutAllLens[0:iii+1])+divi*(psisoutAllLens[iii+1]//divpsi):np.sum(psisoutAllLens[0:iii+1])+(divi+1)*(psisoutAllLens[iii+1]//divpsi)]=psi[:,divi*(psisoutAllLens[iii+1]//divpsi):(divi+1)*(psisoutAllLens[iii+1]//divpsi)]
                                    else:
                                        psisoutAllStack[:,np.sum(psisoutAllLens[0:iii+1]):np.sum(psisoutAllLens[0:iii+1])+psisoutAllLens[iii+1]]=psi
                                    iii+=1
                                
                                psisoutAllStack=psisoutAllStack.tocsc()
                                
                                PsiEs=enrgy_val_i_unsorted[EindsAll]
                                
                
                               
                                omegaStep=(2*OmegaRange)/Tsteps
                                
                                omegasEq=np.arange(-OmegaRange,OmegaRange+0.001,omegaStep)
                                
                                S_AB_omegaEQ=np.zeros((len(omegasEq),EaveragingStatesLen))
                                
                                
                                with open('.//pickles//'+str(nqubits)+'Q_HeisBlockD_BlockcountsSavebyM.pickle', 'rb') as f:
                                    blockcounts = pickle.load(f)
                                
                                with open('.//pickles//'+str(nqubits)+'Q_HeisBlockD_S='+str(int(s0))+'M='+str(statem)+'splitMSavebyM.pickle', 'rb') as f:
                                    psisout = pickle.load(f)
                                
                                
                                
                                print('Nr of Averaging estates: '+str(len(EaveragingStates)))
                                
                                writeLog('Nr of Averaging estates: '+str(len(EaveragingStates)),nqubits,logid)
                                
                                # if 'shm1' not in locals():
                                #     shm1= shared_memory.SharedMemory(create=True, size=Obs_basis.nbytes, name='Obs_basis_SHARED'+varname)
                                #     Obs_basis_SHARED = np.ndarray(len1, dtype=np.float32, buffer=shm1.buf)
                                #     Obs_basis_SHARED = Obs_basis  # Copy the original data into shared memory
                                # else:
                                #     shm1.close()
                                #     shm1.unlink()
                                #     time.sleep(timeout)
                                #     shm1= shared_memory.SharedMemory(create=True, size=Obs_basis.nbytes, name='Obs_basis_SHARED'+varname)
                                #     Obs_basis_SHARED =  np.ndarray(len1, dtype=np.float32, buffer=shm1.buf)
                                #     Obs_basis_SHARED = Obs_basis  # Copy the original data into shared memory
                            
                                
                            
                            
                                # eigenstate_vec_matrix=sp.csc_matrix(shape=[dim,len(EaveragingStates) ])
                                eigenstate_vec_matrix=np.zeros([dim,len(EaveragingStates) ])
                            
                                for [jjj,Eavstate] in enumerate(EaveragingStates):
                                    
                                    print('doing Estate matfil= '+str(jjj))
                                    
                                    writeLog('doing Estate matfil= '+str(jjj),nqubits,logid)
                                    
                                    indunsort=np.where(Esort_sort==EaveragingStates_inds[jjj])[0]
                                    
                                    indexblock=-1
                                    
                                    for si  in range(0,s0+1):
                                        if si != s0:
                                            indexblock=indexblock+(2*si+1) 
                                        else:
                                            indexblock=indexblock+ (2*si+1 -(s0)+statem)
                                    
                                    eigenstate_vec_jjj=psisout[:,indunsort[0]-blockcounts[indexblock]].toarray()
                                    
                                    eigenstate_vec_jjj=eigenstate_vec_jjj.reshape([dim])
                                    
                                    eigenstate_vec_matrix[:,jjj]=eigenstate_vec_jjj
                            
                                
                                
                                
                                ObsBasisPrecalcMat=Obs_basis@sp.csc_matrix(eigenstate_vec_matrix)
                                
                                for [jjj,Eavstate] in enumerate(EaveragingStates):
                                    
                                    print('doing Estate= '+str(jjj))
                                    
                                    writeLog('doing Estate= '+str(jjj),nqubits,logid)
                                    
                                   
                                    
                                    ObsBasisPrecalc=ObsBasisPrecalcMat[:,jjj].toarray()
                                    
                                    
                                        
                                    for iii in range(len(omegasEq)):
                                        
                                        omega=omegasEq[iii]
                                        
                                        
                                      
                                 
                                            
                                        # print('starting process '+str(iii))
                                      
                                        
                                      
                                      
                                        Eiii=0
                                        localsum=0
                                        for Eprime in PsiEs:
                                            if (abs(Eprime-(eigenstate_ED*nqubits)-omega) <= deltaOmega/2 ) :#and int(E_S2_m_unsorted[Eiii,1])==s0*(s0+1): #Filter for S=0 or other value?
                                                
                                                psiprime=psisoutAllStack[:,Eiii].toarray()
                                        
                                                localsum=localsum+  abs(np.transpose(np.conjugate(psiprime))@ObsBasisPrecalc)**2
                                            Eiii=Eiii+1
                                        
                                     
                                        S_AB_omegaEQ[iii,jjj]=S_AB_omegaEQ[iii,jjj]+localsum
                                      
                                        
                                      
                                        # ChunktaskByOmegas(iii,j,'EsX1_SHARED','EsY1_SHARED', 'M1_SHARED','EsX2_SHARED','EsY2_SHARED', 'M2_SHARED',len(Obs_offdiag_filterM_EsX1), Ef2,dvalf2,0.5, densityOSall,DOSwindow,  result_queues[-1])
                                        # ChunktaskByOmegas(iii,j,'EsX1_SHARED','EsY1_SHARED', 'M1_SHARED','EsX2_SHARED','EsY2_SHARED', 'M2_SHARED',len(Obs_offdiag_filterM_EsX1), Ef2,dvalf2,omegaEf2, densityOSall,DOSwindow,  result_queues[-1])
                    
                                      
                                        
                                
                                    
                                    
                                    
                                try:
                                    
                                    S_AB_omegaEQ_av=np.zeros(S_AB_omegaEQ.shape[0])
                                    for ijk in range(S_AB_omegaEQ.shape[0]):
                                        S_AB_omegaEQ_av[ijk]=np.mean(S_AB_omegaEQ[ijk,:])
                                        
                                    # S_AB_omegaEQ_av=np.average(S_AB_omegaEQ,axis=1)
                                    
                                    S_AB_omegaEQ_std=np.zeros(S_AB_omegaEQ.shape[0])
                                    for ijk in range(S_AB_omegaEQ.shape[0]):
                                        S_AB_omegaEQ_std[ijk]=np.std(S_AB_omegaEQ[ijk,:])
                                    # S_AB_omegaEQ_std=np.std(S_AB_omegaEQ,axis=1)
                                    
                                        
                                    S_AB_omegaEQ_av=S_AB_omegaEQ_av * 2*np.pi/deltaOmega
                                    
                                    S_AB_omegaEQ_std=S_AB_omegaEQ_std * 2*np.pi/deltaOmega
                                    
                                    with open('FDT//Heis_'+Obs1_name+'SABEQraw_Q='+str(nqubits)+'eigindex='+str(eigenstate_index)+'_DeltaS='+str(DeltaS)+'_'+METHOD+'.pickle', 'wb') as f:
                                        pickle.dump([omegasEq,S_AB_omegaEQ,E0],f)
                                        
                                    with open('FDT//Heis_'+Obs1_name+'SABEQraw_Q='+str(nqubits)+'beta='+str(beta)+'s='+str(s0)+'_DeltaS='+str(DeltaS)+'_'+METHOD+'.pickle', 'wb') as f:
                                        pickle.dump([omegasEq,S_AB_omegaEQ,E0],f)
                                    
                                    # Sratlog_Eq18=np.log(S_AB_omegaEQ_av/S_AB_omegaEQ_av[::-1])
                                    
                                    # Sratlog_Eq18_std= np.sqrt( (S_AB_omegaEQ_std/S_AB_omegaEQ_av)**2 + (S_AB_omegaEQ_std[::-1]/S_AB_omegaEQ_av[::-1])**2 )
                                    
                
                                    
                                    plt.plot(omegasEq,S_AB_omegaEQ_av)
                                    plt.title('KMS EQ 18 s='+str(s0) +' beta='+str(beta))
                                    plt.xlabel('$\\omega$')
                                    plt.ylabel('$S_{AA}$')
                                    plt.savefig('FDT_plots//'+'Q'+str(nqubits)+'_'+Obs1_name+'_S_AB_Equation_E='+str(E0)+'S='+str(s0)+'m='+str(statem)+'_DeltaS='+str(DeltaS)+'.jpg',dpi=300)
                                    plt.show()
                                    
                                    
                                    
                                    plt.errorbar(omegasEq,S_AB_omegaEQ_av, yerr=S_AB_omegaEQ_std)
                                    plt.title('KMS EQ 18 s='+str(s0) +' beta='+str(beta))
                                    plt.xlabel('$\\omega$')
                                    plt.ylabel('$S_{AA}$')
                                    plt.savefig('FDT_plots//'+'Q'+str(nqubits)+'_'+Obs1_name+'_S_AB_EquationErrors_E='+str(E0)+'S='+str(s0)+'m='+'_DeltaS='+str(DeltaS)+str(statem)+'.jpg',dpi=300)
                                    plt.show()
                                    
                                
                                   
                                    threshold = thresholdMult*max(S_AB_omegaEQ_av)
                                    # Find first index from left where value drops below threshold
                                    first_below = next((i for i, val in enumerate(S_AB_omegaEQ_av) if val >= threshold), None)
                      
                                    # Find last index from right where value is still >= threshold
                                    last_above = next((i for i in reversed(range(len(S_AB_omegaEQ_av))) if S_AB_omegaEQ_av[i] >= threshold), None)
                      
                                    omegaabsmax= max(abs(omegasEq[first_below]), abs(omegasEq[last_above]) )
                                    
                                    
                                    
                                    omegaminind= min(range(len(omegasEq)), key=lambda i: abs(omegasEq[i] + omegaabsmax))
                                    omegamaxind=min(range(len(omegasEq)), key=lambda i: abs(omegasEq[i] - omegaabsmax))
                                    
                                    omegasEq_threshold = omegasEq[omegaminind:omegamaxind]
                                    S_AB_omegaEQ_av_threshold = S_AB_omegaEQ_av[omegaminind:omegamaxind]
                                    S_AB_omegaEQ_std_threshold=S_AB_omegaEQ_std[omegaminind:omegamaxind]
                                    
                                    
                                       
                                    Sratlog_Eq18_threshold=np.log(S_AB_omegaEQ_av_threshold/S_AB_omegaEQ_av_threshold[::-1])
                                    
                                    Sratlog_Eq18_std_threshold= np.sqrt( (S_AB_omegaEQ_std_threshold/S_AB_omegaEQ_av_threshold)**2 + (S_AB_omegaEQ_std_threshold[::-1]/S_AB_omegaEQ_av_threshold[::-1])**2 )
                                    
                    
                                    plt.plot(omegasEq_threshold,S_AB_omegaEQ_av_threshold)
                                    plt.title('KMS EQ 18 s='+str(s0) +' beta='+str(beta))
                                    plt.xlabel('$\\omega$')
                                    plt.ylabel('$S_{AA}$')
                                    plt.savefig('FDT_plots//'+'Q'+str(nqubits)+'_'+Obs1_name+'_S_AB_EquationThr_E='+str(E0)+'S='+str(s0)+'m='+str(statem)+'_DeltaS='+str(DeltaS)+'.jpg',dpi=300)
                                    plt.show()
                                    
                                    
                                    
                                    plt.errorbar(omegasEq_threshold,S_AB_omegaEQ_av_threshold, yerr=S_AB_omegaEQ_std_threshold)
                                    plt.title('KMS EQ 18 s='+str(s0) +' beta='+str(beta))
                                    plt.xlabel('$\\omega$')
                                    plt.ylabel('$S_{AA}$')
                                    plt.savefig('FDT_plots//'+'Q'+str(nqubits)+'_'+Obs1_name+'_S_AB_EquationErrorsThr_E='+str(E0)+'S='+str(s0)+'m='+str(statem)+'_DeltaS='+str(DeltaS)+'.jpg',dpi=300)
                                    plt.show()
                                    
                                    
                                    beta_fitlin_Eq18, mu_fitlin_Eq18 = np.polyfit(omegasEq_threshold, Sratlog_Eq18_threshold, 1,rcond=1e-3)
                                    
                                    
                                    Sratlog_Eq18_threshold=interpolate_missing(Sratlog_Eq18_threshold)
                                    
                                    popt, pcov = curve_fit(linear_model, omegasEq_threshold, Sratlog_Eq18_threshold, sigma=Sratlog_Eq18_std_threshold, absolute_sigma=True)
                                    
                                    a_fit, b_fit = popt
                                    sigma_a = np.diag(pcov)[0]
                                    sigma_b =  np.diag(pcov)[1]
                
                
                                    
                                    plt.errorbar(omegasEq_threshold,np.log(S_AB_omegaEQ_av_threshold/S_AB_omegaEQ_av_threshold[::-1]), yerr=S_AB_omegaEQ_std_threshold)
                                    plt.plot(omegasEq_threshold,a_fit*omegasEq_threshold , label='$\\beta * \\omega$ estimated fit Eq18 ($\\beta=$'+str(round(a_fit,5))+' +/- '+str(round(sigma_a,5))+')')
                                    plt.title('KMS EQ 18 s='+str(s0) +' beta='+str(beta))
                                    plt.xlabel('$\\omega$')
                                    plt.ylabel('$log S_AB/S_BA$')
                                    plt.legend()
                                    plt.savefig('FDT_plots//'+'Q'+str(nqubits)+'_'+Obs1_name+'_S_AB_EquationRatio_E='+str(E0)+'S='+str(s0)+'m='+str(statem)+'_DeltaS='+str(DeltaS)+'.jpg',dpi=300)
                                    plt.show()
                                    
                                    
                                    with open('FDT//Heis_'+Obs1_name+'fitlinbeta_Q='+str(nqubits)+'eigindex='+str(eigenstate_index)+'_DeltaS='+str(DeltaS)+'_'+METHOD+'.pickle', 'wb') as f:
                                        pickle.dump([omegasEq_threshold,a_fit,E0],f)
                                        
                                    with open('FDT//Heis_'+Obs1_name+'fitlinbeta_Q='+str(nqubits)+'beta='+str(beta)+'s='+str(s0)+'_DeltaS='+str(DeltaS)+'_'+METHOD+'.pickle', 'wb') as f:
                                        pickle.dump([omegasEq_threshold,a_fit,E0],f)
                                        
                                    end_time = time.time()
                                    print('for S= '+str(s0))
                                    print(f"Execution time: {end_time - start_time:.6f} seconds")
        
                                    
                                    # Sratlog_Eq18_threshold=np.log(S_AB_omegaEQ_av_threshold/S_AB_omegaEQ_av_threshold[::-1])
                                    
                                    # beta_fitlin_Eq18_threshold, mu_fitlin_Eq18_threshold = np.polyfit(omegasEq_threshold, Sratlog_Eq18_threshold, 1,rcond=1e-3)
                                    
                                    # plt.plot(omegasEq_threshold,np.log(S_AB_omegaEQ_av_threshold/S_AB_omegaEQ_av_threshold[::-1]))
                                    # plt.plot(omegasEq_threshold,beta_fitlin_Eq18_threshold*omegasEq_threshold , label='$\\beta * \\omega$ estimated fit Eq18 ($\\beta=$'+str(round(beta_fitlin_Eq18_threshold,5))+')')
                                    # plt.title('KMS EQ 18')
                                    # plt.xlabel('$\\omega$')
                                    # plt.ylabel('$log ratio$')
                                    # plt.legend()
                                    # plt.savefig('FDT_plots//'+'Q'+str(nqubits)+'_'+Obs1_name+'_S_AB_EquationRatioThr_E='+str(E0)+'S='+str(s0)+'m='+str(statem)+'.jpg',dpi=300)
                                    # plt.show()
                                except:
                                    print('failed s='+str(s0))
                                    pass
                                
                            else:
                                print('out of DeltaS range')
                     
                              
                  
                else:
                    print('skip s=' +str(s0)+' no valid states')