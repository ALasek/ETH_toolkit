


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
    
    
def CorrSumTaskbyEav(eigenstate_vec_jjj,deltaOmega,eigenstate_ED,PsiEs,ObsBasisPrecalc,dataP,dataPl,indicesP,indicesPl,indptrP,indptrPl,shapeP,omegasEq,s0,statem,jjj,nqubits, logid, Q):
    

    
    # eigenstate_vec_jjj=Eavstate
    

    
    
    # Obs_basis_reconstructed = sp.csc_matrix((data_arr, indices_arr, indptr_arr), shape=shape)
    
    
    
    
    existing_shm4 = shared_memory.SharedMemory(name=dataP)
    dataP_arr = np.ndarray([dataPl,1], dtype=np.float32, buffer=existing_shm4.buf)
 
    dataP_arr=dataP_arr.ravel()
 
    existing_shm5 = shared_memory.SharedMemory(name=indicesP)
    indicesP_arr = np.ndarray([indicesPl,1], dtype=np.int32, buffer=existing_shm5.buf)
    
    indicesP_arr=indicesP_arr.ravel()
    
    existing_shm6 = shared_memory.SharedMemory(name=indptrP)
    indptrP_arr = np.ndarray([indptrPl,1], dtype=np.int32, buffer=existing_shm6.buf)
    
    indptrP_arr=indptrP_arr.ravel()
    
    
    # psisoutAllStack = sp.csc_matrix((dataP_arr, indicesP_arr, indptrP_arr), shape=shapeP)
    
    
    # del data_arr
    # del indices_arr
    # del indptr_arr
    
    # ObsBasisPrecalc=Obs_basis_reconstructed@eigenstate_vec_jjj
    
    # eigenstate_vec_jjj=

    
    
    # del Obs_basis_reconstructed
    
    
        
    for iii in range(len(omegasEq)):
        
        omega=omegasEq[iii]
        
    
      
        Eiii=0
        localsum=0
        for Eprime in PsiEs:
            if (abs(Eprime-(eigenstate_ED*nqubits)-omega) <= deltaOmega/2 ) :#and int(E_S2_m_unsorted[Eiii,1])==s0*(s0+1): #Filter for S=0 or other value?
                
                # psiprime=psisoutAllStack[:,Eiii].toarray()
                
                n_cols = shapeP[1]
                psiprime = np.zeros(n_cols, dtype=np.float32)
                
                row_start = indptrP_arr[Eiii]
                row_end = indptrP_arr[Eiii + 1]
                
                for i in range(row_start, row_end):
                    col = indicesP[i]
                    psiprime[col] = dataP[i]
                
        
                localsum=localsum+  abs(np.transpose(np.conjugate(psiprime))@ObsBasisPrecalc)**2
            Eiii=Eiii+1
        
     
        Q.put([jjj,localsum])
    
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
    
    processlimit=4
    
    varname = str(random.randint(1000, 9999))
    
    J=1
    
    hbar=1
    # stateS=3
    
    # stateMSdiff=0
    
    # time.sleep(60*60)
    
    nqubitsA=[12]
    # Es=[0.0,4.0, 7.3, 8.0, 11.0, 14.0]
    Es=[0.0]
    
    betas=[-0.2,0.0,0.2]
    # betas=[0.0]
    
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
    
    Obs1_name='ObsT00midJD'
    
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
        
        
        s0chooses=np.arange(1, nqubits//2 +1)
        
        if len(betas)>0:
            betaind=0
            Es=np.zeros(len(betas))
            for beta in betas:
                
                if beta==-0.2:
                    
                    if nqubits==12:
                        Es[betaind]=7.93657112
                    elif nqubits==14:
                        Es[betaind]=9.34386444
                    elif nqubits==16:
                        Es[betaind]=10.751157760000002
                    elif nqubits==18:
                        Es[betaind]=12.158451080000003
                elif beta==0.2:  
                    if nqubits==12:
                        Es[betaind]= -7.49429321
                    elif nqubits==14:
                        Es[betaind]=-8.77492905
                    elif nqubits==16:
                        Es[betaind]=-10.055564890000001
                    elif nqubits==18:
                        Es[betaind]=-11.336200730000002
                elif beta==0.0:
                    Es[betaind]=0.0 
                    
                betaind+=1
            
        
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
            
        
        if doHeff:
            x_tot=sp.csc_matrix(pauli_sum(x/2,nqubits))
            y_tot=sp.csc_matrix(pauli_sum(y/2,nqubits))
            z_tot=sp.csc_matrix(pauli_sum(z/2,nqubits))
                    
                    
                    
        
        
        for Ei, E0 in enumerate(Es):
            
            beta=betas[Ei]
                
            with open('FDT//Heis_'+Obs1_name+'_Q='+str(nqubits)+'f2_E_omegas_s='+str([2,2])+' E0='+str(E0)+'nu='+str(abs(0))+'.pickle', 'rb') as f:
                [f2_E_omega_ex,omegasf2_ex,j_ex,omega2_step_ex,omega_dvalf2] = pickle.load(f)
            
            
            omega_resolution=int((omegasf2_ex[-1] - omegasf2_ex[0])/omega2_step_ex) + 1
        
            
            maxDOS=[]
            
            for dos in densityOSall:
                plt.plot(dos[1],dos[0]/DOSwindow, linewidth=1.5, label=('$s_{\\alpha}= $'+' '+str(dos[2]))   )
                # maxDOS.append([max(dos[0]),dos[2]])
            plt.xlabel('Energy density')
            plt.ylabel('Density of states')
            plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
            plt.title('Density of states bands for ' + str(nqubits) + ' qubits')
            plt.tight_layout()
            # plt.savefig('images//'+'DOS_DOSbands_Q'+str(nqubits)+'.jpg',dpi=300)
            plt.show()
            
               
            for dos in densityOSall:
                plt.plot(dos[1],np.log(dos[0]/DOSwindow), linewidth=1.5, label=('$s_{\\alpha}= $'+' '+str(dos[2]))   )
                # maxDOS.append([max(dos[0]),dos[2]])
            plt.xlabel('Energy density')
            plt.ylabel('S_Th')
            plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
            plt.title('Thermodynamic entropy raw for ' + str(nqubits) + ' qubits')
            plt.tight_layout()
            plt.savefig('FDT_plots//'+'S_ThRaw_Q'+str(nqubits)+'.jpg',dpi=300)
            plt.show()
            
            for dos in densityOSall:
                try:
                    plt.plot(dos[1],smooth_plot(dos[1], np.log(dos[0]/DOSwindow), smoothingparam), linewidth=1.5, label=('$s_{\\alpha}= $'+' '+str(dos[2]))   )
                except:
                    print('skipping s='+str(dos[2]))
                # maxDOS.append([max(dos[0]),dos[2]])
            plt.xlabel('Energy density')
            plt.ylabel('S_Th  Smoothed')
            plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
            plt.title('Thermodynamic entropy  for ' + str(nqubits) + ' qubits')
            plt.tight_layout()
            plt.savefig('FDT_plots//'+'S_Th_Smooth_Q'+str(nqubits)+'.jpg',dpi=300)
            plt.show()
            
            
            
            
            
            for dos in densityOSall:
                
                try:
                    coeffs = np.polyfit(dos[1], smooth_plot(dos[1], np.log(dos[0]/DOSwindow), smoothingparam), deg=10)
                    y_fit = np.polyval(coeffs,dos[1])
                    
                    plt.plot(dos[1],y_fit, linewidth=1.5, label=('$s_{\\alpha}= $'+' '+str(dos[2]))   )
                    # maxDOS.append([max(dos[0]),dos[2]])
                except:
                    print('skipping s='+str(dos[2]))
                    
            plt.xlabel('Energy density')
            plt.ylabel('S_Th  Smoothed fit')
            plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
            plt.title('Thermodynamic entropy fit for ' + str(nqubits) + ' qubits')
            plt.tight_layout()
            plt.savefig('FDT_plots//'+'S_Th_Fit_Q'+str(nqubits)+'.jpg',dpi=300)
            plt.show()
            
            
        
            
            
            for dos in densityOSall:
                
                try:
                    coeffs = np.polyfit(nqubits*dos[1], smooth_plot(nqubits*dos[1], np.log(dos[0]/DOSwindow), smoothingparam), deg=10)
                    y_fit = np.polyval(coeffs,nqubits*dos[1])
                    
                    deriv_coeffs = np.polyder(coeffs)
                    dy_dx = np.polyval(deriv_coeffs, nqubits*dos[1])
                    
                    plt.plot(nqubits*dos[1],dy_dx, linewidth=1.5, label=('$s_{\\alpha}= $'+' '+str(dos[2]))   )
                    plt.xlabel('Energy')
                    plt.ylabel('$\\beta$')
                    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
                    plt.title('$\\beta$ for ' + str(nqubits) + ' qubits')
                    plt.tight_layout()
                    plt.savefig('FDT_plots//'+'beta_Q'+str(nqubits)+'S='+str(dos[2])+'.jpg',dpi=300)
                    plt.show()
                except:
                    print('skipping s='+str(dos[2]))
                    # maxDOS.append([max(dos[0]),dos[2]])
           
            
            DOS_total=np.zeros(len(enrgy_val_i))
             
            densityOS(enrgy_val_i, DOS_total, DOSwindow)
            
            plt.plot(enrgy_val_i,DOS_total )
            plt.xlabel('Energy')
            plt.ylabel('DOS')
            # plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
            plt.title('DOS for ' + str(nqubits) + ' qubits')
            plt.tight_layout()
            plt.savefig('FDT_plots//'+'DOS_Total'+str(nqubits)+'.jpg',dpi=300)
            plt.show()
        
            
            # coeffs = np.polyfit(x, y, deg=2)
            # y_fit = np.polyval(coeffs, x)
            
            
     
            
            validS=[]
            
            
         
            dosEs=[]
            for dos in densityOSall:
                dosEs.append(dos[1])
            
            dosEs=np.concatenate(dosEs)
            dosEs=np.sort(dosEs)
            
            dosSth=np.zeros([len(dosEs),len(densityOSall)])
            
            
            betasX=np.zeros([len(dosEs),len(densityOSall)])
            
            
            for dos in densityOSall:
                try:
                    ysmooth=smooth_plot(nqubits*dos[1], np.log(dos[0]/DOSwindow), smoothingparam)
                    maxDOS.append([max(dos[0]),dos[2]])
                    
                    coeffs = np.polyfit(nqubits*dos[1], ysmooth, deg=10)
                    y_fit = np.polyval(coeffs,nqubits*dos[1])
                    
                    deriv_coeffs = np.polyder(coeffs)
                    dy_dx = np.polyval(deriv_coeffs, nqubits*dos[1])
                    
                    
                    indE=0
                    for E in dosEs:
                        index = np.abs(dos[1] - E).argmin()
                        deltaE=abs(E-dos[1][index])
                        if deltaE<0.1:
                            dosSth[indE][dos[2]]=ysmooth[index]
                            betasX[indE][dos[2]]=dy_dx[index]
                        else:
                            dosSth[indE][dos[2]]=-1
                            betasX[indE][dos[2]]=-10
                        indE+=1
                    
                    
        
                    
                    
                    validS.append(dos[2])
                except:
                    print('skipping s='+str(dos[2]))
                
                
            maxSbyE=np.zeros([len(dosEs),1])
            
            for Eind in range(len(dosEs)):
                maxSbyE[Eind]= np.argmax(dosSth[Eind,:])
            
            dosSthMAX=np.zeros([len(dosEs),2])
            betaOfMAX=np.zeros([len(dosEs),1])
            
            for vE in range(len(dosEs)):
               
                # maxSbyE
                # for vS in range(len(densityOSall)):
                #     Svals.append(dosSth[vE,vS])
                   
                
                # Svals=np.array(Svals)
                # index = (Svals).argmax()
                index=int(maxSbyE[vE])
                # maxS=Svals[index]
                maxS=index
                
                dosSthMAX[vE,0]=maxS
                dosSthMAX[vE,1]=index
                
                betaOfMAX[vE]=betasX[vE][index]
        
        
        
            indexE=np.abs(dosEs - E0/nqubits).argmin()
            
            Eactual=dosEs[indexE]
            s0=dosSthMAX[indexE,1]
            
            
            for s0choose in s0chooses:
                
                EaveragingStates=[]
                EaveragingStates_inds=[]
            
                if s0choose>-1:
                    s0=s0choose
                
                betaX=betaOfMAX[indexE]
            
                maxEnergy=max(E_S2_m[:,0])
            
                index = np.abs(enrgy_val_i/nqubits - Eactual).argmin()
                
                index_low=  np.abs((enrgy_val_i)/nqubits - (Eactual-ErangeAveraging/2)).argmin()
                
                index_hi=  np.abs((enrgy_val_i)/nqubits - (Eactual+ErangeAveraging/2)).argmin()
                
                beststate=[]
                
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
                
                
                if not len(valid_states)==0:
                    
                
                
                    for iii in range(len(valid_states)):
                        if abs(valid_states[iii][0]/nqubits - Eactual )<Edeltamin:
                            eigenstate_ED=valid_states[iii][0]/nqubits
                            eigenstate_index=valid_states_inds[iii]
                            
                            eigenstate_state=valid_states[iii]
                            
                            Edeltamin= abs(valid_states[iii][0]/nqubits - Eactual )
                    
                    S_AB=np.zeros([omega_resolution,1])
                    S_AB=np.zeros([omega_resolution,1])
                    
                
                
                    for dos in densityOSall:
                        
                        if abs(dos[2]-s0)<=2:
                            try:
                                coeffs = np.polyfit(nqubits*dos[1], smooth_plot(dos[1], np.log(dos[0]/DOSwindow), smoothingparam), deg=10)
                                y_fit = np.polyval(coeffs,dos[1])
                                
                                deriv_coeffs = np.polyder(coeffs)
                                dy_dx = np.polyval(deriv_coeffs, nqubits*dos[1])
                                
                                plt.plot(nqubits*dos[1],dy_dx, linewidth=1.5, label=('$s_{\\alpha}= $'+' '+str(dos[2]))   )
                            except:
                                print('skipping s='+str(dos[2]))
                                # maxDOS.append([max(dos[0]),dos[2]])
                    plt.xlabel('Energy')
                    plt.ylabel('$\\beta$')
                    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
                    plt.title('Thermodynamic entropy gradient ($\\beta$) combined for ' + str(nqubits) + ' qubits')
                    plt.tight_layout()
                    plt.savefig('FDT_plots//'+'beta_Q'+str(nqubits)+'.jpg',dpi=300)
                    plt.show()
                   
                    #Do time correlation
                    
                    
                    
                    if timeSAB or findBeta:
                        
                        if doHeff:
                            Heff=sp.csr_matrix((dim,dim),dtype=np.complex64)
                            #Heff=np.zeros((dim,dim), dtype=np.complex64)
                        
                                
                                    
                            for ii in range(nqubits-2):
                                if ii==3:
                                    Jmod=1+random_frac
                                else:
                                    Jmod=1
                                    
                                
                        
                                
                                # Heff=Heff  +((3+rnd.random())/4)*Jmod*J *( Delta*(pauli_kron_sp(z,nqubits,[ii,ii+1]))  + (pauli_kron_sp(x,nqubits,[ii,ii+1]))  + (pauli_kron_sp(y,nqubits,[ii,ii+1])))  +((3+rnd.random())/4)*Jmod*(J) *((Delta*pauli_kron_sp(z,nqubits,[ii,ii+2]))  + (pauli_kron_sp(x,nqubits,[ii,ii+2]))  + (pauli_kron_sp(y,nqubits,[ii,ii+2])))  
                                Heff=Heff  +(1)*Jmod*J *( Delta*(pauli_kron_sp(z,nqubits,[ii,ii+1]))  + (pauli_kron_sp(x,nqubits,[ii,ii+1]))  + (pauli_kron_sp(y,nqubits,[ii,ii+1])))  +(0.5)*Jmod*(J) *((Delta*pauli_kron_sp(z,nqubits,[ii,ii+2]))  + (pauli_kron_sp(x,nqubits,[ii,ii+2]))  + (pauli_kron_sp(y,nqubits,[ii,ii+2])))  
                                      
                            
                                
                            # add the last pair
                            Heff=Heff  +(1)*J *( Delta*(pauli_kron_sp(z,nqubits,[nqubits-2,nqubits-1]))  + (pauli_kron_sp(x,nqubits,[nqubits-2,nqubits-1]))  + (pauli_kron_sp(y,nqubits,[nqubits-2,nqubits-1])))
                                
                    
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
                            
                            
                            validS=(np.arange(0,nqubits//2+0.01,1))
                            
                            validS=validS.astype(int)
                            
                            psisoutAll=[]
                            psisoutAllLens=[0]
                            
                            
                            EindsAll=[]
                            
                            for vS in validS:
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
                        
                            Obs_basis_data = Obs_basis.data
                            Obs_basis_indices = Obs_basis.indices
                            Obs_basis_indptr = Obs_basis.indptr
                            Obs_basis_shape = Obs_basis.shape
                            
                            # del Obs_basis
                            
                            psisoutAllStack_data = psisoutAllStack.data
                            psisoutAllStack_indices = psisoutAllStack.indices
                            psisoutAllStack_indptr = psisoutAllStack.indptr
                            psisoutAllStack_shape = psisoutAllStack.shape
                            
                            # del psisoutAllStack
                        
                            if 'shm1' not in locals():
                                shm1= shared_memory.SharedMemory(create=True, size=Obs_basis_data.nbytes, name='Obs_basis_data_SHARED')
                                Obs_basis_data_SHARED = np.ndarray(len(Obs_basis_data), dtype=np.float32, buffer=shm1.buf)
                                Obs_basis_data_SHARED[:] = Obs_basis_data[:]  # Copy the original data into shared memory
                            else:
                                shm1.close()
                                shm1.unlink()
                                time.sleep(15)
                                shm1= shared_memory.SharedMemory(create=True, size=Obs_basis_data.nbytes, name='Obs_basis_data_SHARED')
                                Obs_basis_data_SHARED = np.ndarray(len(Obs_basis_data), dtype=np.float32, buffer=shm1.buf)
                                Obs_basis_data_SHARED[:] = Obs_basis_data[:]  # Copy the original data into shared memory
                            
                            
                            if 'shm2' not in locals():
                                shm2= shared_memory.SharedMemory(create=True, size=Obs_basis_indices.nbytes, name='Obs_basis_indices_SHARED')
                                Obs_basis_indices_SHARED = np.ndarray(len(Obs_basis_indices), dtype=np.int32, buffer=shm2.buf)
                                Obs_basis_indices_SHARED[:] = Obs_basis_indices[:]  # Copy the original data into shared memory
                            else:
                                shm2.close()
                                shm2.unlink()
                                time.sleep(15)
                                shm2= shared_memory.SharedMemory(create=True, size=Obs_basis_indices.nbytes, name='Obs_basis_indices_SHARED')
                                Obs_basis_indices_SHARED = np.ndarray(len(Obs_basis_indices), dtype=np.int32, buffer=shm2.buf)
                                Obs_basis_indices_SHARED[:] = Obs_basis_indices[:]  # Copy the original data into shared memory
                                
                            
                            if 'shm3' not in locals():
                                shm3= shared_memory.SharedMemory(create=True, size=Obs_basis_indptr.nbytes, name='Obs_basis_indptr_SHARED')
                                Obs_basis_indptr_SHARED = np.ndarray(len(Obs_basis_indptr), dtype=np.int32, buffer=shm3.buf)
                                Obs_basis_indptr_SHARED[:] = Obs_basis_indptr[:]  # Copy the original data into shared memory
                            else:
                                shm3.close()
                                shm3.unlink()
                                time.sleep(15)
                                shm3= shared_memory.SharedMemory(create=True, size=Obs_basis_indptr.nbytes, name='Obs_basis_indptr_SHARED')
                                Obs_basis_indptr_SHARED = np.ndarray(len(Obs_basis_indptr), dtype=np.int32, buffer=shm3.buf)
                                Obs_basis_indptr_SHARED[:] = Obs_basis_indptr[:]  # Copy the original data into shared memory
                            
                            
                            if 'shm4' not in locals():
                                shm4= shared_memory.SharedMemory(create=True, size=psisoutAllStack_data.nbytes, name='psisoutAllStack_data_SHARED')
                                psisoutAllStack_data_SHARED = np.ndarray(len(psisoutAllStack_data), dtype=np.float32, buffer=shm4.buf)
                                psisoutAllStack_data_SHARED[:] = psisoutAllStack_data[:]  # Copy the original data into shared memory
                            else:
                                shm4.close()
                                shm4.unlink()
                                time.sleep(15)
                                shm4= shared_memory.SharedMemory(create=True, size=psisoutAllStack_data.nbytes, name='psisoutAllStack_data_SHARED')
                                psisoutAllStack_data_SHARED = np.ndarray(len(psisoutAllStack_data), dtype=np.float32, buffer=shm4.buf)
                                psisoutAllStack_data_SHARED[:] = psisoutAllStack_data[:]  # Copy the original data into shared memory
                            
                            
                            if 'shm5' not in locals():
                                shm5= shared_memory.SharedMemory(create=True, size=psisoutAllStack_indices.nbytes, name='psisoutAllStack_indices_SHARED')
                                psisoutAllStack_indices_SHARED = np.ndarray(len(psisoutAllStack_indices), dtype=np.int32, buffer=shm5.buf)
                                psisoutAllStack_indices_SHARED[:] = psisoutAllStack_indices[:]  # Copy the original data into shared memory
                            else:
                                shm5.close()
                                shm5.unlink()
                                time.sleep(15)
                                shm5= shared_memory.SharedMemory(create=True, size=psisoutAllStack_indices.nbytes, name='psisoutAllStack_indices_SHARED')
                                psisoutAllStack_indices_SHARED = np.ndarray(len(psisoutAllStack_indices), dtype=np.int32, buffer=shm5.buf)
                                psisoutAllStack_indices_SHARED[:] = psisoutAllStack_indices[:]  # Copy the original data into shared memory
                                
                            
                            if 'shm6' not in locals():
                                shm6= shared_memory.SharedMemory(create=True, size=psisoutAllStack_indptr.nbytes, name='psisoutAllStack_indptr_SHARED')
                                psisoutAllStack_indptr_SHARED = np.ndarray(len(psisoutAllStack_indptr), dtype=np.int32, buffer=shm6.buf)
                                psisoutAllStack_indptr_SHARED[:] = psisoutAllStack_indptr[:]  # Copy the original data into shared memory
                            else:
                                shm6.close()
                                shm6.unlink()
                                time.sleep(15)
                                shm6= shared_memory.SharedMemory(create=True, size=psisoutAllStack_indptr.nbytes, name='psisoutAllStack_indptr_SHARED')
                                psisoutAllStack_indptr_SHARED = np.ndarray(len(psisoutAllStack_indptr), dtype=np.int32, buffer=shm6.buf)
                                psisoutAllStack_indptr_SHARED[:] = psisoutAllStack_indptr[:]  # Copy the original data into shared memory
                            
                            
                            # eigenstate_vec_jjj=psisoutAllStack[]
                            # eigenstate_vec_jjj
                            
                            # eigenstate_vec_jjj=psisout[:,indunsort[0]-blockcounts[indexblock]].toarray()
                            
                            # eigenstate_vec_jjj=psisout[:,3].toarray()
                            
                            # eigenstate_vec_jjj=eigenstate_vec_jjj.reshape([dim])
                            
                            # ObsBasisPrecalc=eigenstate_vec_jjj
                            
                            # for i in range(Obs_basis_shape[0]):
                            #     acc = 0.0
                            #     for j in range(Obs_basis_indices_SHARED[i], Obs_basis_indices_SHARED[i+1]):
                            #         acc += Obs_basis_data_SHARED[j] * eigenstate_vec_jjj[Obs_basis_indices_SHARED[j]]
                            #     ObsBasisPrecalc[i] = acc
                            
                            # existing_shm1 = shared_memory.SharedMemory(name='Obs_basis_data_SHARED')
                            # data_arr = np.ndarray([len(Obs_basis_data_SHARED),1], dtype=np.float32, buffer=existing_shm1.buf)
                         
                            # data_arr=data_arr.ravel()
                         
                            # existing_shm2 = shared_memory.SharedMemory(name='Obs_basis_indices_SHARED')
                            # indices_arr = np.ndarray([len(Obs_basis_indices_SHARED),1], dtype=np.int32, buffer=existing_shm2.buf)
                            
                            # indices_arr=indices_arr.ravel()
                            
                            # existing_shm3 = shared_memory.SharedMemory(name='Obs_basis_indptr_SHARED')
                            # indptr_arr = np.ndarray([len(Obs_basis_indptr_SHARED),1], dtype=np.int32, buffer=existing_shm3.buf)
                            
                            # indptr_arr=indptr_arr.ravel()
                            
                            print('here')
                            
                            with multiprocessing.Manager() as manager:
                                Q=[]
                                
                                running_processes=0
                                processes = []
            
                                
                                for iii in range(len(EaveragingStates)):
                                    
                                    Eavstate=EaveragingStates[iii]
                                    
                                    
                                    # print('doing Estate= '+str(jjj))
                                    
                                    writeLog('doing Estate= '+str(iii),nqubits,logid)
                                    
                                    indunsort=np.where(Esort_sort==EaveragingStates_inds[iii])[0]
                                    
                                    indexblock=-1
                                    
                                    for si  in range(0,s0+1):
                                        if si != s0:
                                            indexblock=indexblock+(2*si+1) 
                                        else:
                                            indexblock=indexblock+ (2*si+1 -(s0)+statem)
                                    
                                    eigenstate_vec_jjj=psisout[:,indunsort[0]-blockcounts[indexblock]].toarray()
                                    
                                    eigenstate_vec_jjj=eigenstate_vec_jjj.reshape([dim])
                                    
                                  
                                    if running_processes<=processlimit and iii<len(EaveragingStates):
                                        
                                        print('starting process '+str(iii))
                                        Q.append(manager.Queue())
                    
                
                                        # ChunktaskByOmegas(iii,j,'EsX1_SHARED','EsY1_SHARED', 'M1_SHARED','EsX2_SHARED','EsY2_SHARED', 'M2_SHARED',len(Obs_offdiag_filterM_EsX1), Ef2,dvalf2,0.5, densityOSall,DOSwindow,  result_queues[-1])
                                        # ChunktaskByOmegas(iii,j,'EsX1_SHARED','EsY1_SHARED', 'M1_SHARED','EsX2_SHARED','EsY2_SHARED', 'M2_SHARED',len(Obs_offdiag_filterM_EsX1), Ef2,dvalf2,omegaEf2, densityOSall,DOSwindow,  result_queues[-1])
                                        # eigenstate_vec_jjj,deltaOmega,eigenstate_ED,PsiEs,data,datal,indices,indicesl,indptr,indptrl,dataP,dataPl,indicesP,indicesPl,indptrP,indptrPl,shape,shapeP,omegasEq,s0,statem,jjj,nqubits, logid, Q psisoutAllStack_data_SHARED
                                        process = multiprocessing.Process(target=CorrSumTaskbyEav, args=(eigenstate_vec_jjj,deltaOmega,eigenstate_ED,PsiEs,'Obs_basis_data_SHARED',len(Obs_basis_data_SHARED),'Obs_basis_indices_SHARED',len(Obs_basis_indices_SHARED),'Obs_basis_indptr_SHARED',len(Obs_basis_indptr_SHARED),'psisoutAllStack_data_SHARED',len(psisoutAllStack_data_SHARED),'psisoutAllStack_indices_SHARED',len(psisoutAllStack_indices_SHARED),'psisoutAllStack_indptr_SHARED',len(psisoutAllStack_indptr_SHARED),Obs_basis_shape,psisoutAllStack_shape,omegasEq,s0,statem,iii,nqubits, logid, Q[-1])) 
                                        process.daemon=True
                                        process.start()
                                        processes.append(process)
                                        
                                        running_processes+=1
                                
                                    elif running_processes>=processlimit and iii<len(EaveragingStates):
                                        print('else continue')
                                        processcount=0
                                        while processcount<running_processes:
                                            if processes[processcount].exitcode==0 or processes[processcount].exitcode==1:
                                                process.join()
                                                processcount=processcount+1
                                                print('MT 1 process joined')
                                            else:
                                                time.sleep(1)
            
                                        
                                        running_processes=0
                    
                                        print('MT 1 all process joined')
                                            # print(A)
                                        # print("sdsaa")
                                        for result_queue in Q:
                                            while result_queue.qsize()>0:
                                                Qo=result_queue.get()
                                                S_AB_omegaEQ[:,Qo[0]]=S_AB_omegaEQ[:,Qo[0]]+Qo[1]
                                               
                                      
                                        print('MT 1 result read')
                                
                                        processes=[]
                                        result_queues=[]
                                        running_processes=0
                                        
                                        
                                        print('starting process '+str(iii))
                                        result_queues.append(manager.Queue())
                    
             
                          
                         
                                        process = multiprocessing.Process(target=CorrSumTaskbyEav, args=(eigenstate_vec_jjj,deltaOmega,eigenstate_ED,PsiEs,'Obs_basis_data_SHARED',len(Obs_basis_data_SHARED),'Obs_basis_indices_SHARED',len(Obs_basis_indices_SHARED),'Obs_basis_indptr_SHARED',len(Obs_basis_indptr_SHARED),'psisoutAllStack_data_SHARED',len(psisoutAllStack_data_SHARED),'psisoutAllStack_indices_SHARED',len(psisoutAllStack_indices_SHARED),'psisoutAllStack_indptr_SHARED',len(psisoutAllStack_indptr_SHARED),Obs_basis_shape,psisoutAllStack_shape,omegasEq,s0,statem,iii,nqubits, logid, Q[-1])) 
                                        process.daemon=True
                                        process.start()
                                        processes.append(process)
                                        
                                        running_processes+=1
            
                                    else:
                                        print('else final')
                                        processcount=0
                                        while processcount<running_processes:
                                            if processes[processcount].exitcode==0 or processes[processcount].exitcode==1:
                                                process.join()
                                                processcount=processcount+1
                                                print('MT 1 process joined')
                                            else:
                                                time.sleep(1)
            
                                        running_processes=0
                    
                                        print('MT 1 all process joined')
                                            # print(A)
                                        # print("sdsaa")
                                        for result_queue in Q:
                                            while result_queue.qsize()>0:
                                                Qo=result_queue.get()
                                                S_AB_omegaEQ[:,Qo[0]]=S_AB_omegaEQ[:,Qo[0]]+Qo[1]
    
                                      
                                        print('MT 1 result read')
                                
                                        processes=[]
                                        result_queues=[]
                                        running_processes=0
                                    
                                print('MT 1 final result read')
                                for process in processes:
                                    process.join()
                                for result_queue in Q:
                                    while result_queue.qsize()>0:
                                        Qo=result_queue.get()
                                        S_AB_omegaEQ[:,Qo[0]]=S_AB_omegaEQ[:,Qo[0]]+Qo[1]
                        
                            

                                
                                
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
                                
                                with open('FDT//Heis_'+Obs1_name+'SABEQraw_Q='+str(nqubits)+'eigindex='+str(eigenstate_index)+'.pickle', 'wb') as f:
                                    pickle.dump([omegasEq,S_AB_omegaEQ,E0],f)
                                    
                                with open('FDT//Heis_'+Obs1_name+'SABEQraw_Q='+str(nqubits)+'beta='+str(beta)+'s='+str(s0)+'.pickle', 'wb') as f:
                                    pickle.dump([omegasEq,S_AB_omegaEQ,E0],f)
                                
                                # Sratlog_Eq18=np.log(S_AB_omegaEQ_av/S_AB_omegaEQ_av[::-1])
                                
                                # Sratlog_Eq18_std= np.sqrt( (S_AB_omegaEQ_std/S_AB_omegaEQ_av)**2 + (S_AB_omegaEQ_std[::-1]/S_AB_omegaEQ_av[::-1])**2 )
                                
            
                                
                                plt.plot(omegasEq,S_AB_omegaEQ_av)
                                plt.title('KMS EQ 18 s='+str(s0) +' beta='+str(beta))
                                plt.xlabel('$\\omega$')
                                plt.ylabel('$S_{AA}$')
                                plt.savefig('FDT_plots//'+'Q'+str(nqubits)+'_'+Obs1_name+'_S_AB_Equation_E='+str(E0)+'S='+str(s0)+'m='+str(statem)+'.jpg',dpi=300)
                                plt.show()
                                
                                
                                
                                plt.errorbar(omegasEq,S_AB_omegaEQ_av, yerr=S_AB_omegaEQ_std)
                                plt.title('KMS EQ 18 s='+str(s0) +' beta='+str(beta))
                                plt.xlabel('$\\omega$')
                                plt.ylabel('$S_{AA}$')
                                plt.savefig('FDT_plots//'+'Q'+str(nqubits)+'_'+Obs1_name+'_S_AB_EquationErrors_E='+str(E0)+'S='+str(s0)+'m='+str(statem)+'.jpg',dpi=300)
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
                                plt.savefig('FDT_plots//'+'Q'+str(nqubits)+'_'+Obs1_name+'_S_AB_EquationThr_E='+str(E0)+'S='+str(s0)+'m='+str(statem)+'.jpg',dpi=300)
                                plt.show()
                                
                                
                                
                                plt.errorbar(omegasEq_threshold,S_AB_omegaEQ_av_threshold, yerr=S_AB_omegaEQ_std_threshold)
                                plt.title('KMS EQ 18 s='+str(s0) +' beta='+str(beta))
                                plt.xlabel('$\\omega$')
                                plt.ylabel('$S_{AA}$')
                                plt.savefig('FDT_plots//'+'Q'+str(nqubits)+'_'+Obs1_name+'_S_AB_EquationErrorsThr_E='+str(E0)+'S='+str(s0)+'m='+str(statem)+'.jpg',dpi=300)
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
                                plt.savefig('FDT_plots//'+'Q'+str(nqubits)+'_'+Obs1_name+'_S_AB_EquationRatio_E='+str(E0)+'S='+str(s0)+'m='+str(statem)+'.jpg',dpi=300)
                                plt.show()
                                
                                
                                with open('FDT//Heis_'+Obs1_name+'fitlinbeta_Q='+str(nqubits)+'eigindex='+str(eigenstate_index)+'.pickle', 'wb') as f:
                                    pickle.dump([omegasEq_threshold,a_fit,E0],f)
                                    
                                with open('FDT//Heis_'+Obs1_name+'fitlinbeta_Q='+str(nqubits)+'beta='+str(beta)+'s='+str(s0)+'.pickle', 'wb') as f:
                                    pickle.dump([omegasEq_threshold,a_fit,E0],f)
                                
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
                                
                        if findBeta and doHeff:
                            
                            if not os.path.exists('FDT//Heis_'+Obs1_name+'ws_Q='+str(nqubits)+'eigindex='+str(eigenstate_index)+'.pickle') or False:
                              
                                psi_initial=eigenstate_vec
                                 
                                Etot=(np.transpose(np.conjugate(psi_initial))@Heff@psi_initial) #np.real(np.trace(Htot@rho_tot))
                                Sx_tot=(np.transpose(np.conjugate(psi_initial))@x_tot@psi_initial) #np.real(np.trace(x_tot@rho_tot))
                                Sy_tot=(np.transpose(np.conjugate(psi_initial))@y_tot@psi_initial) #np.real(np.trace(y_tot@rho_tot))
                                Sz_tot=(np.transpose(np.conjugate(psi_initial))@z_tot@psi_initial) #np.real(np.trace(z_tot@rho_tot))
                                
                    
                                if statem==0:
                                    w = scipy.optimize.fmin_slsqp(F_C, np.array([-0.0001]))
                                else:
                                    w = scipy.optimize.fmin_slsqp(F_GC, np.array([-0.0001,0]))
                                
                                
                                with open('FDT//Heis_'+Obs1_name+'ws_Q='+str(nqubits)+'eigindex='+str(eigenstate_index)+'.pickle', 'wb') as f:
                                    pickle.dump([w,statem],f)
                    
                            else:
                                with open('FDT//Heis_'+Obs1_name+'ws_Q='+str(nqubits)+'eigindex='+str(eigenstate_index)+'.pickle', 'rb') as f:
                                    [w,statemread] = pickle.load(f)
                        else:
                            w=[0]
                       
                              
                    if not skipCorr:
                       
                    
                    
                        k_ind=0
                        
                        for ks in range(-k,k+1):
                            
                            failCG=False
                            try:
                                CGtest=abs(clebsch(s0+ks,k,s0,statem+q,-q,statem)*clebsch(s0,k,s0+ks,statem,q,q+statem))
                            except:
                                failCG=True
                            
                            if not failCG:
                                if abs(clebsch(s0+ks,k,s0,statem+q,-q,statem)*clebsch(s0,k,s0+ks,statem,q,q+statem))>0:
                            
                                    if abs(ks)>0:
                                        
                                        Sav=s0+ks/2
                                        
                                        j1=int(np.floor(Sav))
                                        j2=int(np.ceil(Sav))
                                        
                                        with open('FDT//Heis_'+Obs1_name+'_Q='+str(nqubits)+'f2_E_omegas_s='+str([j1,j2])+' E0='+str(E0)+'nu='+str(abs(ks))+'.pickle', 'rb') as f:
                                            [f2_E_omega_plus,omegasf2_plus,j_plus,omega2_step_plus,omega_dvalf2_plus] = pickle.load(f)
                                            f2_E_omega_plus=fill_zeros_linear(f2_E_omega_plus)
                                            f2_E_omega_plus= ffunctrescale(f2_E_omega_plus,Sav)
                                        
                                        with open('FDT//Heis_'+Obs1_name+'_Q='+str(nqubits)+'f2_E_omegas_s='+str([j2,j1])+' E0='+str(E0)+'nu='+str(-abs(ks))+'.pickle', 'rb') as f:
                                            [f2_E_omega_minus,omegasf2_minus,j_minus,omega2_step_minus,omega_dvalf2_minus] = pickle.load(f)
                                            f2_E_omega_minus=fill_zeros_linear(f2_E_omega_minus)
                                            f2_E_omega_minus= ffunctrescale(f2_E_omega_minus,Sav)
                                            
                                            f2_E_omega_minus=f2_E_omega_minus[::-1]
                                                
                                            #invert f2 in omega here?
                                        
                                        FDTomegas=omegasf2_plus
                                    else:
                                        Sav=s0
                                        print('loading k=0 nonzero CG coeffs')
                                        with open('FDT//Heis_'+Obs1_name+'_Q='+str(nqubits)+'f2_E_omegas_s='+str([s0,s0])+' E0='+str(E0)+'nu='+str(ks)+'.pickle', 'rb') as f:
                                            [f2_E_omega_zero,omegasf2_zero,j_zero,omega2_step_zero,omega_dvalf2_zero] = pickle.load(f)
                                        FDTomegas=omegasf2_zero
                                        f2_E_omega_zero=fill_zeros_linear(f2_E_omega_zero)
                                        f2_E_omega_zero= ffunctrescale(f2_E_omega_zero,Sav)
                                        
                                    omega_ind=0
                                        
                                    for omega in FDTomegas:
                                        
                                        d1=densityOSall[int(s0+ks)]
                                        countsDOS1=d1[0]
                                        XDOS1=d1[1]
                                        [DOSval1, DOSind1]=find_nearest(XDOS1, E0+hbar*omega)
                                        DOS_f21=np.log(countsDOS1[DOSind1]/DOSwindow)
                                        
                                        
                                        if np.ceil(s0+ks/2)==np.floor(s0+ks/2):
                                            
                                        
                                            d2=densityOSall[int(s0+ks/2)]
                                            countsDOS2=d2[0]
                                            XDOS2=d2[1]
                                            [DOSval2, DOSind2]=find_nearest(XDOS2, E0+hbar*omega/2)
                                            DOS_f22=np.log(countsDOS2[DOSind2]/DOSwindow)
                                            
                                        else:
                                            slow=int(np.floor(s0+ks/2))
                                            shigh=int(np.ceil(s0+ks/2))
                                            
                                            doslow=densityOSall[int(s0-ks/2)]
                                            coeffslow = np.polyfit(doslow[1], smooth_plot(doslow[1], np.log(doslow[0]/DOSwindow), smoothingparam), deg=10)
                                            y_fitlow = np.polyval(coeffslow,doslow[1])
                                            # plt.plot(doslow[1],y_fitlow, linewidth=1.5, label=('$s_{\\alpha}= $'+' '+str(doslow[2]))   )
                                            
                                            doshigh=densityOSall[int(s0+ks/2)]
                                            coeffshigh= np.polyfit(doshigh[1], smooth_plot(doshigh[1], np.log(doshigh[0]/DOSwindow), smoothingparam), deg=10)
                                            y_fithigh = np.polyval(coeffshigh,doshigh[1])
                                            # plt.plot(doshigh[1],y_fithigh, linewidth=1.5, label=('$s_{\\alpha}= $'+' '+str(doshigh[2]))   )
                                            
                                            
                                            Erange=np.linspace(E0-0.5,E0+0.5,100) #arange problem? 1 element
                                            y_fitErange = np.polyval((coeffshigh+coeffslow)/2,Erange)
                                            
                                            [DOSval2, DOSind2]=find_nearest(y_fitErange, E0+hbar*omega/2)
                                            DOS_f22=y_fitErange[DOSind2]
                                        
                                        # S_AB[omega_ind]=S_AB[omega_ind] + 2*np.pi*((np.exp(DOS_f21))/(2*(s0+ks)+1)*clebsch(s0+ks,k,s0,statem+q,-q,statem)*clebsch(s0,k,s0+ks,statem,q,q+statem)*np.exp(-DOS_f22) *(np.sqrt(f2_E_omega_plus[omega_ind])) *(np.sqrt(f2_E_omega_minus[omega_ind])))
                                        if ks==0:
                                            S_AB[omega_ind]=S_AB[omega_ind] + (s0+ks+1)*np.exp(-DOS_f21)*clebsch(s0+ks,k,s0,statem+q,-q,statem)*clebsch(s0,k,s0+ks,statem,q,q+statem)*np.exp(-DOS_f22) *(f2_E_omega_zero[omega_ind]) *(f2_E_omega_zero[omega_ind])
                                        else:
                                            S_AB[omega_ind]=S_AB[omega_ind] + (s0+ks+1)*np.exp(-DOS_f21)*clebsch(s0+ks,k,s0,statem+q,-q,statem)*clebsch(s0,k,s0+ks,statem,q,q+statem)*np.exp(-DOS_f22) *(f2_E_omega_plus[omega_ind]) *(f2_E_omega_minus[omega_ind])
                                        
                                        omega_ind+=1
                                    
                            k_ind+=1
                            
                            
                        # S_AB=S_AB.ravel()
                        
                        # S_BA=S_AB[::-1]
                        
                        S_AB=S_AB*2*np.pi/deltaOmegaFfunction
                        
                        S_BA=S_AB[::-1]
                        
                        plt.plot(FDTomegas,abs(S_AB), label='$S_{AA}(\\omega)$')
                        plt.plot(FDTomegas,abs(S_BA), label='$S_{AA}(-\\omega)$')
                        plt.xlabel('$\\omega$')
                        plt.ylabel('$S_{AA}$')
                        plt.legend()
                        plt.savefig('FDT_plots//'+'Q'+str(nqubits)+'_'+Obs1_name+'_S_AB_E='+str(E0)+'S='+str(s0)+'m='+str(statem)+'.jpg',dpi=300)
                        plt.show()
                        
                        
                        
                    
                        
                        Sratlog=np.log(S_AB/S_BA)
                        
                        
                        Sratlog_cured = Sratlog[np.where(np.isfinite(Sratlog))[0]]
                        FDTomegas_cured=FDTomegas[np.where(np.isfinite(Sratlog))[0]]
                        
                        
                        # eind=0
                        # for elem in Sratlog:
                        #     if np.isinf(elem):
                        #         Sratlog[eind]=10
                                
                        # eind=0
                        # for elem in Sratlog_new:
                        #     if np.isinf(elem):
                        #         Sratlog_new[eind]=10
                        
                        try:
                            # beta_fitlin, mu_fitlin = np.polyfit(FDTomegas, Sratlog, 1,)
                            
                            beta_fitlin, mu_fitlin = np.polyfit(FDTomegas_cured, Sratlog_cured, 1,rcond=1e-3)
                        except:
                            
                            beta_fitlin=[0]
                            mu_fitlin=[0]
                    
                            
                            
                        if statem==0:
                            LHS=Sratlog - (w[0]*FDTomegas )
                        else:
                            LHS=Sratlog - (w[0]*FDTomegas -w[1]*q)
                        
                    
                    
                        if statem==0:
                            
                            plt.plot(FDTomegas,Sratlog,label='LHS data')
                            plt.plot(FDTomegas,w[0]*FDTomegas  , label='$\\beta * \\omega$ data ($\\beta=$'+str(round(w[0],5))+')')
                            plt.plot(FDTomegas_cured,beta_fitlin*FDTomegas_cured , label='$\\beta * \\omega$ estimated fit ($\\beta=$'+str(round(beta_fitlin[0],5))+')')
                            plt.xlabel('$\\omega$')
                            plt.ylabel('$S_{AA}$')
                            plt.legend()
                            plt.savefig('FDT_plots//'+'Q'+str(nqubits)+'_'+Obs1_name+'_LHS_RHS_E='+str(E0)+'S='+str(s0)+'m='+str(statem)+'.jpg',dpi=300)
                            plt.show()
                        else:
                            plt.plot(FDTomegas,Sratlog,label='LHS data')
                            plt.plot(FDTomegas,w[0]*FDTomegas -w[1]*q , label='$\\beta * \\omega$ data ($\\beta=$'+str(round(w[0],5))+')')
                            plt.plot(FDTomegas_cured,beta_fitlin*FDTomegas_cured - mu_fitlin*q , label='$\\beta * \\omega$ estimated fit ($\\beta=$'+str(round(beta_fitlin[0],5))+')')
                            plt.xlabel('$\\omega$')
                            plt.ylabel('$S_{AA}$')
                            plt.legend()
                            plt.savefig('FDT_plots//'+'Q'+str(nqubits)+'_'+Obs1_name+'_LHS_RHS_E='+str(E0)+'S='+str(s0)+'m='+str(statem)+'.jpg',dpi=300)
                            plt.show()
                        
                        
                        
                        S_AB=S_AB.ravel()
                        
                        S_AB= abs(S_AB)
                        threshold = thresholdMult*max(S_AB)
                        # Find first index from left where value drops below threshold
                        first_below = next((i for i, val in enumerate(S_AB) if val >= threshold), None)
                
                        # Find last index from right where value is still >= threshold
                        last_above = next((i for i in reversed(range(len(S_AB))) if S_AB[i] >= threshold), None)
                
                        omegaabsmax= max(abs( FDTomegas[first_below]), abs( FDTomegas[last_above]) )
                        
                
                        omegaminind= min(range(len( FDTomegas)), key=lambda i: abs( FDTomegas[i] + omegaabsmax))
                        omegamaxind=min(range(len( FDTomegas)), key=lambda i: abs( FDTomegas[i] - omegaabsmax))
                
                        S_AB_threshold=S_AB[omegaminind:omegamaxind]
                        FDTomegas_threshold=FDTomegas[omegaminind:omegamaxind]
                        
                        S_BA_threshold=S_AB_threshold[::-1]
                        
                        Sratlog_threshold=np.log(S_AB_threshold/S_BA_threshold)
                        
                        
                        plt.plot(FDTomegas_threshold,abs(S_AB_threshold), label='$S_{AA}(\\omega)$')
                        plt.plot(FDTomegas_threshold,abs(S_BA_threshold), label='$S_{AA}(-\\omega)$')
                        plt.xlabel('$\\omega$')
                        plt.ylabel('$S_{AA}$')
                        plt.legend()
                        plt.savefig('FDT_plots//'+'Q'+str(nqubits)+'_'+Obs1_name+'_S_AB_Thr_E='+str(E0)+'S='+str(s0)+'m='+str(statem)+'.jpg',dpi=300)
                        plt.show()
                        
                        
                        plt.plot(FDTomegas_threshold,abs(S_AB_threshold)/max(S_AB_threshold), label='$S_{AA}(\\omega) NAETH$')
                        plt.plot(omegasEq_threshold,abs(S_AB_omegaEQ_av_threshold)/max(S_AB_omegaEQ_av_threshold), label='$S_{AA}(\\omega) EQ$')
                        plt.xlabel('$\\omega$')
                        plt.ylabel('$S_{AA}$')
                        plt.legend()
                        plt.savefig('FDT_plots//'+'Q'+str(nqubits)+'_'+Obs1_name+'_S_AB__EQNAETHCOMP_Thr_E='+str(E0)+'S='+str(s0)+'m='+str(statem)+'.jpg',dpi=300)
                        plt.show()
                        
                        try:
                            beta_fitlin_threshold, mu_fitlin_threshold = np.polyfit(FDTomegas_threshold, Sratlog_threshold, 1,rcond=1e-3)
                        except:
                            beta_fitlin_threshold=[0]
                            mu_fitlin_threshold=[0]
                        
                        
                        try:
                            beta_fitlin_threshold=beta_fitlin_threshold[0]
                            mu_fitlin_threshold=mu_fitlin_threshold[0]
                        except:
                            pass
                        
                        if statem==0:
                            
                            plt.plot(FDTomegas_threshold,Sratlog_threshold,label='LHS data')
                            plt.plot(FDTomegas_threshold,w[0]*FDTomegas_threshold  , label='$\\beta * \\omega$ data ($\\beta=$'+str(round(w[0],5))+')')
                            plt.plot(FDTomegas_threshold,beta_fitlin_threshold*FDTomegas_threshold , label='$\\beta * \\omega$ estimated fit ($\\beta=$'+str(round(beta_fitlin_threshold,5))+')')
                            plt.xlabel('$\\omega$')
                            plt.ylabel('$S_{AA}$')
                            plt.legend()
                            plt.savefig('FDT_plots//'+'Q'+str(nqubits)+'_'+Obs1_name+'_LHS_RHS_Thr_E='+str(E0)+'S='+str(s0)+'m='+str(statem)+'.jpg',dpi=300)
                            plt.show()
                        else:
                            plt.plot(FDTomegas_threshold,Sratlog_threshold,label='LHS data')
                            plt.plot(FDTomegas_threshold,w[0]*FDTomegas_threshold -w[1]*q , label='$\\beta * \\omega$ data ($\\beta=$'+str(round(w[0],5))+')')
                            plt.plot(FDTomegas_threshold,beta_fitlin_threshold*FDTomegas_threshold - mu_fitlin_threshold*q , label='$\\beta * \\omega$ estimated fit ($\\beta=$'+str(round(beta_fitlin_threshold,5))+')')
                            plt.xlabel('$\\omega$')
                            plt.ylabel('$S_{AA}$')
                            plt.legend()
                            plt.savefig('FDT_plots//'+'Q'+str(nqubits)+'_'+Obs1_name+'_LHS_RHS_Thr_E='+str(E0)+'S='+str(s0)+'m='+str(statem)+'.jpg',dpi=300)
                            plt.show()
                        
                        with open('FDT//Heis_'+Obs1_name+'fitlinbetaNATS_Q='+str(nqubits)+'eigindex='+str(eigenstate_index)+'.pickle', 'wb') as f:
                            pickle.dump([FDTomegas_threshold,beta_fitlin_threshold,E0],f)
                        
                        # plt.plot(FDTomegas,Sratlog,label='LHS data')
                        # plt.plot(FDTomegas,-0.0001772*FDTomegas , label='$\\beta * \\omega$ data ($\\beta=$'+str(round(-0.0001772,5))+')')
                        # plt.plot(FDTomegas,-5*FDTomegas  , label='$\\beta * \\omega$ estimated fit ($\\beta=$'+str(-5)+')')
                        # plt.xlabel('$\\omega$')
                        # plt.ylabel('$S_{AA}$')
                        # plt.legend()
                        # plt.savefig('FDT_plots//'+'Q'+str(nqubits)+'_'+Obs1_name+'_LHS_RHS_E='+str(E0)+'S='+str(s0)+'m='+str(statem)+'.jpg',dpi=300)
                        # plt.show()
                    
                        
                        if timeSAB:
                            plt.plot(FDTomegas,Sratlog, label='$log ( S_{AA}(\\omega) / S_{AA}(-\\omega))$ from NAETH')
                            # plt.plot(freq_shifted/(2*np.pi),np.log(S_AB_omega_fromt_shiftedN2/S_AB_omega_fromt_shiftedN2[::-1]) , label='$log ( S_{AA}(\\omega) / S_{AA}(-\\omega))$ from Fourier T')
                            plt.plot(omegasEq,np.log(S_AB_omegaEQ/S_AB_omegaEQ[::-1]) , label='$log ( S_{AA}(\\omega) / S_{AA}(-\\omega))$ from Eq. 18')
                            
                            plt.xlabel('$\\omega$')
                            plt.ylabel('$S_{AA}$')
                            plt.legend()
                            plt.savefig('FDT_plots//'+'Q'+str(nqubits)+'_'+Obs1_name+'_S_AB_logratioEQ_E='+str(E0)+'m='+str(statem)+'.jpg',dpi=300)
                            plt.show()
                            
                            
                    
                            # plt.plot(FDTomegas,Sratlog_new, label='$log ( S_{AA}(\\omega) / S_{AA}(-\\omega))$ from NAETH')
                            # plt.plot(omegasEq,np.log(S_AB_omegaEQ/S_AB_omegaEQ[::-1]) , label='$log ( S_{AA}(\\omega) / S_{AA}(-\\omega))$ from Fourier T')
                            # plt.xlabel('$\\omega$')
                            # plt.ylabel('$S_{AA}$')
                            # plt.legend()
                            # plt.savefig('FDT_plots//'+'Q'+str(nqubits)+'_'+Obs1_name+'_S_AB_logratioEQ_E='+str(E0)+'m='+str(statem)+'.jpg',dpi=300)
                            # plt.show()
                            
                            
                            
                            plt.plot(FDTomegas,abs(S_AB)/((2*s0+1)), label='$S_{AA}(\\omega)$ from NAETH')
                            plt.plot(omegasEq,abs(S_AB_omegaEQ) , label='$S_{AA}(\\omega)$ from Eq. 18')
                            plt.xlabel('$\\omega$')
                            plt.ylabel('$S_{AA}$')
                            plt.legend()
                            plt.savefig('FDT_plots//'+'Q'+str(nqubits)+'_'+Obs1_name+'_S_AB_NAETHvsEQ_E='+str(E0)+'m='+str(statem)+'.jpg',dpi=300)
                            plt.show()
                     
                       
                            plt.plot(FDTomegas_cured,Sratlog_cured, label='KMS from NAETH')
                            plt.plot(omegasEq,np.log(S_AB_omegaEQ/S_AB_omegaEQ[::-1]) , label='KMS from Eq. 18, $\\Delta \\omega=$'+str(deltaOmega))
                            plt.xlabel('$\\omega$')
                            plt.ylabel('$log (S_AB/S_BA)$')
                            plt.legend()
                            plt.savefig('FDT_plots//'+'Q'+str(nqubits)+'_'+Obs1_name+'_KMS_NAETHvsEQ_E='+str(E0)+'m='+str(statem)+'.jpg',dpi=300)
                            plt.show()
                      
                        
                        #calculate correction if m=0
                        
                        if statem==0 and E0==0.0:
                        
                            Obs1folder="Heis_"+Obs1_name
                            # Obs2folder="Heis_"+Obs2_name
                            
                            Obs1files = glob.glob( Obs1folder+'//pickles//Q='+str(nqubits)+'*f2_1'+'*NOCENTER.pickle')
                            # Obs2files=  glob.glob(DataPath + Obs2folder+'//pickles//Q='+str(nqubits)+'*Histogram'+'*.pickle')
                            
                        
                        #
                            jjs=[]
                            
                            for file in Obs1files:
                                jj=  re.findall(r'\[(.*?)\]', file)
                                ind= jj[0].index(',')
                                jjs.append([int(jj[0][:ind]),int(jj[0][(ind+2):])])
                            
                            unique_jjs = list(set(tuple(sublist) for sublist in jjs))
                        
                            # Convert back to a list of lists if needed
                            unique_jjs = [list(item) for item in unique_jjs]
                            
                            # Sort if you want to maintain order
                            unique_jjs.sort()
                            
                            jjs=unique_jjs
                            
                            nus = {}
                            Fsbynus = {}
                            
                            Fsbynus_Eplus = {}
                            Fsbynus_Eminus = {}
                            
                            dFdS = {}
                            dFdE = {}
                            calcjs = []
                            jsbynus = {}
                            omegasf2 = []
                            Xes = {}
                            
                            
                            dEcorr=0.1
                            
                            for j in jjs:
                                Sav=(j[0] + j[1])/2
                                
                                if s0 - 0.5 <= Sav <= s0+0.5:
                                    calcjs.append(j)
                                    nu=j[1]-j[0]
                                    keystr = "nu" + str(nu)
                                    
                                    if keystr in nus:
                                        pass
                                    else:
                                        nus[keystr] = nu
                                        
                                    if keystr in Fsbynus:
                                        pass
                                    else:
                                        Fsbynus[keystr] = {}
                                        
                                    if keystr in Fsbynus_Eplus:
                                        pass
                                    else:
                                        Fsbynus_Eplus[keystr] = {}
                                    if keystr in Fsbynus_Eminus:
                                        pass
                                    else:
                                        Fsbynus_Eminus[keystr] = {}
                                    
                                    if keystr in dFdS:
                                        pass
                                    else:
                                        dFdS[keystr] = {}
                                        
                                    if keystr in dFdE:
                                        pass
                                    else:
                                        dFdE[keystr] = {}
                                        
                                    if keystr in jsbynus:
                                        pass
                                    else:
                                        jsbynus[keystr] = {}
                                        
                                    if keystr in Xes:
                                        pass
                                    else:
                                        Xes[keystr] = {}
                                    
                                    Fsbynus[keystr][tuple(j)] = []
                                    Fsbynus_Eplus[keystr][tuple(j)] = []
                                    Fsbynus_Eminus[keystr][tuple(j)] = []
                                    jsbynus[keystr] = []    
                                       
                            for j in calcjs:
                                
                                Sav = (j[0] +j[1])/2
                                nu=j[1]-j[0]
                                keystr = "nu" + str(nu)
                                
                                jsbynus[keystr].append(j)
                                
                                try:                    
                                    with open(  'Heis_'+Obs1_name+'//pickles//'+'Q='+str(nqubits)+'f2_1_s='+str(j)+' E='+str(E0)+'nu='+str(nu)+'NOCENTER.pickle', 'rb') as f:
                                        [f2_1,omegasf2,j,omega2_step] = pickle.load(f)
                                        f2_1=fill_zeros_linear(f2_1)
                                        f2_1= ffunctrescale(f2_1,Sav)
                                        
                                except:
                                    pass
                                
                                omegasf2 = omegasf2
                                j_opp = [j[1],j[0]]
                                
                                try:
                                    with open(  'Heis_'+Obs1_name+'//pickles//'+'Q='+str(nqubits)+'f2_1_s='+str(j_opp)+' E='+str(E0)+'nu='+str(-nu)+'NOCENTER.pickle', 'rb') as f:
                                        [f2_1_opp,omegasf2_opp,j_opp,omega2_step_opp] = pickle.load( f)
                                        f2_1_opp=fill_zeros_linear(f2_1_opp)
                                        f2_1_opp= ffunctrescale(f2_1_opp,Sav)
                                    
                                except:
                                    pass
                                
                                neg_f2_1_opp = f2_1_opp[::-1]
                                # print(neg_f2_1_opp)
                                
                                
                                #Divide by sqrt(2s+1)??? diesnt seem to matter since ratio...
                            
                                F = neg_f2_1_opp*f2_1
                               
                                
                                # print("F is: ", F)
                                
                                Fsbynus[keystr][tuple(j)] = F
                                
                                
                                try:                    
                                    with open(  'Heis_'+Obs1_name+'//pickles//'+'Q='+str(nqubits)+'f2_1_s='+str(j)+' E='+str(E0+dEcorr/2)+'nu='+str(nu)+'NOCENTER.pickle', 'rb') as f:
                                        [f2_1,omegasf2,j,omega2_step] = pickle.load(f)
                                        f2_1=fill_zeros_linear(f2_1)
                                        f2_1= ffunctrescale(f2_1,Sav)
                                        
                                except:
                                    pass
                                
                                omegasf2 = omegasf2
                                j_opp = [j[1],j[0]]
                                
                                try:
                                    with open(  'Heis_'+Obs1_name+'//pickles//'+'Q='+str(nqubits)+'f2_1_s='+str(j_opp)+' E='+str(E0+dEcorr/2)+'nu='+str(-nu)+'NOCENTER.pickle', 'rb') as f:
                                        [f2_1_opp,omegasf2_opp,j_opp,omega2_step_opp] = pickle.load( f)
                                        f2_1_opp=fill_zeros_linear(f2_1_opp)
                                        f2_1_opp= ffunctrescale(f2_1_opp,Sav)
                                    
                                except:
                                    pass
                                
                                neg_f2_1_opp = f2_1_opp[::-1]
                                
                              
                                F_plus = neg_f2_1_opp*f2_1
                                
                            
                                Fsbynus_Eplus[keystr][tuple(j)] = F_plus
                                
                                
                                try:                    
                                    with open(  'Heis_'+Obs1_name+'//pickles//'+'Q='+str(nqubits)+'f2_1_s='+str(j)+' E='+str(E0-dEcorr/2)+'nu='+str(nu)+'NOCENTER.pickle', 'rb') as f:
                                        [f2_1,omegasf2,j,omega2_step] = pickle.load(f)
                                        
                                        f2_1=fill_zeros_linear(f2_1)
                                        f2_1= ffunctrescale(f2_1,Sav)
                                        
                                except:
                                    pass
                                
                                omegasf2 = omegasf2
                                j_opp = [j[1],j[0]]
                                
                                try:
                                    with open(  'Heis_'+Obs1_name+'//pickles//'+'Q='+str(nqubits)+'f2_1_s='+str(j_opp)+' E='+str(E0-dEcorr/2)+'nu='+str(-nu)+'NOCENTER.pickle', 'rb') as f:
                                        [f2_1_opp,omegasf2_opp,j_opp,omega2_step_opp] = pickle.load( f)
                                        
                                        f2_1_opp=fill_zeros_linear(f2_1_opp)
                                        f2_1_opp= ffunctrescale(f2_1_opp,Sav)
                                    
                                except:
                                    pass
                                
                                neg_f2_1_opp = f2_1_opp[::-1]
                                
                             
                                F_minus =neg_f2_1_opp*f2_1
                             
                            
                                Fsbynus_Eminus[keystr][tuple(j)] = F_minus
                                
                            # print(calcjs)
                            # print(jsbynus)                          
                            # print(nus)
                            # print(Fsbynus)
                            
                            # Just the dF/dS calculation
                            for key in dFdS:
                                if key == "nu0":
                                    pass
                                else:
                                    # CHECK!!!! NEW NOTE HAS d LOG OF F WRT S
                                    if True:
                                        dFdS[key] = (np.log(Fsbynus[key][tuple(jsbynus[key][1])]) - np.log(Fsbynus[key][tuple(jsbynus[key][0])]))
                                    else:
                                        dFdS[key] = Fsbynus[key][tuple(jsbynus[key][1])] - Fsbynus[key][tuple(jsbynus[key][0])]
                            
                            
                            for key in dFdE:
                                if key == "nu0":
                                    pass
                                else:
                                    # CHECK!!!! NEW NOTE HAS d LOG OF F WRT S
                                   
                                    
                                    # nudE=int(key[-1])
                                    
                                    # jav=(s0+ (s0+nu))/2
                                    
                                    # j=[int(np.floor(jav)),int(np.ceil(jav))] +1
                                    
                                    # jopp=[int(np.ceil(jav)),int(np.floor(jav))] +1
                                    
                                   
                                    
                                    
                                    
                                    # with open(  'Heis_'+Obs1_name+'//pickles//'+'Q='+str(nqubits)+'f2_1_s='+str(j)+' E='+str(E0+dEcorr/2)+'nu='+str(nudE)+'NOCENTER.pickle', 'rb') as f:
                                    #     [f2_1_dEplus_nuplus,omegasf2_dEplus_nuplus,j_dEplus_nuplus,omega2_step_dEplus_nuplus] = pickle.load(f)
                                    # with open(  'Heis_'+Obs1_name+'//pickles//'+'Q='+str(nqubits)+'f2_1_s='+str(j)+' E='+str(E0-dEcorr/2)+'nu='+str(nudE)+'NOCENTER.pickle', 'rb') as f:
                                    #     [f2_1_dEminus_nuplus,omegasf2_dEminus_nuplus,j_dEminus_nuplus,omega2_step_dEminus_nuplus] = pickle.load(f)
                                        
                                    # with open(  'Heis_'+Obs1_name+'//pickles//'+'Q='+str(nqubits)+'f2_1_s='+str(jopp)+' E='+str(E0+dEcorr/2)+'nu='+str(-nudE)+'NOCENTER.pickle', 'rb') as f:
                                    #     [f2_1_dEplus_numinus,omegasf2_dEplus_numinus,j_dEplus_numinus,omega2_step_dEplus_numinus] = pickle.load(f)
                                    # with open(  'Heis_'+Obs1_name+'//pickles//'+'Q='+str(nqubits)+'f2_1_s='+str(jopp)+' E='+str(E0-dEcorr/2)+'nu='+str(-nudE)+'NOCENTER.pickle', 'rb') as f:
                                    #     [f2_1_dEminus_numinus,omegasf2_dEminus_numinus,j_dEminus_numinus,omega2_step_dEminus_numinus] = pickle.load(f)
                                    
                                    
                                    # f2_1_dEplus_numinus = f2_1_dEplus_numinus[::-1]
                                    # f2_1_dEminus_numinus = f2_1_dEminus_numinus[::-1]
                                    
                                    # Fplus_nuplus = (np.sqrt(f2_1_dEplus_nuplus)/( np.sqrt(2*Sav +1) ))*(np.sqrt(f2_1_dEplus_numinus)/( np.sqrt(2*Sav +1) ))
                                    # Fminus_numinus = (np.sqrt(f2_1_dEminus_nuplus)/( np.sqrt(2*Sav +1) ))*(np.sqrt(f2_1_dEminus_numinus)/( np.sqrt(2*Sav +1) ))
                                    
                                    # Fplus = (np.sqrt(f2_1_dEplus_nuplus)/( np.sqrt(2*Sav +1) ))*(np.sqrt(f2_1_dEplus_numinus)/( np.sqrt(2*Sav +1) ))
                                    # Fminus = (np.sqrt(f2_1_dEminus_nuplus)/( np.sqrt(2*Sav +1) ))*(np.sqrt(f2_1_dEminus_numinus)/( np.sqrt(2*Sav +1) ))
                                    
                                        dFdE[key] = (np.log(Fsbynus_Eplus[key][tuple(jsbynus[key][1])]) - np.log(Fsbynus_Eminus[key][tuple(jsbynus[key][1])]))/dEcorr
                                    # else:
                                    #     dFdE[key] =  ((Fsbynus_Eplus[key][tuple(jsbynus[key][1])]) - (Fsbynus_Eminus[key][tuple(jsbynus[key][1])]))/dEcorr
                        
                            # print(dFdS)
                            
                            #plot dFdS
                            # plt.plot(omegasf2,Fsbynus["nu0"][(2,2)],  label=(r'$\mathcal{F}, \nu = 0, \mathcal{S}= $'+str(s0)))
                            # plt.plot(omegasf2,dFdS["nu1"],  label=(r'$\frac{\partial \mathcal{F}}{\partial S}, \nu = 1, \mathcal{S}= $'+str(s0)))
                            # plt.plot(omegasf2,dFdS["nu-1"],  label=(r'$\frac{\partial \mathcal{F}}{\partial S}, \nu = -1, \mathcal{S}= $'+str(s0)))
                            # plt.ylabel(r"$\frac{\partial F_{\nu}(E,S,\omega)}{\partial S}$")
                            # plt.xlabel('$\\omega$')
                            # plt.legend()
                            # plt.show()
                            
                            # plt.plot(omegasf2,dFdE["nu1"],  label=(r'$\frac{\partial \mathcal{F}}{\partial E}, \nu = 1, \mathcal{S}= $'+str(s0)))
                            # plt.plot(omegasf2,dFdE["nu-1"],  label=(r'$\frac{\partial \mathcal{F}}{\partial E}, \nu = -1, \mathcal{S}= $'+str(s0)))
                            # plt.ylabel(r"$\frac{\partial F_{\nu}(E,S,\omega)}{\partial E}$")
                            # plt.xlabel('$\\omega$')
                            # plt.legend()
                            # plt.show()
                            
                            
                            
                            #print(np.array([2,5,3])/np.array([2,3,15]))
                            
                            
                            
                            for key in Xes:
                                #key is nu
                                #check Xe!!!!!!!!!!!!!!!!!!!!!!!!
                                #Xe(nu, s, m=0 , k,k , q=0)
                                Xe = clebsch(s0+nus[key],k,s0,statem+q,-q,statem)*clebsch(s0,k,s0+nus[key],statem,q,statem+q)
                                Xes[key] = Xe
                            
                            numer1 = np.zeros(len(omegasf2))
                            for key in nus:
                                
                                F_av=np.zeros(len(omegasf2))
                                
                                for F_int in Fsbynus[key].values():
                                    F_av+= F_int/2
                                    
                                
                                if len(dFdS[key])>0:
                                    dFdS_val=dFdS[key]
                                else:
                                    dFdS_val=np.zeros(len(omegasf2))
                                
                                numer1 += nus[key]*Xes[key]*F_av *(-1/s0 + dFdS_val) #nus[key]*Xes[key]*F_av
                                
                            numer2 = np.zeros(len(omegasf2))
                            for key in nus:
                                
                                F_av=np.zeros(len(omegasf2))
                                
                                for F_int in Fsbynus[key].values():
                                    F_av+= F_int/2
                                    
                                
                                if len(dFdE[key])>0:
                                    dFdE_val=dFdE[key]
                                else:
                                    dFdE_val=np.zeros(len(omegasf2))
                                numer2 += Xes[key]*F_av * omegasf2 * dFdE_val #nus[key]*Xes[key]*dFdS_val
                                
                            denom = np.zeros(len(omegasf2))
                            for key in nus:
                                
                                F_av=np.zeros(len(omegasf2))
                                
                                for F_int in Fsbynus[key].values():
                                    F_av+= F_int/2
                                
                                denom += Xes[key]*F_av#Fsbynus[key]
                                
                            #just multiply and divide and add the entire matrices
                           
                            rhs_corr =  (numer1/denom) + (numer2/denom)
                            
                            plt.plot(omegasf2,rhs_corr,  label=(r'$\mathcal{S}= $'+str(s0)))
                            plt.ylabel("Correction term")
                            plt.xlabel('$\\omega$')
                            plt.savefig('FDT_plots//'+'Q'+str(nqubits)+'_'+Obs1_name+'Correction_E='+str(E0)+'S='+str(s0)+'m='+str(statem)+'.jpg',dpi=300)
                            plt.legend()
                            plt.show()
                            
                            with open('FDT//Heis_'+Obs1_name+'CORR_Q='+str(nqubits)+'eigindex='+str(eigenstate_index)+'.pickle', 'wb') as f:
                                pickle.dump([omegasf2,rhs_corr],f)
                                
                            if len(FDTomegas) !=len(omegasf2):
                                interpolated_rhs_corr = np.interp(FDTomegas, omegasf2, rhs_corr)
                            else:
                                interpolated_rhs_corr=rhs_corr
                                
                            # plt.plot(FDTomegas,Sratlog)
                            plt.plot(FDTomegas,Sratlog.ravel()+interpolated_rhs_corr)
                            plt.xlabel('omega')
                            plt.ylabel('S_AB')
                            plt.show()
                else:
                    print('skip s=' +str(s0)+' no valid states')