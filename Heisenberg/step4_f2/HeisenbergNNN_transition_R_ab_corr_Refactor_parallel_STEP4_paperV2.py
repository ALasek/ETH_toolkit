
"""STEP4 paper-analysis variant for extracting `f2` and `R_AB`.

This script reads the off-diagonal histogram outputs produced by STEP3 and
computes higher-level functions from matrix-element statistics. Among the
`STEP4_paper*` variants, this file is currently the strongest candidate for the
default two-observable paper workflow because the `f2_2` and `R_AB` paths are
active rather than mostly commented out.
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
import os
import glob
import re
from multiprocessing import shared_memory
import multiprocessing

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
            
            

def withinEps(a,b,eps):
    if abs(a - b) <= eps:
        return True
    else:
        return False
    
    
    

                
    
def ChunktaskBoth(inds, chunkX1, chunkY1,offdiag_filterM1_chunk,chunkX2, chunkY2,offdiag_filterM2_chunk,l, Ef2,dvalf2,omegaEf2,  result_queue1,result_queue2): 
 
    existing_shm1 = shared_memory.SharedMemory(name=chunkX1)
    x1_arr = np.ndarray([l,1], dtype=np.float32, buffer=existing_shm1.buf)
 
    existing_shm2 = shared_memory.SharedMemory(name=chunkY1)
    y1_arr = np.ndarray([l,1], dtype=np.float32, buffer=existing_shm2.buf)
    
    existing_shm3 = shared_memory.SharedMemory(name=offdiag_filterM1_chunk)
    m1_arr = np.ndarray([l,1], dtype=np.float32, buffer=existing_shm3.buf)
    
    existing_shm4 = shared_memory.SharedMemory(name=chunkX2)
    x2_arr = np.ndarray([l,1], dtype=np.float32, buffer=existing_shm4.buf)
 
    existing_shm5 = shared_memory.SharedMemory(name=chunkY2)
    y2_arr = np.ndarray([l,1], dtype=np.float32, buffer=existing_shm5.buf)
    
    existing_shm6 = shared_memory.SharedMemory(name=offdiag_filterM2_chunk)
    m2_arr = np.ndarray([l,1], dtype=np.float32, buffer=existing_shm6.buf)
    
    # i_offset=inds[0]


    indsf2_1=[]
    Esf2_1=[]
    OffdiagvalsWindow1=[]
    indsf2_2=[]
    Esf2_2=[]
    OffdiagvalsWindow2=[]
    for i in inds:
        x1=x1_arr[i]
        y1=y1_arr[i]
        
        x2=x2_arr[i]
        y2=y2_arr[i]
        
        if ((x1+y1 )/2)<= (Ef2 +dvalf2) and ((x1+y1 )/2)>= (Ef2 -dvalf2):
            if ((x1-y1)<= (omegaEf2 +dvalf2)  and  (x1-y1)>= (omegaEf2 -dvalf2)):# or ((Obs_offdiag_filterM_EsX1[p]-Obs_offdiag_filterM_EsY1[p])<= (-omegaEf2 +dvalf2)  and  (Obs_offdiag_filterM_EsX1[p]-Obs_offdiag_filterM_EsY1[p])>= (-omegaEf2 -dvalf2)):
        # if abs(Ef2-(Obs_offdiag_filterM_EsX[p]+Obs_offdiag_filterM_EsY[p] )/2)<=dvalf2:
         #     if abs(omegaEf2-(Obs_offdiag_filterM_EsX[p]-Obs_offdiag_filterM_EsY[p] ))<=dvalf2:
                indsf2_1.append(i)
                Esf2_1.append([x1,y1])
                OffdiagvalsWindow1.append(m1_arr[i])
    
        if ((x2+y2 )/2)<= (Ef2 +dvalf2) and ((x2+y2 )/2)>= (Ef2 -dvalf2):
            if ((x2-y2)<= (omegaEf2 +dvalf2)  and  (x2-y2)>= (omegaEf2 -dvalf2)):# or ((Obs_offdiag_filterM_EsX1[p]-Obs_offdiag_filterM_EsY1[p])<= (-omegaEf2 +dvalf2)  and  (Obs_offdiag_filterM_EsX1[p]-Obs_offdiag_filterM_EsY1[p])>= (-omegaEf2 -dvalf2)):
        # if abs(Ef2-(Obs_offdiag_filterM_EsX[p]+Obs_offdiag_filterM_EsY[p] )/2)<=dvalf2:
         #     if abs(omegaEf2-(Obs_offdiag_filterM_EsX[p]-Obs_offdiag_filterM_EsY[p] ))<=dvalf2:
                indsf2_2.append(i)
                Esf2_2.append([x2,y2])
                OffdiagvalsWindow2.append(m2_arr[i])
                
    if len(indsf2_1)>0:
        result_queue1.put([indsf2_1,Esf2_1,OffdiagvalsWindow1])
    if len(indsf2_2)>0:
        result_queue2.put([indsf2_2,Esf2_2,OffdiagvalsWindow2])
    
    
def ChunktaskByOmegas(qind,j, chunkX1, chunkY1,offdiag_filterM1_chunk,chunkX2, chunkY2,offdiag_filterM2_chunk,l, Ef2,dvalf2,omegaEf2,densityOSall,DOSwindow,  result_queue): 
 
    indsf2_1=[]
    Esf2_1=[]
    
    indsf2_2=[]
    Esf2_2=[]
    
    
    indsf2pair1_1=[]
    indsf2pair2_1=[]
    Esf2pair1_1=[]
    Esf2pair2_1=[]
    
    indsf2pair1_2=[]
    indsf2pair2_2=[]
    Esf2pair1_2=[]
    Esf2pair2_2=[]
    
    
    OffdiagvalsWindow1=[]
    OffdiagvalsWindow2=[]
 
    
    
    existing_shm1 = shared_memory.SharedMemory(name=chunkX1)
    x1_arr = np.ndarray([l,1], dtype=np.float32, buffer=existing_shm1.buf)
 
    existing_shm2 = shared_memory.SharedMemory(name=chunkY1)
    y1_arr = np.ndarray([l,1], dtype=np.float32, buffer=existing_shm2.buf)
    
    existing_shm3 = shared_memory.SharedMemory(name=offdiag_filterM1_chunk)
    m1_arr = np.ndarray([l,1], dtype=np.float32, buffer=existing_shm3.buf)
    
    existing_shm4 = shared_memory.SharedMemory(name=chunkX2)
    x2_arr = np.ndarray([l,1], dtype=np.float32, buffer=existing_shm4.buf)
 
    existing_shm5 = shared_memory.SharedMemory(name=chunkY2)
    y2_arr = np.ndarray([l,1], dtype=np.float32, buffer=existing_shm5.buf)
    
    existing_shm6 = shared_memory.SharedMemory(name=offdiag_filterM2_chunk)
    m2_arr = np.ndarray([l,1], dtype=np.float32, buffer=existing_shm6.buf)
    
    # i_offset=inds[0]


    indsf2_1=[]
    Esf2_1=[]
    OffdiagvalsWindow1=[]
    indsf2_2=[]
    Esf2_2=[]
    OffdiagvalsWindow2=[]
    for i in range(l):
        x1=x1_arr[i][0]
        y1=y1_arr[i][0]
        
        x2=x2_arr[i][0]
        y2=y2_arr[i][0]
        
        # m2=m2_arr[i][0]
        # m1=m1_arr[i][0]
        
        if True:#((not np.isnan(m1)) and(not np.isnan(m2)) and abs(m1)<10 and abs(m2)<10):
        
            if ((x1+y1 )/2)<= (Ef2 +dvalf2) and ((x1+y1 )/2)>= (Ef2 -dvalf2):
                if (((x1-y1)<= (omegaEf2 +dvalf2)  and  (x1-y1)>= (omegaEf2 -dvalf2))):# or (((x1-y1)<=(-omegaEf2+dvalf2)) and ((x1-y1)>=(-omegaEf2-dvalf2))):# or ((Obs_offdiag_filterM_EsX1[p]-Obs_offdiag_filterM_EsY1[p])<= (-omegaEf2 +dvalf2)  and  (Obs_offdiag_filterM_EsX1[p]-Obs_offdiag_filterM_EsY1[p])>= (-omegaEf2 -dvalf2)):
            # if abs(Ef2-(Obs_offdiag_filterM_EsX[p]+Obs_offdiag_filterM_EsY[p] )/2)<=dvalf2:
             #     if abs(omegaEf2-(Obs_offdiag_filterM_EsX[p]-Obs_offdiag_filterM_EsY[p] ))<=dvalf2:
                    indsf2_1.append(i)
                    Esf2_1.append([x1,y1])
                    OffdiagvalsWindow1.append(m1_arr[i][0])
        
            if ((x2+y2 )/2)<= (Ef2 +dvalf2) and ((x2+y2 )/2)>= (Ef2 -dvalf2):
                if (((x2-y2)<= (omegaEf2 +dvalf2)  and  (x2-y2)>= (omegaEf2 -dvalf2))):# or (((x2-y2)<=(-omegaEf2+dvalf2)) and ((x2-y2)>=(-omegaEf2-dvalf2))):# or ((Obs_offdiag_filterM_EsX1[p]-Obs_offdiag_filterM_EsY1[p])<= (-omegaEf2 +dvalf2)  and  (Obs_offdiag_filterM_EsX1[p]-Obs_offdiag_filterM_EsY1[p])>= (-omegaEf2 -dvalf2)):
            # if abs(Ef2-(Obs_offdiag_filterM_EsX[p]+Obs_offdiag_filterM_EsY[p] )/2)<=dvalf2:
              #     if abs(omegaEf2-(Obs_offdiag_filterM_EsX[p]-Obs_offdiag_filterM_EsY[p] ))<=dvalf2:
                    indsf2_2.append(i)
                    Esf2_2.append([x2,y2])
                    OffdiagvalsWindow2.append(m2_arr[i][0])
                

        # result_queue1.put([indsf2_1,Esf2_1,OffdiagvalsWindow1])

        # result_queue2.put([indsf2_2,Esf2_2,OffdiagvalsWindow2])
    # if j[0]==j[1]:
    #     OffdiagvalsWindow1=np.sort(OffdiagvalsWindow1)
    #     OffdiagvalsWindow1 = filterdegenoffdiag(OffdiagvalsWindow1,j,0.000001)

    c_nm=len(OffdiagvalsWindow1)
    
    
    
    f2_1_element=np.std(OffdiagvalsWindow1)**2
    
    # AvSqr_1__element= np.sum( list(map(lambda x: x**2, OffdiagvalsWindow1))) /len(list(map(lambda x: x**2, OffdiagvalsWindow1)))
    
    # for p in range(len(indsf2pair1_1)):
    #     f2_1[iiii]=f2_1[iiii]+Obs_offdiag_filterM1[indsf2pair1_1[p]]*Obs_offdiag_filterM1[indsf2pair2_1[p]]
        # print('\n')
        # print(Obs_offdiag_filterM[indsf2pair1[p]])
        # print(Obs_offdiag_filterM[indsf2pair2[p]])
        # print('\n')
    
    d=densityOSall[j[0]]
    countsDOS=d[0]
    XDOS=d[1]
    
    [DOSval, DOSind]=find_nearest(XDOS, Ef2)
    
    DOS_f2=countsDOS[DOSind]/DOSwindow
    
    
    
    f2_1_element=f2_1_element*DOS_f2#/np.sqrt(c_nm)
    
    print(c_nm)
    
    f2_2_element=np.std(OffdiagvalsWindow2)**2
    # # for p in range(len(indsf2pair1_2)):
    # #     f2_2[iiii]=f2_2[iiii]+Obs_offdiag_filterM2[indsf2pair1_2[p]]*Obs_offdiag_filterM2[indsf2pair2_2[p]]
    #     # print('\n')
    #     # print(Obs_offdiag_filterM[indsf2pair1[p]])
    #     # print(Obs_offdiag_filterM[indsf2pair2[p]])
    #     # print('\n')
    
    d=densityOSall[j[0]]
    countsDOS=d[0]
    XDOS=d[1]
    
    [DOSval, DOSind]=find_nearest(XDOS, Ef2)
    
    DOS_f2=countsDOS[DOSind]/DOSwindow
    
    
    
    f2_2_element=f2_2_element*DOS_f2#/np.sqrt(c_nm) #!!!!!!/c_nm
    
    
    # if Esf2_1!=Esf2_2:
    #     print('Esf2 not equal!!!!!!!!!!!!!!')
    
    
    #local average of Random A * Random B
    R_AB_element=0
    for p in range(len(OffdiagvalsWindow1)):
        try:
            R_AB_element=R_AB_element+OffdiagvalsWindow1[p]*OffdiagvalsWindow2[p] 
        except:
            pass
    
    # # for p in range(len(indsf2pair1_2)):
    # #     R_AB_pairs[iiii]=R_AB_pairs[iiii]+Obs_offdiag_filterM1[indsf2pair1_1[p]]*Obs_offdiag_filterM2[indsf2pair2_2[p]]
   
    
    
    d2=densityOSall[j[0]]
    countsDOS2=d2[0]
    XDOS2=d2[1]
    
    [DOSval2, DOSind2]=find_nearest(XDOS2, Ef2)
    
    DOS2_f2=countsDOS2[DOSind2]/DOSwindow
    
    
    
    R_AB_element=R_AB_element*DOS2_f2/c_nm
    R_AB_element=R_AB_element/(np.sqrt(f2_1_element*f2_2_element))
    
    
    # R_AB_pairs[iiii]=R_AB_pairs[iiii]*2*DOS_f2/c_nm  #TIMES 2? probably
    # R_AB_pairs[iiii]=R_AB_pairs[iiii]/(np.sqrt(f2_1[iiii]*f2_2[iiii]))
    
    # if R_AB_element>100:
    #     R_AB_element=1.0
        
    result_queue.put([qind,f2_1_element,f2_2_element,R_AB_element])


def filterdegen(arr,earr,j):
    
    # arr=np.sort(arr)
    
    out=[]
    eout=[]
    
    for i in range(len(arr)):
        if i%(2*j)==0:
            out.append(arr[i])
            eout.append(earr[i])
            
    out=np.array(out)
    return eout,out


def filterdegenoffdiag(arr, arrx, arry, j,tol=0.000001):
    
    arr=list((arr))
    arrx=list(arrx)
    arry=list(arry)
    out=[]
    
    outX=[]
    
    outY=[]
    
    i=0
    end=len(arr)
    
    
    block1S=4
    block2S=4*j
    
    while i < end:
        
        if i+block2S < end:
            block2=arr[i:i+block2S]
            block2X=arrx[i:i+block2S]
            block2Y=arry[i:i+block2S]
            block2equal = np.all(np.abs(block2 - block2[0]) <= tol)
            
            if block2equal:
                out.append(block2[0])
                out.append(block2[1])
                outX.append((block2X[0]))
                outX.append((block2X[1]))
                outY.append((block2Y[0]))
                outY.append((block2Y[1]))
                i=i+block2S
            else:
                if i+block1S < end:
                    block1=arr[i:i+block1S]
                    block1X=arrx[i:i+block1S]
                    block1Y=arry[i:i+block1S]
                    block1equal = np.all(np.abs(block1 - block1[0]) <= tol)
                    if block1equal:
                        # out.append(list(block1[0:2]))
                        out.append((block1[0])) #filter "diag"
                        out.append((block1[1]))
                        outX.append((block1X[0]))
                        outX.append((block1X[1]))
                        outY.append((block1Y[0]))
                        outY.append((block1Y[1]))
                        
                        i=i+block1S
                    else:
                        out.append(arr[i])
                        outX.append(arrx[i])
                        outY.append(arry[i])
                        i=i+1
                else:
                    out.append(arr[i:])
                    outX.append(arrx[i:])
                    outY.append(arry[i:])
        else:
            out.append(arr[i:])
            outX.append(arrx[i:])
            outY.append(arry[i:])
            
    out=np.array(out)
    return out



if __name__ == "__main__":
        
    # time.sleep(60*60)
    
    TSTART=time.time()
    
    Es=[0.0]
    # Es=[-0.3,-0.2,-0.1,0.0,0.1,0.2,0.3]
    
    choseJs=[-1]
    # choseJs=[[3,3]]
    
    FitOffdiag='G'
    Obs1_name='ObsT10mid'
    Obs2_name='ObsT11mid'
    
    
    filterM=False
    
    processlimit=120

    dvalf2=0.1
     
    nqubits=12
    #nqubitsA=[6,7,8,9,10,11,12]
    
    Delta=1
    
    omega2_step=0.02#0.020
    
    omega2_limits=1.1
    
    hist_size=35
    
    hist_size_gaps=50
    

    #E_windows=[0.03,0.05,0.075,0.1,0.15,0.2]
    
    E_window=2
    # HistWindowL=0.1
    # HistWindowW=0.1
    # HistWindowBGOffset=0.6
    
    # CGwindow=0.1
    
    # DOSwindow=0.3
    
    Debug=[]
    
    DebugFs=[]
    
    diag_hists=np.empty(hist_size+1)  
    offdiag_hists=np.empty(hist_size+1)    
    diag_counts=np.empty(hist_size)  
    offdiag_counts=np.empty(hist_size)  
    
    
    vars_diag=0
    vars_offdiag=0
    
    vars_err_diag=0
    vars_err_offdiag=0
    
    vars_ratio=0
    
    
    Obs1folder="Heis_"+Obs1_name
    Obs2folder="Heis_"+Obs2_name
    
    Obs1files = glob.glob(Obs1folder+'//pickles//Q='+str(nqubits)+'*Histogram'+'*.pickle')
    Obs2files=  glob.glob(Obs2folder+'//pickles//Q='+str(nqubits)+'*Histogram'+'*.pickle')
    

#
    jjs=[]
    
    for file in Obs1files:
        jj=  re.findall(r'\[(.*?)\]', file)
        ind= jj[0].index(',')
        jjs.append([int(jj[0][:ind]),int(jj[0][(ind+2):])])

    



    with open('.//pickles//'+'Q='+str(nqubits)+'DOS.pickle', 'rb') as f:
        [densityOSall, DOSwindow] = pickle.load(f)


    
    OffdiagGaussFits=[]
    
    
    donejj=[]
    
    for j in jjs:
        
        
        if j in choseJs or choseJs[0]==-1:
        
        
            title1 ='Q='+str(nqubits)+' '+str(Obs1_name)+ 'Scatter offdiagonal  elements s=' +str((j))+'_transition_Delta'+str(Delta)
            title2 ='Q='+str(nqubits)+' '+str(Obs2_name)+ 'Scatter offdiagonal  elements s=' +str((j))+'_transition_Delta'+str(Delta)
            
            
            
            if os.path.exists('Heis_'+Obs1_name+'//pickles//'+'Q='+str(nqubits)+' '+Obs1_name+'Histogram offdiagonal elements s='+str(j)+'_transition_Delta1.pickle') and os.path.exists('Heis_'+Obs2_name+'//pickles//'+'Q='+str(nqubits)+' '+Obs2_name+'Histogram offdiagonal elements s='+str(j)+'_transition_Delta1.pickle'):
                
                
                    
                with open('Heis_'+Obs1_name+'//pickles//'+'Q='+str(nqubits)+' '+Obs1_name+'Histogram offdiagonal elements s='+str(j)+'_transition_Delta1.pickle', 'rb') as f:
                    [Obs_offdiag_filterM_EsX1, Obs_offdiag_filterM_EsY1,Obs_offdiag_filterM1]=pickle.load(f)
                    
                    
                
                with open('Heis_'+Obs2_name+'//pickles//'+'Q='+str(nqubits)+' '+Obs2_name+'Histogram offdiagonal elements s='+str(j)+'_transition_Delta1.pickle', 'rb') as f:
                    [Obs_offdiag_filterM_EsX2, Obs_offdiag_filterM_EsY2,Obs_offdiag_filterM2]=pickle.load(f)
                
                # Obs_offdiag_filterM_EsX2=[]
                # Obs_offdiag_filterM_EsY2=[]
                # Obs_offdiag_filterM2=[]
                
                    # Debug.append([unique_jj1[j], max(Obs_offdiag_filterM1), max(Obs_offdiag_filterM2), np.std(Obs_offdiag_filterM1), np.std(Obs_offdiag_filterM2)])
        
                nu=j[1]-j[0]      
                # not density
                # Obs_offdiag_filterM_EsX1=Obs_offdiag_filterM_EsX1/nqubits
                # Obs_offdiag_filterM_EsX2=Obs_offdiag_filterM_EsX2/nqubits
                # Obs_offdiag_filterM_EsY1=Obs_offdiag_filterM_EsY1/nqubits
                # Obs_offdiag_filterM_EsY2=Obs_offdiag_filterM_EsY2/nqubits
                
                        
                if j[0]==j[1] and filterM:
                    Obs_offdiag_filterM_EsX1=np.array(Obs_offdiag_filterM_EsX1)
                    Obs_offdiag_filterM_EsY1=np.array(Obs_offdiag_filterM_EsY1)
                    Obs_offdiag_filterM1=np.array(Obs_offdiag_filterM1)
                    sortO=np.argsort(Obs_offdiag_filterM1)
                    Obs_offdiag_filterM1=Obs_offdiag_filterM1[sortO]
                    Obs_offdiag_filterM_EsX1=Obs_offdiag_filterM_EsX1[sortO]
                    Obs_offdiag_filterM_EsY1=Obs_offdiag_filterM_EsY1[sortO]
                    # Obs_offdiag_filterM1=np.sort(Obs_offdiag_filterM1)
                    [Obs_offdiag_filterM_EsX1,Obs_offdiag_filterM_EsY1,Obs_offdiag_filterM1] = filterdegenoffdiag(Obs_offdiag_filterM1,Obs_offdiag_filterM_EsX1,Obs_offdiag_filterM_EsY1,j[0],0.000001)
             
                    Obs_offdiag_filterM_EsX1=np.array(Obs_offdiag_filterM_EsX1)
                    Obs_offdiag_filterM_EsY1=np.array(Obs_offdiag_filterM_EsY1)
                Obs_offdiag_filterM1=np.array(Obs_offdiag_filterM1)
                
                if j[0]==j[1] and filterM:
                    Obs_offdiag_filterM_EsX2=np.array(Obs_offdiag_filterM_EsX2)
                    Obs_offdiag_filterM_EsY2=np.array(Obs_offdiag_filterM_EsY2)
                    Obs_offdiag_filterM2=np.array(Obs_offdiag_filterM2)
                    sortO=np.argsort(Obs_offdiag_filterM2)
                    Obs_offdiag_filterM2=Obs_offdiag_filterM2[sortO]
                    Obs_offdiag_filterM_EsX2=Obs_offdiag_filterM_EsX2[sortO]
                    Obs_offdiag_filterM_EsY2=Obs_offdiag_filterM_EsY2[sortO]
                    # Obs_offdiag_filterM1=np.sort(Obs_offdiag_filterM1)
                    [Obs_offdiag_filterM_EsX2,Obs_offdiag_filterM_EsY2,Obs_offdiag_filterM2] = filterdegenoffdiag(Obs_offdiag_filterM2,Obs_offdiag_filterM_EsX2,Obs_offdiag_filterM_EsY2,j[0],0.000001)
             
                    Obs_offdiag_filterM_EsX1=np.array(Obs_offdiag_filterM_EsX1)
                    Obs_offdiag_filterM_EsY1=np.array(Obs_offdiag_filterM_EsY1)
                Obs_offdiag_filterM1=np.array(Obs_offdiag_filterM1)
                
                
                # Obs_offdiag_filterM2=np.array(Obs_offdiag_filterM2)
                    #f2 calculation
                    
                
                if j[0]==j[1]:
                    if Obs1_name[-4]=='0':
                        with open('Heis_'+Obs1_name+'//'+'pickles//'+'Q='+str(nqubits)+'T_Obs_diag_filterJ='+str(j[0])+'_Delta='+str(Delta)+'Ladder.pickle', 'rb') as f:
                            [Obs_diag_filterM_EsX1, Obs_diag_filterM1]=pickle.load(f)
                        Obs_diag_filterM_EsX1=Obs_diag_filterM_EsX1/nqubits
                        
                        Dsort=np.argsort(Obs_diag_filterM1)
                        Obs_diag_filterM1=Obs_diag_filterM1[Dsort]
                        Obs_diag_filterM_EsX1=Obs_diag_filterM_EsX1[Dsort]
                        [Obs_diag_filterM_EsX1,Obs_diag_filterM1] = filterdegen(Obs_diag_filterM1,Obs_diag_filterM_EsX1,j[0])
                        Obs_diag_filterM_EsX1=np.array(Obs_diag_filterM_EsX1)
                        Obs_diag_filterM1=np.array(Obs_diag_filterM1)
                        # Obs_offdiag_filterM_EsX1.append(Obs_diag_filterM_EsX1)
                        # Obs_offdiag_filterM1.append(Obs_diag_filterM1)
                        Obs_offdiag_filterM_EsX1=np.append(Obs_offdiag_filterM_EsX1,Obs_diag_filterM_EsX1)
                        Obs_offdiag_filterM_EsY1=np.append(Obs_offdiag_filterM_EsY1,Obs_diag_filterM_EsX1)
                        Obs_offdiag_filterM1=np.append(Obs_offdiag_filterM1,Obs_diag_filterM1)
                    
                
                if j[0]==j[1]:
                    if Obs2_name[-4]=='0':
                        with open('Heis_'+Obs2_name+'//'+'pickles//'+'Q='+str(nqubits)+'T_Obs_diag_filterJ='+str(j[0])+'_Delta='+str(Delta)+'Ladder.pickle', 'rb') as f:
                            [Obs_diag_filterM_EsX2, Obs_diag_filterM2]=pickle.load(f)
                        Obs_diag_filterM_EsX2=Obs_diag_filterM_EsX2/nqubits
                        
                        Dsort=np.argsort(Obs_diag_filterM2)
                        Obs_diag_filterM2=Obs_diag_filterM2[Dsort]
                        Obs_diag_filterM_EsX2=Obs_diag_filterM_EsX2[Dsort]
                        [Obs_diag_filterM_EsX2,Obs_diag_filterM2] = filterdegen(Obs_diag_filterM2,Obs_diag_filterM_EsX2,j[0])
                        Obs_diag_filterM_EsX2=np.array(Obs_diag_filterM_EsX2)
                        Obs_diag_filterM2=np.array(Obs_diag_filterM2)
                        # Obs_offdiag_filterM_EsX2.append(Obs_diag_filterM_EsX2)
                        # Obs_offdiag_filterM2.append(Obs_diag_filterM2)
                        Obs_offdiag_filterM_EsX2=np.append(Obs_offdiag_filterM_EsX2,Obs_diag_filterM_EsX2)
                        Obs_offdiag_filterM_EsY2=np.append(Obs_offdiag_filterM_EsY2,Obs_diag_filterM_EsX2)
                        Obs_offdiag_filterM2=np.append(Obs_offdiag_filterM2,Obs_diag_filterM2)
                    
                    # if Obs2_name[-4]=='0':
                    #     with open('Heis_'+Obs2_name+'//'+'pickles//'+'Q='+str(nqubits)+'T_Obs_diag_filterJ='+str(j[0])+'_Delta='+str(Delta)+'Ladder.pickle', 'rb') as f:
                    #         [Obs_diag_filterM_EsX2, Obs_diag_filterM2]=pickle.load(f)
                    #     Obs_diag_filterM_EsX2=Obs_diag_filterM_EsX2/nqubits
                    #     # Obs_offdiag_filterM_EsX2.append(Obs_diag_filterM_EsX2)
                    #     # Obs_offdiag_filterM2.append(Obs_diag_filterM2)
                    #     Obs_offdiag_filterM_EsX2=np.append(Obs_offdiag_filterM_EsX2,Obs_diag_filterM_EsX2)
                    #     Obs_offdiag_filterM_EsY2=np.append(Obs_offdiag_filterM_EsY2,Obs_diag_filterM_EsX2)
                    #     Obs_offdiag_filterM2=np.append(Obs_offdiag_filterM2,Obs_diag_filterM2)
                    
                    
                len1=len(Obs_offdiag_filterM_EsX1)
                len2=len(Obs_offdiag_filterM_EsX2)
                    
                if 'shm1' not in locals():
                    shm1= shared_memory.SharedMemory(create=True, size=Obs_offdiag_filterM_EsX1.nbytes, name='EsX1_SHARED')
                    EsX1_SHARED = np.ndarray(len1, dtype=np.float32, buffer=shm1.buf)
                    EsX1_SHARED[:] = Obs_offdiag_filterM_EsX1[:]  # Copy the original data into shared memory
                else:
                    shm1.close()
                    shm1.unlink()
                    time.sleep(25)
                    shm1= shared_memory.SharedMemory(create=True, size=Obs_offdiag_filterM_EsX1.nbytes, name='EsX1_SHARED')
                    EsX1_SHARED =  np.ndarray(len1, dtype=np.float32, buffer=shm1.buf)
                    EsX1_SHARED[:] = Obs_offdiag_filterM_EsX1[:]  # Copy the original data into shared memory
                
                if 'shm2' not in locals():
                    shm2= shared_memory.SharedMemory(create=True, size=Obs_offdiag_filterM_EsY1.nbytes, name='EsY1_SHARED')
                    EsY1_SHARED =  np.ndarray(len1, dtype=np.float32, buffer=shm2.buf)
                    EsY1_SHARED[:] = Obs_offdiag_filterM_EsY1[:]  # Co
                else:
                    shm2.close()
                    shm2.unlink()
                    time.sleep(25)
                    shm2= shared_memory.SharedMemory(create=True, size=Obs_offdiag_filterM_EsY1.nbytes, name='EsY1_SHARED')
                    EsY1_SHARED = np.ndarray(len1, dtype=np.float32, buffer=shm2.buf)
                    EsY1_SHARED[:] = Obs_offdiag_filterM_EsY1[:]  # Co
                
                if 'shm3' not in locals():
                    shm3= shared_memory.SharedMemory(create=True, size=Obs_offdiag_filterM1.nbytes, name='M1_SHARED')
                    M1_SHARED = np.ndarray(len1, dtype=np.float32, buffer=shm3.buf)
                    M1_SHARED[:] = Obs_offdiag_filterM1[:]  # Co     
                else:
                    shm3.close()
                    shm3.unlink()
                    time.sleep(25)
                    shm3= shared_memory.SharedMemory(create=True, size=Obs_offdiag_filterM1.nbytes, name='M1_SHARED')
                    M1_SHARED = np.ndarray(len1, dtype=np.float32, buffer=shm3.buf)
                    M1_SHARED[:] = Obs_offdiag_filterM1[:]  # Co     
                
                if 'shm4' not in locals():
                    shm4= shared_memory.SharedMemory(create=True, size=Obs_offdiag_filterM_EsX2.nbytes, name='EsX2_SHARED')
                    EsX2_SHARED = np.ndarray(len2, dtype=np.float32, buffer=shm4.buf)
                    EsX2_SHARED[:] = Obs_offdiag_filterM_EsX2[:]  # Copy the original data into shared memory
                else:
                    shm4.close()
                    shm4.unlink()
                    time.sleep(25)
                    shm4= shared_memory.SharedMemory(create=True, size=Obs_offdiag_filterM_EsX2.nbytes, name='EsX2_SHARED')
                    EsX2_SHARED =  np.ndarray(len2, dtype=np.float32, buffer=shm4.buf)
                    EsX2_SHARED[:] = Obs_offdiag_filterM_EsX2[:]  # Copy the original data into shared memory
                   
                if 'shm5' not in locals():           
                    shm5= shared_memory.SharedMemory(create=True, size=Obs_offdiag_filterM_EsY2.nbytes, name='EsY2_SHARED')
                    EsY2_SHARED = np.ndarray(len2, dtype=np.float32, buffer=shm5.buf)
                    EsY2_SHARED[:] = Obs_offdiag_filterM_EsY2[:]  # Co
                else:
                    shm5.close()
                    shm5.unlink()
                    time.sleep(25)
                    shm5= shared_memory.SharedMemory(create=True, size=Obs_offdiag_filterM_EsY2.nbytes, name='EsY2_SHARED')
                    EsY2_SHARED = np.ndarray(len2, dtype=np.float32, buffer=shm5.buf)
                    EsY2_SHARED[:] = Obs_offdiag_filterM_EsY2[:]  # Co
                
                if 'shm6' not in locals():
                    shm6= shared_memory.SharedMemory(create=True, size=Obs_offdiag_filterM2.nbytes, name='M2_SHARED')
                    M2_SHARED = np.ndarray(len2, dtype=np.float32, buffer=shm6.buf)
                    M2_SHARED[:] = Obs_offdiag_filterM2[:]  # Co   
                else:
                    shm6.close()
                    shm6.unlink()
                    time.sleep(25)
                    shm6= shared_memory.SharedMemory(create=True, size=Obs_offdiag_filterM2.nbytes, name='M2_SHARED')
                    M2_SHARED = np.ndarray(len2, dtype=np.float32, buffer=shm6.buf)
                    M2_SHARED[:] = Obs_offdiag_filterM2[:]  # Co   
                
                
                for Ef2 in Es:
            
                    if True:#unique_jj1[j][0]==1:
                
                        omegasf2=np.arange(-omega2_limits,omega2_limits+ 0.001,omega2_step)
                        print('len omegas = ' +str(len(omegasf2)))
                        # omegasf2=[0.2]
                        f2_1=np.zeros(len(omegasf2))
                        f2_2=np.zeros(len(omegasf2))
                        
                        AvSqr_1=np.zeros(len(omegasf2))
                        AvSqr_2=np.zeros(len(omegasf2))
                        
                        R_AB=np.zeros(len(omegasf2))
                        # R_AB_pairs=np.zeros(len(omegasf2))
                        # f2=np.zeros(len(omegasf2))
                        
                        
                        DOSdata = densityOSall[int(j[1])] #3 or 6
                        maxDOSi=np.argmax(DOSdata[0])
                        WindowCenter=DOSdata[1][maxDOSi]
                    
                        Ef2Actual=WindowCenter+Ef2
                       
                
                       
                        
                        print('MT 1')
                        with multiprocessing.Manager() as manager:
                            result_queues=[]
                            
                            running_processes=0
                            processes = []
        
                            
                            for iiii in range(len(omegasf2)):
                                
                                omegaEf2=omegasf2[iiii]
                                
                                
                              
                                if running_processes<=processlimit and iiii<len(omegasf2):
                                    
                                    print('starting process '+str(iiii))
                                    result_queues.append(manager.Queue())
                
            
                                    # ChunktaskByOmegas(iiii,j,'EsX1_SHARED','EsY1_SHARED', 'M1_SHARED','EsX2_SHARED','EsY2_SHARED', 'M2_SHARED',len(Obs_offdiag_filterM_EsX1), Ef2,dvalf2,0.5, densityOSall,DOSwindow,  result_queues[-1])
                                    # ChunktaskByOmegas(iiii,j,'EsX1_SHARED','EsY1_SHARED', 'M1_SHARED','EsX2_SHARED','EsY2_SHARED', 'M2_SHARED',len(Obs_offdiag_filterM_EsX1), Ef2,dvalf2,omegaEf2, densityOSall,DOSwindow,  result_queues[-1])
                
                                    process = multiprocessing.Process(target=ChunktaskByOmegas, args=(iiii,j,'EsX1_SHARED','EsY1_SHARED', 'M1_SHARED','EsX2_SHARED','EsY2_SHARED', 'M2_SHARED',len(Obs_offdiag_filterM_EsX1), Ef2Actual,dvalf2,omegaEf2, densityOSall,DOSwindow,  result_queues[-1])) 
                                    process.daemon=True
                                    process.start()
                                    processes.append(process)
                                    
                                    running_processes+=1
                            
                                elif running_processes>=processlimit and iiii<len(omegasf2):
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
                                    for result_queue in result_queues:
                                        while result_queue.qsize()>0:
                                            multi_output=(result_queue.get())
                                            queueind=multi_output[0]
                                            f2_1[queueind]=multi_output[1]
                                            f2_2[queueind]=multi_output[2]
                                            R_AB[queueind]=multi_output[3]
                                  
                                    print('MT 1 result read')
                            
                                    processes=[]
                                    result_queues=[]
                                    running_processes=0
                                    
                                    
                                    print('starting process '+str(iiii))
                                    result_queues.append(manager.Queue())
                
         
                      
                     
                                    process = multiprocessing.Process(target=ChunktaskByOmegas, args=(iiii,j,'EsX1_SHARED','EsY1_SHARED', 'M1_SHARED','EsX2_SHARED','EsY2_SHARED', 'M2_SHARED',len(Obs_offdiag_filterM_EsX1), Ef2Actual,dvalf2,omegaEf2, densityOSall,DOSwindow,  result_queues[-1])) 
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
                                    for result_queue in result_queues:
                                        while result_queue.qsize()>0:
                                            multi_output=(result_queue.get())
                                            queueind=multi_output[0]
                                            f2_1[queueind]=multi_output[1]
                                            f2_2[queueind]=multi_output[2]
                                            R_AB[queueind]=multi_output[3]
                                  
                                    print('MT 1 result read')
                            
                                    processes=[]
                                    result_queues=[]
                                    running_processes=0
                                
                            print('MT 1 final result read')
                            for process in processes:
                                process.join()
                            for result_queue in result_queues:
                                while result_queue.qsize()>0:
                                    multi_output=(result_queue.get())
                                    queueind=multi_output[0]
                                    f2_1[queueind]=multi_output[1]
                                    f2_2[queueind]=multi_output[2]
                                    R_AB[queueind]=multi_output[3]
                                # X1=[]
                                # X2=[]
                                # Z=[]
                                # ddd=0
                                # for e in Esf2:
                                #     X1.append(e[0])
                                #     X2.append(e[1])
                                #     Z.append(Obs_offdiag_filterM[indsf2[ddd]])
                                #     # print([e[0],e[1]])
                                #     # print(Obs_offdiag_filterM[indsf2[ddd]])
                                #     ddd=ddd+1
                                    
                                # plt.scatter(X1,X2, c=Z)
                                # plt.colorbar()
                                # plt.show()
                                
                                # X1=[]
                                # X2=[]
                                # for e in Esf2test:
                                #     X1.append(e[0])
                                #     X2.append(e[1])
                                # plt.scatter(X1,X2)
                                # plt.show()
                                
                            # DebugFs.append([j,f2_1 ])
                            
                        with open('Heis_'+Obs1_name+'//pickles//'+'Q='+str(nqubits)+'f2_1_s='+str(j)+' E='+str(Ef2)+'nu='+str(nu)+'VAR.pickle', 'wb') as f:
                            pickle.dump([f2_1,omegasf2,j], f)
                            
                        with open('Heis_'+Obs2_name+'\\pickles\\'+'Q='+str(nqubits)+'f2_2s='+str(j)+' E='+str(Ef2)+'nu='+str(nu)+'VAR.pickle', 'wb') as f:
                            pickle.dump([f2_2,omegasf2,j], f)
                    
                        with open('Heis_'+Obs1_name+'\\pickles\\'+'Q='+str(nqubits)+'R_AB_'+Obs1_name+Obs2_name+'_s='+str(j)+' E='+str(Ef2)+'nu='+str(nu)+'VAR.pickle', 'wb') as f:
                            pickle.dump([R_AB,omegasf2,j], f)
                        with open('Heis_'+Obs2_name+'\\pickles\\'+'Q='+str(nqubits)+'R_AB_'+Obs1_name+Obs2_name+'_s='+str(j)+' E='+str(Ef2)+'nu='+str(nu)+'VAR.pickle', 'wb') as f:
                            pickle.dump([R_AB,omegasf2,j], f)
                            
                            
                            
                        plt.plot(omegasf2,f2_1)
                        title='Q= '+str(nqubits)+' f2  at E='+str(Ef2)+' S='+str(j[0])+' '+str(j[1])+'nu='+str(nu)+' ' + str(Obs1_name)
                        plt.ylabel('|f|^2 ')
                        plt.xlabel('Omega')
                        plt.title(title)
                        plt.savefig('Heis_'+Obs1_name+'_plots//'+title+'.jpg',dpi=300) 
                        plt.show()
            
                        # plt.plot(omegasf2,AvSqr_1)
                        # title='Q= '+str(nqubits)+' AvSqr  at E='+str(Ef2)+' S='+str(j[0])+' '+str(j[1])+' ' + str(Obs1_name)
                        # plt.ylabel('AvSqr')
                        # plt.xlabel('Omega')
                        # plt.title(title)
                        # # plt.savefig('Heis_'+Obs1_name+'_plots\\'+title+'.jpg',dpi=300) 
                        # plt.show()
            
            
        
                    # plt.plot(omegasf2,f2_2)
                    # title='Q= '+str(nqubits)+' f2  at E='+str(Ef2)+' S='+str(j[0]) +' '+str(j[1])+'nu='+str(nu)+' '+ str(Obs2_name)
                    # plt.ylabel('|f|^2 ')
                    # plt.xlabel('Omega')
                    # plt.title(title)
                    # plt.savefig('Heis_'+Obs2_name+'_plots//'+title+'.jpg',dpi=300) 
                    # plt.show()
              
                    # plt.plot(omegasf2,R_AB)
                    # title='Q= '+str(nqubits)+' f2  at E='+str(Ef2)+' S='+str(j[0]) +' '+str(j[1])+'nu='+str(nu)+' '+' Corr' +str(Obs1_name) + str(Obs2_name)
                    # plt.ylabel('R_AB ')
                    # plt.xlabel('Omega')
                    # plt.ylim(0.8,1.2)
                    # plt.title(title)
                    # plt.savefig('Heis_'+Obs1_name+'_plots//'+title+'.jpg',dpi=300) 
                    # plt.savefig('Heis_'+Obs2_name+'_plots//'+title+'.jpg',dpi=300) 
                    # plt.show()
                
                
                # plt.plot(omegasf2,R_AB_pairs)
                # title='Q= '+str(nqubits)+' f2  at E='+str(Ef2)+' S='+str(j[0]) +' '+str(j[1])+' '+' Corr_Pairs' +str(Obs1_name) + str(Obs2_name)
                # plt.ylabel('R_AB ')
                # plt.xlabel('Omega')
                # plt.title(title)
                # plt.savefig('Heis_'+Obs1_name+'_plots\\'+title+'.jpg',dpi=300) 
                # plt.savefig('Heis_'+Obs2_name+'_plots\\'+title+'.jpg',dpi=300) 
                # plt.show()
                
# TEND=time.time()
# print("Time elapsed:")
# print(TEND-TSTART)
