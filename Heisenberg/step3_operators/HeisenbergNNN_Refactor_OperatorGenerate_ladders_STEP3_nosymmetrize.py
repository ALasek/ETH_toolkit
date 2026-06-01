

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
from pympler import asizeof
import sys
import psutil
import multiprocessing
import concurrent.futures
import glob
import argparse
# from quick_queue import QQueue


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

def pauli_single_sp(sigma,ind,n):
    #works only for 5 or more qubits
    
    #arr=[np.array([[1,0],[0,1]], dtype=np.complex64)]*n
    sigma=sp.bsr_matrix(sigma)
    arr=sp.eye(2,dtype=np.int8)

    if ind==0:
        temp=sigma
    else:
        temp=sp.eye(2,dtype=np.int8)
        
    for kk in range(1,n):
        if kk==ind:
            temp=sp.kron(temp,sigma)
        else:
            temp=sp.kron(temp,arr)
    
    return temp


def pauli_single_sp_optim(sigma,ind,n):
    #works only for 5 or more qubits
    
    #arr=[np.array([[1,0],[0,1]], dtype=np.complex64)]*n
    sigma=sp.bsr_matrix(sigma)

    if ind==0:
        temp=sp.kron(sigma, sp.eye(2**(n-1),dtype=np.complex64))
    elif ind==(n-1):
        temp=sp.kron( sp.eye(2**(n-1),dtype=np.complex64),sigma)
    else:
        s1=ind
        s2=n-ind-1
        temp=sp.kron(sp.eye(2**s1,dtype=np.complex64),sigma)
        temp=sp.kron(temp, sp.eye(2**s2,dtype=np.complex64))
    return temp

def pauli_double_sp_optim(sigma1,sigma2,inds,n):
    #works only for 5 or more qubits
    
    #arr=[np.array([[1,0],[0,1]], dtype=np.complex64)]*n
    sigma1=sp.bsr_matrix(sigma1)
    sigma2=sp.bsr_matrix(sigma2)


    s1=inds[0]
    s2=inds[1]
    if s1>0:
        temp=sp.kron(sp.eye(2**(s1),dtype=np.complex64),sigma1)
    else:
        temp=sigma1
    
    if (s2-s1)==1:
        temp=sp.kron(temp,sigma2)
    else:
        temp=sp.kron(temp,sp.eye(2**(s2-s1-1),dtype=np.complex64))
        temp=sp.kron(temp,sigma2)
    
    if ((n-s2-1))>0:
        temp=sp.kron(temp,sp.eye(2**(n-s2-1),dtype=np.complex64))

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


def pauli_kron_three(sigma1,sigma2,sigma3,n,trip):
    arr=[np.array([[1,0],[0,1]],dtype=np.complex64)]*n
    arr[trip[0]]=sigma1
    arr[trip[1]]=sigma2
    arr[trip[2]]=sigma3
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
    
def clebshPrecalc(nqubits, j3, m3):
    
    clebshPre={}
    
    for j1 in range(0, nqubits//2+1):
        for j2 in range(0, nqubits//2+1):
            for m1 in range(-j1, j1+1):
                for m2 in range(-j2, j2+1):
                    try:
                        cb = clebsch(j2,j3,j1,m2,m3,m1)
                        
                        if abs(cb)>0:
                            clebshPre[str(j1)+str(j2)+str(m1)+str(m2)]=cb#*(-1)**(j2- m3 )
                    except:
                        pass
    
    return clebshPre

def clebshPrecalcTEST(nqubits, j3, m3):
    
    clebshPre={}
    
    for j1 in range(0, nqubits//2+1):
        for j2 in range(0, nqubits//2+1):
            for m1 in range(-j1, j1+1):
                for m2 in range(-j2, j2+1):
                    try:
                        cb = clebsch(j2,j2,j3,m1,m2,m3)
                        
                        if abs(cb)>0:
                            clebshPre[str(j1)+str(j2)+str(m1)+str(m2)]=cb
                    except:
                        pass
    
    return clebshPre


def outputVE(output, ssp, diag):
    l=len(output)
    for i in range(l):
        A=output[i]
        EnergiesX=[]
        EnergiesY=[]
        plotoffdiag_sort=[]
        if A[4]==ssp:
            plotoffdiag=A[2]
            plotdiag=[]
            EnergiesX=A[0]
            EnergiesY=A[1]
            order=[]
            if ssp[0]==ssp[1] and len(diag)>0:
                for j in range(len(diag[0][0])):    
                    if A[5] == diag[0][3] and A[-1][0][0]==diag[0][2][j][0] and A[-1][0][1]==diag[0][2][j][0]:
                        plotdiag.append(diag[0][1][j])
                        EnergiesX.append(diag[0][0][j])
                        EnergiesY.append(diag[0][0][j])
            if len(plotdiag)>0:
                print("Plotdiag:")
                print(plotdiag)
                plotoffdiag.extend(plotdiag)
                
            order=EnergiesX+100*EnergiesY
                
            # sorted_pairs = sorted(zip(order, plotoffdiag))

            # Extract the sorted elements from list2
            # plotoffdiag_sort = [pair[1] for pair in sorted_pairs]
            
            return [EnergiesX,EnergiesY,plotoffdiag]
        
            break
            


# outputVE(GlobalOutput, unique_jj[j], GlobalOutputDiag)
# GlobalOutputDiag used elements:0,1,2,3
# GlobalOutput used elements: 
def debugVE(output, ssp, diag):
    l=len(output)
    for i in range(l):
        A=output[i]
        if A[4]==ssp:
            plotoffdiag=A[2]
            plotdiag=[]
            EnergiesX=A[0]
            EnergiesY=A[1]
            order=[]
            if ssp[0]==ssp[1]:
                for j in range(len(diag[0][0])):    
                    if A[5] == diag[0][3] and A[-1][0][0]==diag[0][2][j][0] and A[-1][0][1]==diag[0][2][j][0]:
                        plotdiag.append(diag[0][1][j])
                        EnergiesX.append(diag[0][0][j])
                        EnergiesY.append(diag[0][0][j])
            if len(plotdiag)>0:
                print("Plotdiag:")
                print(plotdiag)
                plotoffdiag.extend(plotdiag)
                
            order=EnergiesX+100*EnergiesY
                
            sorted_pairs = sorted(zip(order, plotoffdiag))

            # Extract the sorted elements from list2
            plotoffdiag_sort = [pair[1] for pair in sorted_pairs]
            
            marker='o'
            if A[5]==0:
                marker='o'
            elif A[5]==1:
                marker='s'
            elif A[5]==2:
                marker='^'
            plt.scatter(np.arange(len(plotoffdiag)),plotoffdiag_sort,marker=marker,alpha=0.5, label="Operator "+str(A[5]))
            # plt.title("Operator "+str(A[5]))
            # plt.label("Operator "+str(A[5]))
            print((A[0]))
            print(A[1])
            print(A[7])
            print("\n")
    plt.title(str(ssp))
    plt.legend()
    plt.show()
    
    
    for i in range(l):
        A=output[i]
        if A[4]==ssp:
            marker='o'
            if A[5]==0:
                marker='o'
            elif A[5]==1:
                marker='s'
            elif A[5]==2:
                marker='^'
            plt.scatter(np.arange(len(np.array(A[2]))), abs(np.array(A[2])),marker=marker,alpha=0.5, label="Operator "+str(A[5]))
            # plt.title("Operator "+str(A[5]))
            # plt.label("Operator "+str(A[5]))

    plt.title(str(ssp)+" Abs")
    plt.legend()
    plt.show()
    
def debugVEalt(output, ssp):
    l=len(output)
    for i in range(l):
        A=output[i]
        if A[4]==ssp:
            plt.plot(A[6], label="Operator "+str(A[5]))
            # plt.title("Operator "+str(A[5]))
            # plt.label("Operator "+str(A[5]))
            #print((A[2]))
            print(A[0])
            print(A[1])
            print(A[7])
            print("\n")
    plt.legend()
    plt.show()
    
#  GlobalOutput.append([Obs_offdiag_filterM_EsX, Obs_offdiag_filterM_EsY, Obs_offdiag_filterM,Obs_offdiag_ind,unique_jj[j], zzz,Obs_offdiag_filterM_nocb,Obs_offdiag_jm_list])
#  GlobalOutputDiag.append([T_Obs_diag_EDs,T_Obs_diag_raw,T_Obs_diag_Jms,zzz])


def DiagChunktask(indices, E_S2_m_chunk, diagelements_chunk, clebshPre, result_queue):
    
    i_offset=indices[0]
    
    T_Obs_diag_raw=[]
    T_Obs_diag_Js=[]
    T_Obs_diag_Jms=[]
    T_Obs_diag_EDs=[]
    T_nonzero_diag_inds=[]
    
    for i in indices:
        j1=round((-1 + np.sqrt(1+4*E_S2_m_chunk[i-i_offset,1]))/2)
        j2=j1
        m1=round(E_S2_m_chunk[i-i_offset,2])
        m2=m1
        
        # print([j1,m1])
       
        key=str(j1)+str(j2)+str(m1)+str(m2)
        if key in clebshPre.keys():
            cb=clebshPre[key]
        else:
            cb=0
        # try:
        #     cb=clebsch(j2,j3,j1,m2,m3,m1)
        # except:
        #     cb=0
            
    
        
        if abs(cb)>0:
            T_nonzero_diag_inds.append(i)
            T_Obs_diag_Js.append(j1)
            T_Obs_diag_Jms.append([j1,m1])
            T_Obs_diag_EDs.append(E_S2_m_chunk[i-i_offset,0]/nqubits)
            T_Obs_diag_raw.append(diagelements_chunk[i-i_offset]/cb)

    if len(T_nonzero_diag_inds)>0:
        result_queue.put([T_nonzero_diag_inds,T_Obs_diag_Js,T_Obs_diag_Jms,T_Obs_diag_EDs,T_Obs_diag_raw])
    
    
def OffdiagChunktask(indices, E_S2_m_chunk, offdiagelements_chunk, clebshPre, dim, nqubits, result_queue): 
    
    lock=multiprocessing.Lock()

    T_nonzero_offdiag_j_list=[]
    T_nonzero_offdiag_jm_list=[]
    indslist=[]
    T_Obs_offdiag_masked=[]
    T_Obs_offdiag_masked_nocb=[]
    # T_Obs_offdiag_raw=[]

    EX_list=[]
    EY_list=[]
    
    j_offset=indices[0]
    for i in range(dim):
        for j in indices:
            j_local=j-j_offset
            
            if i!=j:
                j1=round((-1 + np.sqrt(1+4*E_S2_m_chunk[i,1]))/2)
                j2=round((-1 + np.sqrt(1+4*E_S2_m_chunk[j,1]))/2)
                m1=round(E_S2_m_chunk[i,2])
                m2=round(E_S2_m_chunk[j,2])
                
                print([j1,m1,j2,m2])
                
    
                # cbfail=False
                
                key=str(j1)+str(j2)+str(m1)+str(m2)
                if key in clebshPre.keys():
                    cb=clebshPre[key]
                else:
                    cb=0
                
                
                # try:
                #     cb=clebsch(j2,j3,j1,m2,m3,m1)
                # except:
                #     cbfail=True
                    
                if abs(cb)>0:
  
                    T_nonzero_offdiag_j_list.append([j1,j2])
                    T_nonzero_offdiag_jm_list.append([j1,j2,m1,m2])
                    indslist.append([i,j])
                    T_Obs_offdiag_masked.append(offdiagelements_chunk[i,j_local]/cb)
                    T_Obs_offdiag_masked_nocb.append((offdiagelements_chunk[i,j_local]))
                    # T_Obs_offdiag_raw[i,j]=(offdiagelements_chunk[i,j_local]/cb)
                    # T_Obs_offdiag_RAWTEST.append(Obs_basis[i,j])
                    # keys_offdiag_RAWTEST.append(key)
                    EX_list.append(E_S2_m_chunk[i,0]/nqubits)
                    EY_list.append(E_S2_m_chunk[j,0]/nqubits)
    
    
    if len(T_nonzero_offdiag_j_list)>0:
        lock.acquire()
        result_queue.put([T_nonzero_offdiag_j_list,T_nonzero_offdiag_jm_list,indslist,T_Obs_offdiag_masked,T_Obs_offdiag_masked_nocb,EX_list,EY_list])
        lock.release()

    


def DiagChunktaskDict(indices, E_S2_m_shr, Diag_shr, clebshPre, dim, nqubits, result_queue, diagtype): 
    
    # lock=multiprocessing.Lock()

    result_dict ={}
    
    possibleJs=np.arange(0,nqubits//2 +1)
    
    for pj in possibleJs:
        result_dict[str(pj)]=[]

    existing_shm1 = shared_memory.SharedMemory(name=E_S2_m_shr)
    E_S2_m_arr = np.ndarray([dim,3], dtype=np.float64, buffer=existing_shm1.buf)
    
    
    existing_shmDiag = shared_memory.SharedMemory(name=Diag_shr)
    Diag_arr = np.ndarray([dim,1], dtype=diagtype, buffer=existing_shmDiag.buf)
    
    # j_offset=indices[0]
   
    for j in indices:
        # j_local=j-j_offset
        
        j1=round((-1 + np.sqrt(1+4*E_S2_m_arr[j,1]))/2)
        j2=j1
        m1=round(E_S2_m_arr[j,2])
        m2=m1
        
        
       
        key=str(j1)+str(j2)+str(m1)+str(m2)
        if key in clebshPre.keys():
            cb=clebshPre[key]
        else:
            cb=0
                # try:
            
            
            # try:
            #     cb=clebsch(j2,j3,j1,m2,m3,m1)
            # except:
            #     cbfail=True
            
       
        
        if abs(cb)>0:# and abs(offdiagel>0) :
            # print(cb)
  
            result_dict[str(j1)].append([E_S2_m_arr[j,0],Diag_arr[j][0]/cb])
  

    result_queue.put(result_dict)




def OffdiagChunktaskDict(indices, E_S2_m_shr, offdiagelements_chunk, clebshPre, dim, nqubits, result_queue): 
    
    # lock=multiprocessing.Lock()

    result_dict ={}
    
    possibleJs=np.arange(0,nqubits//2 +1)
    
    for pj in possibleJs:
        for pj2 in possibleJs:
            result_dict[str([pj,pj2])]=[]

    existing_shm1 = shared_memory.SharedMemory(name=E_S2_m_shr)
    E_S2_m_arr = np.ndarray([dim,3], dtype=np.float64, buffer=existing_shm1.buf)
    
    j_offset=indices[0]
    for i in range(dim):
        for j in indices:
            j_local=j-j_offset
            
            if i!=j:
                j1=round((-1 + np.sqrt(1+4*E_S2_m_arr[i,1]))/2)
                j2=round((-1 + np.sqrt(1+4*E_S2_m_arr[j,1]))/2)
                m1=round(E_S2_m_arr[i,2])
                m2=round(E_S2_m_arr[j,2])
                
                # if i%1000==0:
                #     print([j1,m1,j2,m2])
                #print([j1,m1])
                
    
                # cbfail=False
                
                key=str(j1)+str(j2)+str(m1)+str(m2)
                if key in clebshPre.keys():
                    cb=clebshPre[key]
                else:
                    cb=0
                
                
                # try:
                #     cb=clebsch(j2,j3,j1,m2,m3,m1)
                # except:
                #     cbfail=True
                
                offdiagel=offdiagelements_chunk[i,j_local]
                
                if abs(cb)>0 and abs(offdiagel>0) :
                    # print(cb)
  
                    result_dict[str([j1,j2])].append([i,j,offdiagel/cb])
  

    result_queue.put(result_dict)





    

def densityOS(energies, out, window):
    for i in range(0, len(out)):
        
        window_min= energies[i] - window/2
        window_max= energies[i] + window/2
        for j in range(0, len(energies)):
            if energies[j]>=window_min and  energies[j]<=window_max:
                out[i]=out[i]+1
            
  
def assembleEnergyVec(dim,nqubits):
    enrgy_vec_i=sp.lil_matrix((dim,dim), dtype=np.float32)
    blockind=0
    
    for s in range(nqubits//2 + 1):
        with open('.//pickles//'+str(nqubits)+'Q_HeisBlockD_S='+str(s)+'splitM.pickle', 'rb') as f:
            print('loading '+str(s))
            enrgy_vec_S = pickle.load(f)
            
            # enrgy_vec_S_total_arr=np.zeros([enrgy_vec_S[0].shape[0],enrgy_vec_S[0].shape[1]*(2*s+1)])
            enrgy_vec_S_total_arr=sp.lil_matrix((enrgy_vec_S[0].shape[0],enrgy_vec_S[0].shape[1]*(2*s+1)))
            for iii in range(len(enrgy_vec_S)):
                enrgy_vec_S_total_arr[:,enrgy_vec_S[0].shape[1]*iii:enrgy_vec_S[0].shape[1]*(iii+1)] = sp.lil_matrix(enrgy_vec_S[iii])
            
            # enrgy_vec_S=enrgy_vec_S[0]
            enrgy_vec_S_total_arr=enrgy_vec_S_total_arr.astype(np.float32)
            # enrgy_vec_S=enrgy_vec_S[0]
            
            
            rowcutoff=4000
            rowcutoffi=rowcutoff
            
            if enrgy_vec_S_total_arr.shape[1]>rowcutoff:
                steps=enrgy_vec_S_total_arr.shape[1]//rowcutoff +1
                step0=0
                for iii in range(steps):
                    
                    if step0+rowcutoff>enrgy_vec_S_total_arr.shape[1]:
                        rowcutoff=enrgy_vec_S_total_arr.shape[1]-step0
                    
                    enrgy_vec_i[:,(blockind+step0):blockind+step0+rowcutoff]=enrgy_vec_S_total_arr[:,step0:(step0+rowcutoff)]
                    step0=step0+rowcutoff
                    
                    if rowcutoff!=rowcutoffi:
                        break
                    
            else:
                enrgy_vec_i[:,blockind:blockind+enrgy_vec_S_total_arr.shape[1]]=enrgy_vec_S_total_arr
                
           
            blockind=blockind+enrgy_vec_S_total_arr.shape[1]
    # with open(str(nqubits)+'Q_EsolvedHeisDegenfix_XYZtransition_Delta'+str(Delta)+'.pickle', 'rb') as f:
    #     [enrgy_val_i, enrgy_vec_i,E_S2_m]=pickle.load(f)
    
    del enrgy_vec_S_total_arr
    return enrgy_vec_i
  
  

  
  

def assembleEnergyVecbyS(dim,nqubits,s, blockcounts):
    enrgy_vec_i=sp.lil_matrix((dim,dim), dtype=np.float32)
    blockind=0
    
    block_index=0
    
    for si in range(s+1):
            
        if si==s:
            break
        block_index+=2*si +1
            
    blockind=blockcounts[block_index]
            
    with open('.//pickles//'+str(nqubits)+'Q_HeisBlockD_S='+str(s)+'splitM.pickle', 'rb') as f:
        print('loading '+str(s))
        enrgy_vec_S = pickle.load(f)
        
    # enrgy_vec_S_total_arr=np.zeros([enrgy_vec_S[0].shape[0],enrgy_vec_S[0].shape[1]*(2*s+1)])
    enrgy_vec_S_total_arr=sp.lil_matrix((enrgy_vec_S[0].shape[0],enrgy_vec_S[0].shape[1]*(2*s+1)))
    
    for iii in range(len(enrgy_vec_S)):
        enrgy_vec_S_total_arr[:,enrgy_vec_S[0].shape[1]*iii:enrgy_vec_S[0].shape[1]*(iii+1)] = sp.lil_matrix(enrgy_vec_S[iii],dtype=np.float32)
        
    del enrgy_vec_S
    # enrgy_vec_S=enrgy_vec_S[0]
    enrgy_vec_S_total_arr=enrgy_vec_S_total_arr.astype(np.float32)
    # enrgy_vec_S=enrgy_vec_S[0]
    
    
    rowcutoff=4000
    rowcutoffi=rowcutoff
    
    if enrgy_vec_S_total_arr.shape[1]>rowcutoff:
        steps=enrgy_vec_S_total_arr.shape[1]//rowcutoff +1
        step0=0
        for iii in range(steps):
            
            if step0+rowcutoff>enrgy_vec_S_total_arr.shape[1]:
                rowcutoff=enrgy_vec_S_total_arr.shape[1]-step0
            
            enrgy_vec_i[:,(blockind+step0):blockind+step0+rowcutoff]=enrgy_vec_S_total_arr[:,step0:(step0+rowcutoff)]
            step0=step0+rowcutoff
            
            if rowcutoff!=rowcutoffi:
                break
            
    else:
        enrgy_vec_i[:,blockind:blockind+enrgy_vec_S_total_arr.shape[1]]=enrgy_vec_S_total_arr
        
   
    blockind=blockind+enrgy_vec_S_total_arr.shape[1]

    
    return enrgy_vec_i  
  

def assembleEnergyVecbySM(dim,nqubits,s,m, blockcounts):
    enrgy_vec_i=sp.lil_matrix((dim,dim), dtype=np.float32)
    blockind=0
    
    block_index=0
    
    for si in range(s+1):
            
        for mi in range(2*si+1):
            mia=mi-si
            if si==s and mia==m:
                break
            block_index+=1
            
    blockind=blockcounts[block_index]
            
    with open('.//pickles//'+str(nqubits)+'Q_HeisBlockD_S='+str(s)+'M='+str(m)+'splitMSavebyM.pickle', 'rb') as f:
        print('loading s='+str(s) +'m= '+str(m))
        enrgy_vec_S = pickle.load(f)
    print('after load, mem= '+str(psutil.virtual_memory().used/(1024**2)))
    # enrgy_vec_S_total_arr=np.zeros([enrgy_vec_S[0].shape[0],enrgy_vec_S[0].shape[1]*(2*s+1)])
    # enrgy_vec_S_total_arr=sp.lil_matrix((enrgy_vec_S[0].shape[0],enrgy_vec_S[0].shape[1]))
    
    # for iii in range(len(enrgy_vec_S)):
    #     enrgy_vec_S_total_arr[:,enrgy_vec_S[0].shape[1]*iii:enrgy_vec_S[0].shape[1]*(iii+1)] = sp.lil_matrix(enrgy_vec_S[iii],dtype=np.float32)
        
    # del enrgy_vec_S
    # enrgy_vec_S=enrgy_vec_S[0]
    
    # enrgy_vec_S=enrgy_vec_S.astype(np.float32)
    
    # enrgy_vec_S=enrgy_vec_S[0]
    
    #test just csr...
    
    rowcutoff=500
    rowcutoffi=rowcutoff
    
    if enrgy_vec_S.shape[1]>rowcutoff:
        steps=enrgy_vec_S.shape[1]//rowcutoff +1
        step0=0
        for iii in range(steps):
            
            if step0+rowcutoff>enrgy_vec_S.shape[1]:
                rowcutoff=enrgy_vec_S.shape[1]-step0
            
            enrgy_vec_i[:,(blockind+step0):blockind+step0+rowcutoff]=enrgy_vec_S[:,step0:(step0+rowcutoff)]
            step0=step0+rowcutoff
            
            if rowcutoff!=rowcutoffi:
                break
            
    else:
        enrgy_vec_i[:,blockind:blockind+enrgy_vec_S.shape[1]]=enrgy_vec_S
            
       

    print('after write to vec_i, mem= '+str(psutil.virtual_memory().used/(1024**2)))
    
    return enrgy_vec_i  
  
    
def mem_monitor_thr(timeout,n):
    while True:
        with open('.//logs//MEMLOG'+str(n)+'.txt', 'a') as f:
            f.write('\n')
            f.write('mem monitor, mem= '+str(psutil.virtual_memory().used/(1024**3))+' GB' )
        # print('mem monitor, mem= '+str(psutil.virtual_memory().used/(1024**3)))
        time.sleep(timeout)
    
def clearLog(n):
    with open('.//logs//LOG'+str(n)+'.txt', 'w') as f:
        f.write('start')
    
def writeLog(string,n):
    with open('.//logs//LOG'+str(n)+'.txt', 'a') as f:
        f.write('\n')
        f.write(str(string))
  
    
  
def writepartsOffdiagDict(offdiagdict,partnr,Obsname,maxqubits):
    
    with open('.//pickles//OffdiagDict_Q'+str(maxqubits)+'_'+Obsname+'_TEMPpart'+str(partnr)+'.pickle', 'wb') as f:
        pickle.dump(offdiagdict,f)
  
    
def collectparts_final(offdiagdict, Obsname, maxqubits, remove):
    
    partcounter=1
    files = glob.glob('.//pickles//OffdiagDict_Q'+str(maxqubits)+'_'+Obsname+'_TEMPpart*.pickle')
    for file in files:
        with open(file, 'rb') as f:
            print('loading partdict part= '+str(partcounter))
            writeLog('loading partdict part= '+str(partcounter), nqubits)
            dictpart= pickle.load(f)
            for key in dictpart.keys():
                offdiagdict[key]=offdiagdict[key] + dictpart[key]
        if remove:
            os.remove(file)
        partcounter=partcounter+1
            
    
if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="STEP3 observable projection and matrix-element statistics.")
    parser.add_argument("--nqubits", type=int, default=14, help="System size to process")
    parser.add_argument("--obs", default="ObsT10mid", help="Observable name, for example ObsT10mid")
    parser.add_argument("--processlimit", type=int, default=20, help="Maximum worker processes")
    parser.add_argument("--offdiag-chunklimit", type=int, default=1200, help="Off-diagonal chunk size")
    parser.add_argument("--remake-obs", action="store_true", default=True, help="Recompute the observable matrix")
    parser.add_argument("--use-cached-obs", action="store_false", dest="remake_obs", help="Load cached observable matrix")
    parser.add_argument("--delta", type=float, default=1.0, help="Heisenberg anisotropy")
    parser.add_argument("--random-frac", type=float, default=0.3, help="First-bond strengthening fraction")
    parser.add_argument("--memtimeout", type=float, default=15, help="Memory log interval in seconds")
    args = parser.parse_args()
    
    TSTART=time.time()
    
    processlimit=args.processlimit
    
    offdiag_chunklimit=args.offdiag_chunklimit
    
    offdiagpartsremove=False
    
    offdiagScount_feedback=False
    
    justLHSRHS=False
    
    RemakeObs=args.remake_obs
    
    OBSDDIRECT=False
    
    plt.rcParams['figure.dpi'] = 300
    
    timePerStep=15*0.001/36
    
    steps=range(28,36+1)
    
    
    Ts=[ 15*0.001]
    #Ts=np.zeros(len(steps))
    
    
    J=1
    #h=0.5
    #g=1.05
    
    #for s in range(len(steps)):
    #    Ts[s] = steps[s]*timePerStep
    
    DOSwindow=0.3
    
    prune=False
    prunefrac=0.5
    
    nqubits=args.nqubits
    Obs_name=args.obs
    memtimeout=args.memtimeout

    #nqubitsA=[6,7,8,9,10,11,12]
    
    Delta=args.delta
    
    random_frac=args.random_frac
    
    hist_size=35
    
    hist_size_gaps=50
    
    Bfield_z=0.00
    
    Bfield_y=0.00
    
    Bfield_x=0.00
    
    # S2_pick=[2]  #0,2,6,12,20
    # M_pick=[0]
    
    #E_windows=[0.03,0.05,0.075,0.1,0.15,0.2]
    
    E_window=2
    CGwindow=0.2
    
    diag_hists=np.empty([1,hist_size+1])  
    offdiag_hists=np.empty([1,hist_size+1])    
    diag_counts=np.empty([1,hist_size])  
    offdiag_counts=np.empty([1,hist_size])  
    
    
    vars_diag=0
    vars_offdiag=0
    
    vars_err_diag=0
    vars_err_offdiag=0
    
    vars_ratio=0
    
    clearLog(nqubits)
    with open('.//logs//MEMLOG'+str(nqubits)+'.txt', 'w') as f:
        f.write('start')
    memprocess = multiprocessing.Process(target=mem_monitor_thr, args=(memtimeout,nqubits)) 
    memprocess.daemon=True
    memprocess.start()
    

        
        
    rnd.seed(0)
    

        #qubits=10
    dim=2**nqubits
   

    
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
    
    sigma_plus=(1)*(x + 1j*y)
    sigma_minus=(1)*(x - 1j*y)
    
    
    sigVec=np.array([eye,x,y,z])



    
  
    with open('.//pickles//'+str(nqubits)+'Q_EsolvedHeisBlockD_Delta'+str(Delta)+'splitMSavebyM.pickle', 'rb') as f:
        [enrgy_val_i, E_S2_m] = pickle.load(f)
        
        

    if os.path.isfile('.//pickles//'+'Q='+str(nqubits)+'DOS.pickle'):
    
        with open('.//pickles//'+'Q='+str(nqubits)+'DOS.pickle', 'rb') as f:
            [densityOSall, DOSwindow] = pickle.load(f)
    else:
        
        densityOSall=[]
        S2_pick=[]
        
        for iiii in range(nqubits//2 +1):
            S2_pick.append(iiii*(iiii+1))
        
        for S2value in S2_pick:
            s= round(0.5 *(np.sqrt(4 *S2value + 1) - 1))
    
            
            S2_filtered_vec=[]
            S2_filtered_val=[]
            S2_inds=[]    
            # S2_moredata=[]
            
            for i in range(0,dim):
                if (round(E_S2_m[i,1]) == S2value) :
                    S2_filtered_val.append(E_S2_m[i,0]/nqubits)
                    # S2_inds.append(i)
                    # S2_moredata.append([E_S2_m[i,0],E_S2_m[i,1],E_S2_m[i,2]])
                    
                    #print(str([S2_vals[i],E_S2_m[i,2]])) #PRINT TEST
            if len(S2_filtered_val)>0:
                # S2_filtered_vec=np.zeros([dim,len(S2_inds)])
                # for i in range(0,len(S2_inds)):
                #         S2_filtered_vec[:,i]=np.reshape(enrgy_vec_i[:,i].toarray(),[dim,])
                
            
                
                
                S2_filtered_val=np.sort(S2_filtered_val)
        
        
                DOS_filtered=np.zeros(len(S2_filtered_val))
                 
                densityOS(S2_filtered_val, DOS_filtered, DOSwindow)
                 
                densityOSall.append([DOS_filtered,S2_filtered_val,s])
    
    
        # del(enrgy_vec_i) !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    
        maxDOS=[]
        for dos in densityOSall:
            # plt.plot(dos[1],dos[0]/DOSwindow, label=dos[2])
            maxDOS.append([max(dos[0]),dos[2]])
        # plt.xlabel('Energy')
        # plt.ylabel('DOS')
        # plt.legend()
        # plt.savefig('DOS_DOSbands_Q'+str(nqubits)+'.jpg',dpi=300)
        # plt.show()
        
        
        
        with open('.//pickles//'+'Q='+str(nqubits)+'DOS.pickle', 'wb') as f:
            pickle.dump([densityOSall, DOSwindow],f)
        
        
        
    del E_S2_m

    # enrgy_vec_i=np.array(enrgy_vec_i, dtype=np.float16)
    
    # uniqueE, countsE = np.unique(enrgy_val_i, return_counts=True)#counts the degeneracy
            
    # enrgy_val_i=enrgy_val_i.toarray()
    Esort=np.argsort(enrgy_val_i)
  
    

    
    Obs_basisA=[]
    m3s=[]
    
    OpNames=[]
    
    GlobalOutput=[]
    GlobalOutputDiag=[]
    

    
   
    
    print("start Obs")
    writeLog("start Obs", nqubits)
    
    if Obs_name=='ObsT10mid':
        
        
        
        
        j3=1
        q3=0
        m3s.append(q3)
        OpNames.append(Obs_name)
        
        if (not RemakeObs) and os.path.isfile('.//pickles//'+Obs_name+'Q='+str(nqubits)+'OperatorObsBasisSplitassembleSavebyM.pickle'):
            print('loading whole obs MKL')
            writeLog('loading whole obs MKL', nqubits)
            with open('.//pickles//'+Obs_name+'Q='+str(nqubits)+'OperatorObsBasisSplitassembleSavebyM.pickle', 'rb') as f:
                Obs_basis = pickle.load(f)
        else:
            print('making obs')
            writeLog('making obs', nqubits)
            
            with open('.//pickles//'+str(nqubits)+'Q_HeisBlockD_BlockcountsSavebyM.pickle', 'rb') as f:
                blockcounts=pickle.load(f)
            
            Obs_basis_i=sp.csr_matrix((dim,dim), dtype=np.float32)
            Obs_basis_o=(pauli_single_sp_optim(z,nqubits//2,nqubits))
            Obs_basis_o=Obs_basis_o.astype(np.float32)
            Obs_basis_o=Obs_basis_o.tocsr()
            for s in range(nqubits//2 + 1):
                for m in range(2*s+1):
                    ma=m-s
                    TSTARTdebug=time.time()
                    print('doing rhs s = '+str(s)+' m= '+str(ma))
                    writeLog('doing rhs s = '+str(s)+' m= '+str(ma), nqubits)
                    Obs_basis_p=assembleEnergyVecbySM(dim,nqubits,s,ma,blockcounts)
                    TENDdebug=time.time()
                    print('elapsed time= '+str(TENDdebug-TSTARTdebug))
                    writeLog('elapsed time= '+str(TENDdebug-TSTARTdebug), nqubits)
                    
                    
                    print('converting to fl32, mem= '+str(psutil.virtual_memory().used/(1024**2)))
                    writeLog('converting to fl32, mem= '+str(psutil.virtual_memory().used/(1024**2)), nqubits)
                    # TSTARTdebug=time.time()
                    # Obs_basis_p=Obs_basis_p.astype(np.float32)
                    # TENDdebug=time.time()
                    
                    print('elapsed time= '+str(TENDdebug-TSTARTdebug))
                    writeLog('elapsed time= '+str(TENDdebug-TSTARTdebug), nqubits)
                    print('converting to csr, mem= '+str(psutil.virtual_memory().used/(1024**2)))
                    writeLog('converting to csr, mem= '+str(psutil.virtual_memory().used/(1024**2)), nqubits)
                    TSTARTdebug=time.time()
                    Obs_basis_p=Obs_basis_p.tocsr()
                    TENDdebug=time.time()
                    
                    print('elapsed time= '+str(TENDdebug-TSTARTdebug))
                    writeLog('elapsed time= '+str(TENDdebug-TSTARTdebug), nqubits)
                    print('sorting, mem= '+str(psutil.virtual_memory().used/(1024**2)))
                    writeLog('sorting, mem= '+str(psutil.virtual_memory().used/(1024**2)), nqubits)
                    TSTARTdebug=time.time()
                    Obs_basis_p=Obs_basis_p[:,Esort]
                    TENDdebug=time.time()
                    
                    print('elapsed time= '+str(TENDdebug-TSTARTdebug))
                    writeLog('elapsed time= '+str(TENDdebug-TSTARTdebug), nqubits)
                    print('final step, mem= '+str(psutil.virtual_memory().used/(1024**2)))
                    writeLog('final step, mem= '+str(psutil.virtual_memory().used/(1024**2)), nqubits)
                    TSTARTdebug=time.time()
                    Obs_basis_i+=(Obs_basis_o@Obs_basis_p)
                    TENDdebug=time.time()
                    
                    print('elapsed time= '+str(TENDdebug-TSTARTdebug))
                    writeLog('elapsed time= '+str(TENDdebug-TSTARTdebug), nqubits)
                    print('finished final, mem= '+str(psutil.virtual_memory().used/(1024**2)))
                    writeLog('finished final, mem= '+str(psutil.virtual_memory().used/(1024**2)), nqubits)
                    del Obs_basis_p
                    
                
         
            del Obs_basis_o
            
            with open('.//pickles//'+Obs_name+'Q='+str(nqubits)+'OperatorObsBasisSplitassembleSavebyM_PartialRHS.pickle', 'wb') as f:
                pickle.dump(Obs_basis_i,f)  
            
            Obs_basis=sp.csr_matrix((dim,dim), dtype=np.float32)

            
            for s in range(nqubits//2 + 1):
                for m in range(2*s+1):
                    ma=m-s
                    print('doing lhs s = '+str(s)+' m= '+str(ma))
                    writeLog('doing lhs s = '+str(s)+' m= '+str(ma), nqubits)
                    Obs_basis_p=assembleEnergyVecbySM(dim,nqubits,s,ma,blockcounts)
                    Obs_basis_p=Obs_basis_p.astype(np.float32)
                    
                    TSTARTdebug=time.time()
                    Obs_basis_p=Obs_basis_p.tocsr()
                    Obs_basis_p=Obs_basis_p[:,Esort]
                    TENDdebug=time.time()
                    print('elapsed time csr and sort= '+str(TENDdebug-TSTARTdebug))
                    writeLog('elapsed time csr and sort= '+str(TENDdebug-TSTARTdebug), nqubits)
                    
                    TSTARTdebug=time.time()
                    Obs_basis+=Obs_basis_p
                    # Obs_basis+=sp.triu((np.conjugate(np.transpose(Obs_basis_p))@Obs_basis_i), format='csr')
                    
                    TENDdebug=time.time()
                    print('elapsed time final= '+str(TENDdebug-TSTARTdebug))
                    writeLog('elapsed time final= '+str(TENDdebug-TSTARTdebug), nqubits)
                    
                    del Obs_basis_p
                    
               
                
             
               
                #del Obs_basis_i
            with open('.//pickles//'+Obs_name+'Q='+str(nqubits)+'OperatorObsBasisSplitassembleSavebyM_PartialLHS.pickle', 'wb') as f:
                pickle.dump(Obs_basis,f)  
       
           
       # This is to terminate after writing LHS RHS, other code is bugged
            if justLHSRHS:
               sys.exit()
           
            Obs_basis=np.conjugate(np.transpose(Obs_basis))@Obs_basis_i
            del Obs_basis_i
            # Obs_basis=sp.triu(Obs_basis,format='csr')
           
            with open('.//pickles//'+Obs_name+'Q='+str(nqubits)+'OperatorObsBasisSplitassembleSavebyM.pickle', 'wb') as f:
                pickle.dump(Obs_basis,f)    
           
    
    elif Obs_name=='ObsT11mid':
        
        
            
        # J_raise=pauli_single(x+1j*y,nqubits//2,nqubits)*(-np.sqrt(2)/4)
        # J_lower=pauli_single(x-1j*y,nqubits//2,nqubits)*(-np.sqrt(2)/4)
        
        
        
        j3=1
        q3=1
        m3s.append(q3)
        OpNames.append(Obs_name)
        
        if (not RemakeObs) and os.path.isfile('.//pickles//'+Obs_name+'Q='+str(nqubits)+'OperatorObsBasisSplitassembleSavebyM.pickle'):
            print('loading whole obs MKL')
            writeLog('loading whole obs MKL', nqubits)
            with open('.//pickles//'+Obs_name+'Q='+str(nqubits)+'OperatorObsBasisSplitassembleSavebyM.pickle', 'rb') as f:
                Obs_basis = pickle.load(f)
        else:
            print('making obs')
            writeLog('making obs', nqubits)
            
            with open('.//pickles//'+str(nqubits)+'Q_HeisBlockD_BlockcountsSavebyM.pickle', 'rb') as f:
                blockcounts=pickle.load(f)
            
            Obs_basis_i=sp.csr_matrix((dim,dim), dtype=np.float32)
            Obs_basis_o=-np.sqrt(2)*(pauli_single_sp_optim(sigma_plus,nqubits//2,nqubits))
            Obs_basis_o=Obs_basis_o.astype(np.complex64)
            Obs_basis_o=Obs_basis_o.tocsr()
            for s in range(nqubits//2 + 1):
                for m in range(2*s+1):
                    ma=m-s
                    TSTARTdebug=time.time()
                    print('doing rhs s = '+str(s)+' m= '+str(ma))
                    writeLog('doing rhs s = '+str(s)+' m= '+str(ma), nqubits)
                    Obs_basis_p=assembleEnergyVecbySM(dim,nqubits,s,ma,blockcounts)
                    TENDdebug=time.time()
                    print('elapsed time= '+str(TENDdebug-TSTARTdebug))
                    writeLog('elapsed time= '+str(TENDdebug-TSTARTdebug), nqubits)
                    
                    
                    print('converting to fl32, mem= '+str(psutil.virtual_memory().used/(1024**2)))
                    writeLog('converting to fl32, mem= '+str(psutil.virtual_memory().used/(1024**2)), nqubits)
                    # TSTARTdebug=time.time()
                    # Obs_basis_p=Obs_basis_p.astype(np.float32)
                    # TENDdebug=time.time()
                    
                    print('elapsed time= '+str(TENDdebug-TSTARTdebug))
                    writeLog('elapsed time= '+str(TENDdebug-TSTARTdebug), nqubits)
                    print('converting to csr, mem= '+str(psutil.virtual_memory().used/(1024**2)))
                    writeLog('converting to csr, mem= '+str(psutil.virtual_memory().used/(1024**2)), nqubits)
                    TSTARTdebug=time.time()
                    Obs_basis_p=Obs_basis_p.tocsr()
                    TENDdebug=time.time()
                    
                    print('elapsed time= '+str(TENDdebug-TSTARTdebug))
                    writeLog('elapsed time= '+str(TENDdebug-TSTARTdebug), nqubits)
                    print('sorting, mem= '+str(psutil.virtual_memory().used/(1024**2)))
                    writeLog('sorting, mem= '+str(psutil.virtual_memory().used/(1024**2)), nqubits)
                    TSTARTdebug=time.time()
                    Obs_basis_p=Obs_basis_p[:,Esort]
                    TENDdebug=time.time()
                    
                    print('elapsed time= '+str(TENDdebug-TSTARTdebug))
                    writeLog('elapsed time= '+str(TENDdebug-TSTARTdebug), nqubits)
                    print('final step, mem= '+str(psutil.virtual_memory().used/(1024**2)))
                    writeLog('final step, mem= '+str(psutil.virtual_memory().used/(1024**2)), nqubits)
                    TSTARTdebug=time.time()
                    Obs_basis_i+=(Obs_basis_o@Obs_basis_p)
                    TENDdebug=time.time()
                    
                    print('elapsed time= '+str(TENDdebug-TSTARTdebug))
                    writeLog('elapsed time= '+str(TENDdebug-TSTARTdebug), nqubits)
                    print('finished final, mem= '+str(psutil.virtual_memory().used/(1024**2)))
                    writeLog('finished final, mem= '+str(psutil.virtual_memory().used/(1024**2)), nqubits)
                    del Obs_basis_p
                    
                
         
            del Obs_basis_o
            
            with open('.//pickles//'+Obs_name+'Q='+str(nqubits)+'OperatorObsBasisSplitassembleSavebyM_PartialRHS.pickle', 'wb') as f:
                pickle.dump(Obs_basis_i,f)  
            
            Obs_basis=sp.csr_matrix((dim,dim), dtype=np.complex64)

            
            for s in range(nqubits//2 + 1):
                for m in range(2*s+1):
                    ma=m-s
                    print('doing lhs s = '+str(s)+' m= '+str(ma))
                    writeLog('doing lhs s = '+str(s)+' m= '+str(ma), nqubits)
                    Obs_basis_p=assembleEnergyVecbySM(dim,nqubits,s,ma,blockcounts)
                    Obs_basis_p=Obs_basis_p.astype(np.complex64)
                    
                    TSTARTdebug=time.time()
                    Obs_basis_p=Obs_basis_p.tocsr()
                    Obs_basis_p=Obs_basis_p[:,Esort]
                    TENDdebug=time.time()
                    print('elapsed time csr and sort= '+str(TENDdebug-TSTARTdebug))
                    writeLog('elapsed time csr and sort= '+str(TENDdebug-TSTARTdebug), nqubits)
                    
                    TSTARTdebug=time.time()
                    Obs_basis+=Obs_basis_p
                    # Obs_basis+=sp.triu((np.conjugate(np.transpose(Obs_basis_p))@Obs_basis_i), format='csr')
                    
                    TENDdebug=time.time()
                    print('elapsed time final= '+str(TENDdebug-TSTARTdebug))
                    writeLog('elapsed time final= '+str(TENDdebug-TSTARTdebug), nqubits)
                    
                    del Obs_basis_p
                    
               
                
             
               
                #del Obs_basis_i
            with open('.//pickles//'+Obs_name+'Q='+str(nqubits)+'OperatorObsBasisSplitassembleSavebyM_PartialLHS.pickle', 'wb') as f:
                pickle.dump(Obs_basis,f)  
       
           
       # This is to terminate after writing LHS RHS, other code is bugged
            if justLHSRHS:
               sys.exit()
           
            Obs_basis=np.conjugate(np.transpose(Obs_basis))@Obs_basis_i
            del Obs_basis_i
            # Obs_basis=sp.triu(Obs_basis,format='csr')
           
            with open('.//pickles//'+Obs_name+'Q='+str(nqubits)+'OperatorObsBasisSplitassembleSavebyM.pickle', 'wb') as f:
                pickle.dump(Obs_basis,f)    




    elif Obs_name=='ObsT20mid':

        j3=2
        q3=0
        m3s.append(q3)
        OpNames.append(Obs_name)
        
        if (not RemakeObs) and os.path.isfile('.//pickles//'+Obs_name+'Q='+str(nqubits)+'OperatorObsBasisSplitassembleSavebyM.pickle'):
            print('loading whole obs MKL')
            writeLog('loading whole obs MKL', nqubits)
            with open('.//pickles//'+Obs_name+'Q='+str(nqubits)+'OperatorObsBasisSplitassembleSavebyM.pickle', 'rb') as f:
                Obs_basis = pickle.load(f)
        else:
            print('making obs')
            writeLog('making obs', nqubits)
            
            with open('.//pickles//'+str(nqubits)+'Q_HeisBlockD_BlockcountsSavebyM.pickle', 'rb') as f:
                blockcounts=pickle.load(f)
            
            Obs_basis_i=sp.csr_matrix((dim,dim), dtype=np.complex64)
            
            Obs_basis_o=(pauli_double_sp_optim(z,z,[nqubits//2,nqubits//2+1],nqubits))
            Obs_basis_o_2=-(pauli_double_sp_optim(sigma_plus,sigma_minus,[nqubits//2,nqubits//2+1],nqubits))
            Obs_basis_o_3=-(pauli_double_sp_optim(sigma_minus,sigma_plus,[nqubits//2,nqubits//2+1],nqubits))
            Obs_basis_o=Obs_basis_o+Obs_basis_o_2+Obs_basis_o_3
            
            #del Obs_basis_o_2
            #del Obs_basis_o_3
            
            
            Obs_basis_o=Obs_basis_o.astype(np.complex64)
            Obs_basis_o=Obs_basis_o.tocsr()
            
            
            if OBSDDIRECT:
               Obs_basis = assembleEnergyVec(dim,nqubits).tocsr()
               Obs_basis=Obs_basis[:,Esort]
               Obs_basis=Obs_basis.astype(np.complex64)
               Obs_basis=np.conjugate(np.transpose(Obs_basis))@Obs_basis_o@Obs_basis
            else:
                for s in range(nqubits//2 + 1):
                    for m in range(2*s+1):
                        ma=m-s
                        TSTARTdebug=time.time()
                        print('doing rhs s = '+str(s)+' m= '+str(ma))
                        writeLog('doing rhs s = '+str(s)+' m= '+str(ma), nqubits)
                        Obs_basis_p=assembleEnergyVecbySM(dim,nqubits,s,ma,blockcounts)
                        TENDdebug=time.time()
                        print('elapsed time= '+str(TENDdebug-TSTARTdebug))
                        writeLog('elapsed time= '+str(TENDdebug-TSTARTdebug), nqubits)
                        
                        
                        print('converting to fl32, mem= '+str(psutil.virtual_memory().used/(1024**2)))
                        writeLog('converting to fl32, mem= '+str(psutil.virtual_memory().used/(1024**2)), nqubits)
                        # TSTARTdebug=time.time()
                        # Obs_basis_p=Obs_basis_p.astype(np.float32)
                        # TENDdebug=time.time()
                        
                        print('elapsed time= '+str(TENDdebug-TSTARTdebug))
                        writeLog('elapsed time= '+str(TENDdebug-TSTARTdebug), nqubits)
                        print('converting to csr, mem= '+str(psutil.virtual_memory().used/(1024**2)))
                        writeLog('converting to csr, mem= '+str(psutil.virtual_memory().used/(1024**2)), nqubits)
                        TSTARTdebug=time.time()
                        Obs_basis_p=Obs_basis_p.tocsr()
                        TENDdebug=time.time()
                        
                        print('elapsed time= '+str(TENDdebug-TSTARTdebug))
                        writeLog('elapsed time= '+str(TENDdebug-TSTARTdebug), nqubits)
                        print('sorting, mem= '+str(psutil.virtual_memory().used/(1024**2)))
                        writeLog('sorting, mem= '+str(psutil.virtual_memory().used/(1024**2)), nqubits)
                        TSTARTdebug=time.time()
                        Obs_basis_p=Obs_basis_p[:,Esort]
                        TENDdebug=time.time()
                        
                        print('elapsed time= '+str(TENDdebug-TSTARTdebug))
                        writeLog('elapsed time= '+str(TENDdebug-TSTARTdebug), nqubits)
                        print('final step, mem= '+str(psutil.virtual_memory().used/(1024**2)))
                        writeLog('final step, mem= '+str(psutil.virtual_memory().used/(1024**2)), nqubits)
                        TSTARTdebug=time.time()
                        Obs_basis_i+=(Obs_basis_o@Obs_basis_p)
                        TENDdebug=time.time()
                        
                        print('elapsed time= '+str(TENDdebug-TSTARTdebug))
                        writeLog('elapsed time= '+str(TENDdebug-TSTARTdebug), nqubits)
                        print('finished final, mem= '+str(psutil.virtual_memory().used/(1024**2)))
                        writeLog('finished final, mem= '+str(psutil.virtual_memory().used/(1024**2)), nqubits)
                        del Obs_basis_p
                        
                    
             
                del Obs_basis_o
                
                with open('.//pickles//'+Obs_name+'Q='+str(nqubits)+'OperatorObsBasisSplitassembleSavebyM_PartialRHS.pickle', 'wb') as f:
                    pickle.dump(Obs_basis_i,f)  
                
                Obs_basis=sp.csr_matrix((dim,dim), dtype=np.complex64)
    
                
                for s in range(nqubits//2 + 1):
                    for m in range(2*s+1):
                        ma=m-s
                        print('doing lhs s = '+str(s)+' m= '+str(ma))
                        writeLog('doing lhs s = '+str(s)+' m= '+str(ma), nqubits)
                        Obs_basis_p=assembleEnergyVecbySM(dim,nqubits,s,ma,blockcounts)
                        Obs_basis_p=Obs_basis_p.astype(np.complex64)
                        
                        TSTARTdebug=time.time()
                        Obs_basis_p=Obs_basis_p.tocsr()
                        Obs_basis_p=Obs_basis_p[:,Esort]
                        TENDdebug=time.time()
                        print('elapsed time csr and sort= '+str(TENDdebug-TSTARTdebug))
                        writeLog('elapsed time csr and sort= '+str(TENDdebug-TSTARTdebug), nqubits)
                        
                        TSTARTdebug=time.time()
                        Obs_basis+=Obs_basis_p
                        # Obs_basis+=sp.triu((np.conjugate(np.transpose(Obs_basis_p))@Obs_basis_i), format='csr')
                        
                        TENDdebug=time.time()
                        print('elapsed time final= '+str(TENDdebug-TSTARTdebug))
                        writeLog('elapsed time final= '+str(TENDdebug-TSTARTdebug), nqubits)
                        
                        del Obs_basis_p
                        
                   
                
             
               
                #del Obs_basis_i
                with open('.//pickles//'+Obs_name+'Q='+str(nqubits)+'OperatorObsBasisSplitassembleSavebyM_PartialLHS.pickle', 'wb') as f:
                    pickle.dump(Obs_basis,f)  
           
           
       # This is to terminate after writing LHS RHS, other code is bugged
                if justLHSRHS:
                   sys.exit()
               
                Obs_basis=np.conjugate(np.transpose(Obs_basis))@Obs_basis_i
                del Obs_basis_i
                # Obs_basis=sp.triu(Obs_basis,format='csr')
           
            with open('.//pickles//'+Obs_name+'Q='+str(nqubits)+'OperatorObsBasisSplitassembleSavebyM.pickle', 'wb') as f:
                pickle.dump(Obs_basis,f)   
        
       

    
    
    
    print('Done Obs')
    writeLog('Done Obs', nqubits)
    
    with open('.//pickles//'+str(nqubits)+'Q_EsolvedHeisBlockD_Delta'+str(Delta)+'splitMSavebyM.pickle', 'rb') as f:
        [enrgy_val_i, E_S2_m] = pickle.load(f)
        
    Esort=np.argsort(enrgy_val_i)
    enrgy_val_i=enrgy_val_i[Esort]
    
    E_S2_m=E_S2_m[Esort,:]
    

    
    E_mean=np.mean(enrgy_val_i)
   
   
    E_mean=np.mean(enrgy_val_i)
    E_std=np.std(enrgy_val_i)
    # Obs_basis=Obs_basis.astype(np.float32)
    # Obs_basis=sp.csc_matrix(Obs_basis)
    # with open(str(nqubits)+'Q_Obs_'+Obs_name+'.pickle', 'wb') as f:
    #     pickle.dump(sp.csc_matrix(Obs_basis),f)
    
    Obs_basis=Obs_basis.astype(np.float32)
    
    for zzz in range(1):
        
        
        # Obs_basis= Obs_basisA[zzz].toarray()
    
        # Obs_basis= Obs_basisA[zzz]
        clebshPre = clebshPrecalc(nqubits, j3, m3s[zzz])
        
        clebshPreTEST = clebshPrecalcTEST(nqubits, j3, m3s[zzz])
        
        E_density=np.zeros(len(enrgy_val_i))
        
        # for i in range(0,len(enrgy_val_i)):
        #     E_density[i]=enrgy_val_i[i]/nqubits
        
        E_density=  enrgy_val_i/nqubits
        
     
        
        
        Obs_diag=np.zeros(dim)
        # Obs_offdiag=np.zeros([dim,dim])
       
        Obs_diag_raw=np.zeros(dim) 
        
        
       #Problem here...
        #Obs_basis=Obs_basis.toarray() 
       
        Obs_diag_raw=Obs_basis.diagonal()
        
       
        
        #PLUG IN TFIM AND CHECK SCATTER3D
        
        
        Obs_diag_global=np.zeros(len(Obs_diag_raw))
       
        
        Obs_diag_global=Obs_basis.diagonal()
        
        # del(Obs_basis)
    
        plt.scatter(E_density,Obs_diag_global)
        title='Q='+str(nqubits)+' '+Obs_name+' Diagonal element global'+'_transition_Delta'+str(Delta)
        plt.title(title)
        plt.xlabel('Energy density')
        plt.ylabel('Diagonal element')
        plt.savefig('Heis_'+Obs_name+'//'+title+'.jpg',dpi=300)
        plt.show()
    
        with open('Heis_'+OpNames[zzz]+'//'+'pickles//'+title+'Ladder.pickle', 'wb') as f:
            pickle.dump([E_density,Obs_diag_global],f)  
     

        
        Xaxis_focus=E_density
        
        
        
        
        


        
        #Xaxis_focus=np.reshape(Xaxis_focus,Xaxis_focus.shape[0])
        
        Obs_diag_raw=np.array(Obs_diag_raw)
        Obs_diag_raw=np.reshape(Obs_diag_raw,Obs_diag_raw.shape[0])
        
        fitdiag = scipy.optimize.curve_fit(cfitlin, Xaxis_focus ,Obs_diag_raw )
        
        diagtrend= fitdiag[0][0]*Xaxis_focus+fitdiag[0][1]
    
    
        
        Obs_minus_trend=Obs_diag_raw-diagtrend
        
        
        Obs_diag=(Obs_minus_trend)
  
            
            
        # Obs_offdiag=np.array(Obs_offdiag)
        Obs_diag=np.array(Obs_diag)
        
        Obs_diag=np.real(Obs_diag)
        # Obs_offdiag=np.real(Obs_offdiag)
       
        
        try:
            counts, bins = np.histogram(Obs_diag,hist_size)
            bins=bins+(bins[1]-bins[0])/2
        except:
            counts=0
            bins=0
        
        diag_hists[:]=bins
        diag_counts[:]=counts
        
    
        
        T_Obs_diag_raw=[]
        T_Obs_diag_Js=[]
        T_Obs_diag_Jms=[]
        T_Obs_diag_EDs=[]
        T_nonzero_diag_inds=[]
        

            
        if 'shm1' not in locals():
            shm1 = shared_memory.SharedMemory(create=True, size=E_S2_m.nbytes, name='E_S2_m_SHARED')
            E_S2_m_SHARED = np.ndarray(E_S2_m.shape, dtype=E_S2_m.dtype, buffer=shm1.buf)
            E_S2_m_SHARED[:] = E_S2_m[:]  # Copy the original data into shared memory
        else:
            shm1.close()
            shm1.unlink()
            time.sleep(10)
            shm1 = shared_memory.SharedMemory(create=True, size=E_S2_m.nbytes, name='E_S2_m_SHARED')
            E_S2_m_SHARED = np.ndarray(E_S2_m.shape, dtype=E_S2_m.dtype, buffer=shm1.buf)
            E_S2_m_SHARED[:] = E_S2_m[:]  # Copy the original data into shared memory
                    
        
        if 'shmDiag' not in locals():
            shmDiag = shared_memory.SharedMemory(create=True, size=Obs_diag_raw.nbytes, name='Obs_diag_raw_SHARED')
            Obs_diag_raw_SHARED = np.ndarray(Obs_diag_raw.shape, dtype=Obs_diag_raw.dtype, buffer=shmDiag.buf)
            Obs_diag_raw_SHARED[:] = Obs_diag_raw[:]  # Copy the original data into shared memory
            
            diagtype=Obs_diag_raw.dtype
            
        else:
            shmDiag.close()
            shmDiag.unlink()
            time.sleep(10)
            shmDiag = shared_memory.SharedMemory(create=True, size=Obs_diag_raw.nbytes, name='Obs_diag_raw_SHARED')
            Obs_diag_raw_SHARED = np.ndarray(Obs_diag_raw.shape, dtype=Obs_diag_raw.dtype, buffer=shmDiag.buf)
            Obs_diag_raw_SHARED[:] = Obs_diag_raw[:]  # Copy the original data into shared memory

            diagtype=Obs_diag_raw.dtype
        
        
        
        
        result_dictDiag={}
        
        possibleJs=np.arange(0,nqubits//2 +1)
        
        for pj in possibleJs:
            result_dictDiag[str(pj)]=[]
            
            
            
            
            
        
        with multiprocessing.Manager() as manager:
            
            chunklimit=1000000000
            num_processes = processlimit#1*multiprocessing.cpu_count()

                
            started_processes=0
            total_processes=num_processes  
           
            
            # result_queue = QQueue()
            chunk_size = (dim) // total_processes
            
            while chunk_size>chunklimit:
                total_processes=total_processes*2
                chunk_size = (dim) // total_processes
            
            print('MT1 total processes '+str(total_processes))
            writeLog('MT1 total processes '+str(total_processes), nqubits)


            while started_processes<total_processes:
                running_processes=0
                processes = []
                result_queues=[]
                for i in range(num_processes):
                    result_queues.append(manager.Queue())
                    start = i * chunk_size
                    end = start + chunk_size
                    if started_processes == total_processes - 1:
                        end = dim
                        
                    indices_chunk = np.arange(start, end )
                    
                  
                    process = multiprocessing.Process(target=DiagChunktaskDict, args=(indices_chunk,'E_S2_m_SHARED', 'Obs_diag_raw_SHARED', clebshPre, dim, nqubits,  result_queues[i],diagtype ))
                    process.daemon=True
                    process.start()
                    print('started process '+str(started_processes))
                    writeLog('started process '+str(started_processes), nqubits)
                    processes.append(process)
                    started_processes=started_processes+1
                    running_processes=running_processes+1
            
                processcount=0
                while processcount<running_processes:
                    if processes[processcount].exitcode==0 or processes[processcount].exitcode==1:
                        process.join()
                        processcount=processcount+1
                        print('MT 1 process joined')
                        writeLog('MT 1 process joined', nqubits)
                    else:
                        time.sleep(1)

                print('MT 1  process joined')
                writeLog('MT 1 process joined', nqubits)
                for result_queue in result_queues:
                    while result_queue.qsize()>0:
                        tempdict=result_queue.get()
                        for key in tempdict.keys():
                            result_dictDiag[key]=result_dictDiag[key] + tempdict[key]
                
                
     
                # for process in processes:
                #     process.terminate()
            
            
                # print(A)
            print('MT 1 all process joined')
            writeLog('MT 1 all process joined', nqubits)
        
        actual_j=[]
        
        Diagvals=[]
        keynames=[]
        
        for key in result_dictDiag.keys():
            JJlength=len(result_dictDiag[key])
            if JJlength>0:
                actual_j.append(key)
                # Xvals=np.zeros(JJlength)
                # Zvals=np.zeros(JJlength)
                # valind=0
                valarr=np.array(result_dictDiag[key])
                Xvals=valarr[:,0]
                Zvals=valarr[:,1]
                # for val in result_dictDiag[key]:
                # Xvals[valind]=val[0]
                # Zvals[valind]=val[1]
                # valind+=1
                
                Diagvals.append(Zvals)
                keynames.append(key)
                plt.scatter(Xvals,Zvals,label='s='+key)
                
                with open('Heis_'+OpNames[zzz]+'//'+'pickles//'+'Q='+str(nqubits)+'T_Obs_diag_filterJ='+key+'_Delta='+str(Delta)+'Ladder.pickle', 'wb') as f:
                    pickle.dump([Xvals,Zvals],f)    
              
                
        title ='Q='+str(nqubits)+' '+str(Obs_name)+ 'scatter Diagonal absT elements global by j'+'_transition_Delta'+str(Delta)
        plt.title(title)
        plt.xlabel('Energy density')
        plt.ylabel('Matrix element')
        plt.legend()
        plt.savefig('Heis_'+Obs_name+'//'+title+'.jpg',dpi=300) 
        plt.show()
                    
        
        

        # print('MT 1 serial')
        for iii in range(len(Diagvals)):
            
            plt.hist(Diagvals[iii],50)
            title ='Q='+str(nqubits)+' '+str(OpNames[zzz])+ 'Histogram Diagonal absT elements j='+keynames[iii]
            plt.title(title)
            plt.xlabel('Matrix element')
            plt.ylabel('Count')
            plt.savefig('Heis_'+OpNames[zzz]+'//'+title+'Ladder.jpg',dpi=300)
            plt.show(block = False)
    
    
    
        with open('Heis_'+OpNames[zzz]+'//'+'pickles//'+'Q='+str(nqubits)+'T_Obs_diag_Js'+'_Delta='+str(Delta)+'Ladder.pickle', 'wb') as f:
            pickle.dump([list(set((actual_j)))],f)   
        
            
            
        title ='Q='+str(nqubits)+' '+str(OpNames[zzz])+ 'scatter Diagonal absT elements global by j'+'_transition_Delta'+str(Delta)
        plt.title(title)
        plt.xlabel('Energy density')
        plt.ylabel('Matrix element')
        plt.legend()
        plt.savefig('Heis_'+OpNames[zzz]+'//'+title+'Ladder.jpg',dpi=300) 
        plt.show(block = False)
        
    
        
        for j in list(set((T_Obs_diag_Js))):
                T_Obs_diag_filterJ=[]
                Xaxis_J=[]
                for i in range(0,len(T_Obs_diag_raw)):
                    if T_Obs_diag_Js[i]==j:
                        T_Obs_diag_filterJ.append(T_Obs_diag_raw[i])
                        Xaxis_J.append(T_Obs_diag_EDs[i])
        
                Xaxis_J=np.array(Xaxis_J)
                T_Obs_diag_filterJ=np.array(T_Obs_diag_filterJ)
                try:
                    fitdiagJ = scipy.optimize.curve_fit(cfitlin, Xaxis_J ,T_Obs_diag_filterJ )
                    
                    diagtrend= fitdiagJ[0][0]*Xaxis_J+fitdiagJ[0][1]
                    
                    T_Obs_diag_filterJ=T_Obs_diag_filterJ-diagtrend
                    
                    counts, bins = np.histogram(T_Obs_diag_filterJ,50)
                    bins=bins+(bins[1]-bins[0])/2
                   
                    
                    
                    plt.hist(T_Obs_diag_filterJ,50)
                    try:
                        poptdiagJn=scipy.optimize.curve_fit(cfitNorm,  bins[0:-1], counts,p0=[max(counts), 0.0, 0.0006],maxfev=5000)
                        plt.plot(bins[0:-1],  poptdiagJn[0][0] *  np.exp(-((bins[0:-1] - poptdiagJn[0][1])**2)/poptdiagJn[0][2]), label='var='+str((round(poptdiagJn[0][2],4))))
                    except:
                        print('Skip Gaussian fit')
                        
                    title ='Q='+str(nqubits)+' '+str(OpNames[zzz])+ 'Histogram Diagonal absT elements j=' +str(j)+'_transition_Delta'+str(Delta)
                    plt.title(title)
                    plt.xlabel('Energy density')
                    plt.ylabel('Matrix element')
                    plt.legend()
                    plt.savefig('Heis_'+OpNames[zzz]+'//'+title+'Ladder.jpg',dpi=300) 
                    plt.show(block = False)
                except:
                    pass
    
    
        del T_Obs_diag_raw
        del result_dictDiag
        
        T_nonzero_offdiag_j_list=[]
        T_nonzero_offdiag_jm_list=[]
        indslist=[]
        T_Obs_offdiag_masked=[]
        EX_list=[]
        EY_list=[]
        
        T_Obs_offdiag_masked_nocb=[]
        T_Obs_offdiag_RAWTEST=[]
        keys_offdiag_RAWTEST=[]




        # shmOffDiag = shared_memory.SharedMemory(create=True, size=Obs_basis.nbytes, name='Obs_offdiag_SHARED')
        # Obs_offdiag_SHARED = np.ndarray(Obs_basis.shape, dtype=Obs_basis.dtype, buffer=shmOffDiag.buf)
        # Obs_offdiag_SHARED[:] = Obs_basis[:]  # Copy the original data into shared memory


        print('MT 3')
        writeLog('MT 3', nqubits)
        
        
        
        
       
        
        
        j1j2list=[]
        possibleJs=np.arange(0,nqubits//2 +1)
        


        

        with multiprocessing.Manager() as manager:
            
            
            num_processes = processlimit#1*multiprocessing.cpu_count()

                
            started_processes=0
            total_processes=num_processes  
           
            
            # result_queue = QQueue()
            chunk_size = (dim) // total_processes
            
            while chunk_size>offdiag_chunklimit:
                total_processes=total_processes + processlimit
                chunk_size = (dim) // total_processes
            
            print('MT3 total processes '+str(total_processes))
            writeLog('MT3 total processes '+str(total_processes), nqubits)

            MT3batchcount=0
            while started_processes<total_processes:
                running_processes=0
                processes = []
                result_queues=[]
                
                result_dict={}
                for pj in possibleJs:
                    for pj2 in possibleJs:
                        result_dict[str([pj,pj2])]=[]
                
                for i in range(num_processes):
                    result_queues.append(manager.Queue())
                    start = (i+num_processes*MT3batchcount) * chunk_size
                    end = start + chunk_size
                    if started_processes == total_processes - 1:
                        end = dim
                    
               
                    
                    indices_chunk = np.arange(start, end )
                    offdiagelements_chunk = Obs_basis[:,start:end] #vertical strips
                  
                    process = multiprocessing.Process(target=OffdiagChunktaskDict, args=(indices_chunk,'E_S2_m_SHARED', offdiagelements_chunk, clebshPre, dim, nqubits,  result_queues[i]))
                    process.daemon=True
                    process.start()
                    print('started process '+str(started_processes))
                    writeLog('started process '+str(started_processes), nqubits)
                    processes.append(process)
                    started_processes=started_processes+1
                    running_processes=running_processes+1
            
                processcount=0
                while processcount<running_processes:
                    if processes[processcount].exitcode==0 or processes[processcount].exitcode==1:
                        processes[processcount].join()
                        processcount=processcount+1
                        print('MT 3 process joined')
                        writeLog('MT 3 process joined', nqubits)
                    else:
                        time.sleep(1)

                print('MT 3  process batch joined')
                writeLog('MT 3 process batch joined', nqubits)
                
                
                
                for result_queue in result_queues:
                    while result_queue.qsize()>0:
                        tempdict=result_queue.get()
                        for key in tempdict.keys():
                            result_dict[key]=result_dict[key] + tempdict[key]
                
                
                if offdiagScount_feedback:
                    for key in result_dict.keys():
                        print(key)
                        print(len(result_dict[key]))
                
                
                
                for process in processes:
                    process.terminate()
            
                writepartsOffdiagDict(result_dict,MT3batchcount,OpNames[zzz],nqubits)
            
                MT3batchcount=MT3batchcount+1
                # print(A)
            print('MT 3 all process joined')
            writeLog('all MT 3 process joined', nqubits)


        #Ed_local=E_S2_m[:,0]/nqubits
                
        
        print('collecting offdiag dict parts')
        writeLog('collecting offdiag dict parts', nqubits)
        
        
        del Obs_basis
        
        if MT3batchcount==1:
            pass
        else:
            result_dict={}
            for pj in possibleJs:
                for pj2 in possibleJs:
                    result_dict[str([pj,pj2])]=[]
            
            collectparts_final(result_dict, OpNames[zzz], nqubits, offdiagpartsremove)
            

    
        unique_jj = [list(x) for x in set(tuple(x) for x in T_nonzero_offdiag_j_list)]
        
        with open('Heis_'+Obs_name+'\\Q='+str(nqubits)+'jjs_Delta='+str(Delta)+'.pickle', 'wb') as f:
            pickle.dump(unique_jj,f)  
        # unique_jjmm = [list(x) for x in set(tuple(x) for x in T_nonzero_offdiag_jm_list)]
        
    
   

        omegacut_axis_G=[]
        omegacut_G=[]
        
        actual_jj=[]
    

        # replace MT4 ST
        
        usedkeys=[]
        
        for key in result_dict.keys():
            JJlength=len(result_dict[key])
            keynum = ast.literal_eval(key)
            keynumrev=[keynum[1],keynum[0]]
            keynumrevstr=str(keynumrev)
            
            if JJlength>0 and keynum not in usedkeys:
                
              
                
                actual_jj.append(key)
                # Xvals=np.zeros(JJlength)
                # Yvals=np.zeros(JJlength)
                # Zvals=np.zeros(JJlength)
                # valind=0
                vallist= result_dict[key]
                Xinds= [sublist[0] for sublist in vallist]
                Yinds= [sublist[1] for sublist in vallist]
                Zvals= [sublist[2] for sublist in vallist]
                # for val in result_dict[key]:
                Xvals=E_S2_m_SHARED[Xinds,0]
                Yvals=E_S2_m_SHARED[Yinds,0]
                #Zvals=valarr[:,2]
                # valind+=1
                
                if  False:#keynum[0]!=keynum[1]:
                    
                    # Xvals2=np.zeros(JJlength)
                    # Yvals2=np.zeros(JJlength)
                    # Zvals2=np.zeros(JJlength)
                    # valind=0
                    vallist= result_dict[keynumrevstr]
                    Xinds= [sublist[0] for sublist in vallist]
                    Yinds= [sublist[1] for sublist in vallist]
                    Zvals2= [sublist[2] for sublist in vallist]
                    if len(Zvals)>0:
                    # for val in result_dict[keynumrevstr]:
                        Xvals2=E_S2_m_SHARED[Xinds,0]
                        Yvals2=E_S2_m_SHARED[Yinds,0]
                        #Zvals2=valarr[:,2]
                            # valind+=1
                    
                        Xvals=np.append(Xvals,Xvals2)
                        Yvals=np.append(Yvals,Yvals2)
                        Zvals=np.append(Zvals,Zvals2)
                    
                    usedkeys.append(keynum)
                    usedkeys.append(keynumrev)
                    
                    Xvals2=Yvals
                    Yvals2=Xvals
                    Zvals2=-Zvals
                    
                    Xvals=np.append(Xvals,Xvals2)
                    Yvals=np.append(Yvals,Yvals2)
                    Zvals=np.append(Zvals,Zvals2)
                
                
                
                
                
                plt.hist(Zvals,50)
                counts, bins = np.histogram(Zvals,50)
                bins=bins+(bins[1]-bins[0])/2
                try:
                    poptdiagMn=scipy.optimize.curve_fit(cfitNorm,  bins[0:-1], counts,p0=[max(counts), 0.0, 0.0006],maxfev=5000)
                    plt.plot(bins[0:-1],  poptdiagMn[0][0] *  np.exp(-((bins[0:-1] - poptdiagMn[0][1])**2)/poptdiagMn[0][2]), label='var='+str((round(poptdiagMn[0][2],4))))
                except:
                    print('Skip Gaussian fit')
                title ='Q='+str(nqubits)+' '+str(Obs_name)+ 'Histogram offdiagonal elements s=' +str(key)+'_transition_Delta'+str(Delta)
                plt.title(title)
                plt.xlabel('Matrix element')
                plt.ylabel('Count')
                plt.savefig('Heis_'+Obs_name+'//'+title+'.jpg',dpi=300) 
                plt.show()
                
                with open('Heis_'+Obs_name+'//'+'pickles//'+title+'.pickle', 'wb') as f:
                    pickle.dump([Xvals, Yvals, Zvals],f)
                
                
                
                # fig = plt.figure(figsize=(12, 12))
                # ax = fig.add_subplot(projection='3d')
              
              
                # ax.scatter3D(Xvals, Yvals, Zvals ,c=abs(np.array(Zvals)), cmap='hot')
                # title ='Q='+str(nqubits)+' '+str(Obs_name)+ 'Scatter offdiagonal  elements s=' +str(key)+'_transition_Delta'+str(Delta)
                # plt.title(title)
                # plt.xlabel('Ed')
                # plt.ylabel('Ed')
                # plt.savefig('Heis_'+Obs_name+'\\'+title+'.jpg',dpi=300) 
                # plt.show()
                    
                usedkeys.append(keynum)
            
  
# shm1.close()
# del shm1
# shmDiag.close()
# del shmDiag
# del E_S2_m_SHARED
# del Obs_diag_raw_SHARED

            #windowed
  
