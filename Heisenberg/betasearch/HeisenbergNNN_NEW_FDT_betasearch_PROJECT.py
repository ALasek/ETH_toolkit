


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



J=1

hbar=1
# stateS=3

# stateMSdiff=0


beta_target=0.0
mu_target=0

    
nqubits=14

checkrange=50




# omega_resolution=45



# Obs2_name='ObsT10mid'
q=0
k=1

s0choose=-1

statem=0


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

smoothingparam=int(10*nqubits/8)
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

sigVec=np.array([eye,x,y,z])




   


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

for iiii in range(nqubits//2 +1):
    S2_pick.append(iiii*(iiii+1))
    


x_tot=sp.csc_matrix(pauli_sum(x/2,nqubits))
y_tot=sp.csc_matrix(pauli_sum(y/2,nqubits))
z_tot=sp.csc_matrix(pauli_sum(z/2,nqubits))
            
            
            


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
    

# with open('.//pickles//'+Obs1_name+'Q='+str(nqubits)+'OperatorObsBasisSplitassembleSavebyM.pickle', 'rb') as f:
#     Obs_basis = pickle.load(f)   




Heff=Heff.astype(np.float32)


if os.path.isfile('.//pickles//'+str(nqubits)+'Soperator.pickle'):
    with open('.//pickles//'+str(nqubits)+'Soperator.pickle', 'rb') as f:
        S = pickle.load(f)

# S2=x_tot@x_tot+y_tot@y_tot+z_tot@z_tot
#project on S sunspace

SvalsA=[0,1,2,3,4,5,6,7]

# SvalsA=[2]

Uouts=[]
Souts=[]
S2outs=[]

U_posts=[]



for Svals in SvalsA:
    
    Sprojector=sp.csc_array((dim,dim))
    for mvals in range(-int(Svals),int(Svals)+1,1):
        
  
        with open('.//pickles//'+str(nqubits)+'Q_HeisBlockD_S='+str(int(Svals))+'M='+str(mvals)+'splitMSavebyM.pickle', 'rb') as f:
            psisout = pickle.load(f)
            
        # for psiind in range(psisout.shape[1]):
        #     psi=psisout[:,psiind]
            # Sprojector += psi @ psi.T
            # Sprojector=Sprojector+np.outer((psi),np.transpose(psi))[0][0]
        Sprojector += np.einsum('ik,jk->ij', psisout.toarray(), psisout.toarray())
            
        # weights=np.ones((dim,1))
        # Sprojector = np.einsum('ij,ik,i->jk', np.conjugate(psisout), psisout)  
        

            
   

    
    # Sprojector=np.outer(psis_project_new,psis_project_new)
    
    Heff_projected=np.transpose(Sprojector)@Heff@Sprojector
    
    S_projected=np.transpose(Sprojector)@S@Sprojector
    
    # S2_projected=np.transpose(Sprojector)@S2@Sprojector
    
    rho_NATS=sp.linalg.expm(-beta_target*(Heff_projected))
    
    rho_NATS_postproject=Sprojector@(sp.linalg.expm(-beta_target*(Heff)))@Sprojector
    rho_NATS_postproject=rho_NATS_postproject/rho_NATS_postproject.diagonal().sum()
    
    Z=rho_NATS.diagonal().sum()
    
    

    
    
    rho_NATS=rho_NATS/Z
    
    U=(Heff_projected@rho_NATS).diagonal().sum()
    U_post=(Heff@rho_NATS_postproject).diagonal().sum()
    U_posts.append(U_post)
    
    S_p=(S_projected@rho_NATS).diagonal().sum()
    S_post=(S@rho_NATS_postproject).diagonal().sum()
    
    # S2_p=(S2_projected@rho_NATS).diagonal().sum()
    # S2_post=(S2@rho_NATS_postproject).diagonal().sum()
    # S2_post2=(S2_projected@rho_NATS_postproject).diagonal().sum()
    
    Uouts.append(U)
    Souts.append(S_p)
    # S2outs.append(S2_post)

plt.plot(SvalsA,U_posts)

# S_Z=(z_tot@rho_NATS).diagonal().sum()




# eigenstate_E=-0.06403889883092417

# if mu_target==0:
#     w_C = scipy.optimize.fmin_slsqp(F_C, np.array([-0.0001]))
# else:
#     w_GC = scipy.optimize.fmin_slsqp(F_GC, np.array([0,0]))
        

# with open('.//pickles//'+str(nqubits)+'Q_HeisBlockD_BlockcountsSavebyM.pickle', 'rb') as f:
#     blockcounts = pickle.load(f)

# with open('.//pickles//'+str(nqubits)+'Q_HeisBlockD_S='+str(int(s0))+'M='+str(statem)+'splitMSavebyM.pickle', 'rb') as f:
#     psisout = pickle.load(f)


# s0=int(s0)

# Esort_sort=np.argsort(Esort)

# indunsort=np.where(Esort_sort==eigenstate_index)[0]

# indexblock=-1

# for si  in range(0,s0+1):
#     if si != s0:
#         indexblock=indexblock+(2*si+1) 
#     else:
#         indexblock=indexblock+ (2*si+1 -(s0)+statem)

# eigenstate_vec=psisout[:,indunsort[0]-blockcounts[indexblock]].toarray()

# eigenstate_vec=eigenstate_vec.reshape([dim])


    
