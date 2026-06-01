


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
import argparse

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

parser = argparse.ArgumentParser(description="Find beta and spin chemical potential gamma(S) for SAB inputs.")
parser.add_argument("--nqubits", type=int, default=12, help="System size to process")
parser.add_argument("--betas", nargs="+", type=float, default=[0.0], help="Beta values to scan")
parser.add_argument("--target-s", nargs="+", type=int, default=None, help="Target S sectors; defaults to 1..N/2-1")
parser.add_argument("--gamma-guess", type=float, default=0.07, help="Initial gamma guess")
parser.add_argument("--just-s-operator", action="store_true", help="Only build/cache the total-S operator where supported")
args, _unknown = parser.parse_known_args()

#10=60s
#12=

nqubits=args.nqubits

justSop=args.just_s_operator

targetSs = np.array(args.target_s) if args.target_s is not None else np.arange(1, nqubits//2 )

# targetSs = np.arange(2, nqubits//2 )

betas=args.betas

# targetSs=[1,2,3,4]
# targetSs=[0,1,2,3]

#est for 12

# gamma2=x

# gamma1=x

# gamma0=x

#est for 10

gamma2=args.gamma_guess

# gamma1=x

# gamma0=x


#est for 8

gamma2=-0.2

gamma1=1.13

gamma0=35


betasOut=np.zeros([len(betas),len(targetSs),2])

thermalsOut=np.zeros([len(betas),len(targetSs),2])

# EsLaplace=[10.751157760000002,0.0, -10.055564890000001] #-0.2

# EsLaplace=[0.0]

# EsLaplace=[0.0] #-0.2

mu_target=0

    

method='thermal'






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


with open('.//pickles//'+str(nqubits)+'Q_HeisBlockD_BlockcountsSavebyM.pickle', 'rb') as f:
    blockcounts = pickle.load(f)
    
validS=(np.arange(0,nqubits//2+0.01,1))

validS=validS.astype(int)

psisall=np.zeros([dim,dim])
# psisall=sp.csr_matrix(psisall)
psi_i=0

start_time = time.time()

if os.path.isfile('.//pickles//'+str(nqubits)+'Soperator.pickle'):
    with open('.//pickles//'+str(nqubits)+'Soperator.pickle', 'rb') as f:
        S = pickle.load(f)
else:

    for s0 in validS:
        for m0 in np.arange(-s0,s0+0.01):
            
            m0=int(m0)
            
            with open('.//pickles//'+str(nqubits)+'Q_HeisBlockD_S='+str(int(s0))+'M='+str(m0)+'splitMSavebyM.pickle', 'rb') as f:
                psisout = pickle.load(f)
                
            for psiind in range(psisout.shape[1]):
                psi=(psisout[:,psiind].toarray()).ravel()
                psisall[:,psi_i]=psi
                psi_i+=1
    
    
    psisall=psisall[:,Esort]
    
    
    print('done step 1 S')
    
    S=np.zeros(dim)
    
    #87 s
    weights = np.round(0.5 * (np.sqrt(4 * E_S2_m[:, 1] + 1) - 1)).astype(int)
    S = np.einsum('ij,ik,i->jk', np.conjugate(psisall), psisall, weights)    
    
    
    # for linei in (range(dim)):
    #     psi=psisall[:,linei]
    #     S=S+  round(0.5 *(np.sqrt(4 *E_S2_m[linei,1] + 1) - 1))   *np.outer(np.conjugate(psi),(psi))
    
    
    
    print('done step 2 S')

    end_time = time.time()
    
    print(end_time-start_time)
    
    with open('.//pickles//'+str(nqubits)+'Soperator.pickle', 'wb') as f:
        pickle.dump(S,f)

if justSop:
    sys.exit()

E_mean=np.mean(enrgy_val_i)
E_std=np.std(enrgy_val_i)


GOEfits=[]

densityOSall=[]


with open('.//pickles//'+'Q='+str(nqubits)+'DOS.pickle', 'rb') as f:
    [densityOSall, DOSwindow] = pickle.load(f)
# del(enrgy_vec)

    
# S_pick=[]

# for iiii in range(nqubits//2 +1):
#     S_pick.append(iiii*(iiii+1))
    


Heff=sp.csc_matrix((dim,dim),dtype=np.float32)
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


Es=np.zeros(len(betas))

Ss=np.zeros(len(betas))

i=0


Heff=Heff.astype(np.float32)

start_time = time.time()


S=S.astype(np.float32)


for [bi,beta_target] in enumerate(betas):
    
    for [si,targetS] in enumerate(targetSs):

        print('doing beta= '+str(beta_target) +'targetS= '+str(targetS))
        
        if method == 'thermal':
            
            
            # solution = root_scalar(findGamma, 
            #           bracket=[60, -0.8],
            #           args=(beta_target,targetS),
            #           method='brentq')  # or 'bisect'

            # targetGamma_solution = solution.root
            
            
            
            # targetGamma_solution = fsolve(findGamma, GammaGuess[si],args=(beta_target, targetS))[0]
            if targetS==0:
                gammaGuess=100.0
            else:
                gammaGuess=0.0
                

            targetGamma_solution = fsolve(findGamma,gammaGuess,args=(beta_target, targetS))[0] #no guess
            
            
        
            rho_NATS=sp.linalg.expm(-beta_target*(Heff) - targetGamma_solution*S)
            
            
            Z=rho_NATS.diagonal().sum()
            
            
            # Z_alt=0
            
            
            
            rho_NATS=rho_NATS/Z
            
            U=(Heff@rho_NATS).diagonal().sum()
            
            # S_v=(S@rho_NATS).diagonal().sum()
            
            # # S_Z=(z_tot@rho_NATS).diagonal().sum()
            # if mu_target==0:
            #     S_Z=0
            
            
            # Sav=0
            
            # with open('.//pickles//'+str(nqubits)+'Q_HeisBlockD_BlockcountsSavebyM.pickle', 'rb') as f:
            #     blockcounts = pickle.load(f)
            
            
            # blockind=0
            
            # for Svals in range(nqubits//2):
            
            #     for mvals in range(-int(Svals),int(Svals)+1,1):
                    
            #         bcount=blockcounts[blockind]
                    
            #         with open('.//pickles//'+str(nqubits)+'Q_HeisBlockD_S='+str(int(Svals))+'M='+str(mvals)+'splitMSavebyM.pickle', 'rb') as f:
            #             psisout = pickle.load(f)
                        
            #         psiind=0
            #         for psivecind in range(psisout.shape[1]):
            #             psi=psisout[:,psivecind]
            #             Sav+=int(Svals)*np.exp(-beta_target*(enrgy_val_i_unsorted[psiind+bcount] - targetS*int(Svals)))
            #             # Z_alt+=np.exp(-beta_target*(enrgy_val_i_unsorted[psiind+bcount] - mu_target*int(mvals)))
            #             psiind+=1
                        
            #         blockind+=1
            # Sav=Sav/Z
            
            # eigenstate_E=U
            # Sz_tot=S_Z
            
            # Es[i]=U
            
            # Ss[i]=Sav
            
            thermalsOut[bi,si,0]=U/nqubits
            thermalsOut[bi,si,1]=targetGamma_solution
            
            i+=1
    with open('.//pickles//'+str(nqubits)+'_beta='+str(beta_target)+'betascanS_betasOutTh.pickle', 'wb') as f:
        pickle.dump([thermalsOut[bi,:,:],beta_target,targetSs],f)
        
        
        # # eigenstate_E=-0.06403889883092417
        
        # elif method=='Laplace':
            
        #     eigenstate_E=betas[bi]*nqubits
        
        #     if mu_target==0:
        #         if eigenstate_E >0.0:
        #             w_C = scipy.optimize.fmin_slsqp(F_C_Sav, np.array([-0.0001,0.0]))
        #         else:
        #             w_C = scipy.optimize.fmin_slsqp(F_C_Sav, np.array([0.0001,0.0]))
        #         betasOut[bi,si,0]=w_C[0]
        #         betasOut[bi,si,1]=w_C[1]
        #     else:
        #         w_GC = scipy.optimize.fmin_slsqp(F_GC, np.array([-0.001,0]))
        #         betasOut[bi,si]=w_C
                
        #     i+=1
        
            


end_time = time.time()
execution_time = end_time - start_time

print(f"Optimization completed in {execution_time:.4f} seconds")

# if method=='Laplace':
#     with open('.//pickles//'+str(nqubits)+'betascanS_betasOut.pickle', 'wb') as f:
#         pickle.dump([betasOut,betas,targetSs],f)
# else:
#     with open('.//pickles//'+str(nqubits)+'_beta='+str(beta_target)+'betascanS_betasOutTh.pickle', 'wb') as f:
#         pickle.dump([thermalsOut,betas,targetSs],f)
    
    
#laplace verification

# rho_NATS_v=sp.linalg.expm(-w_C[0]*(Heff) - (w_C[1])*S)


# Z_v=rho_NATS_v.diagonal().sum()




# rho_NATS_v=rho_NATS_v/Z_v

# Uv=(Heff@rho_NATS_v).diagonal().sum()
    
# Sv=(S@rho_NATS_v).diagonal().sum()

# with open('.//pickles//'+str(nqubits)+'betascan02_Sav.pickle', 'wb') as f:
#     pickle.dump([betas,Es],f)
    
# with open('.//pickles//'+str(nqubits)+'betascanS02_Sav.pickle', 'wb') as f:
#     pickle.dump([betas,Ss],f)
    
# with open('.//pickles//'+str(nqubits)+'betascan.pickle', 'rb') as f:
#     [betas,Es] = pickle.load(f)



#Testing why methods 1 and 2 are similar

# rho_NATS_mixed=sp.linalg.expm(-beta_target*(Heff) )

# rho_NATS_mixed=rho_NATS_mixed/rho_NATS_mixed.diagonal().sum()


# rho_NATS_gamma=sp.linalg.expm(-beta_target*(Heff) - thermalsOut[0,0,1]*S)    

# rho_NATS_gamma=rho_NATS_gamma/rho_NATS_gamma.diagonal().sum()

# plt.imshow(abs(rho_NATS_mixed.toarray()), cmap='viridis', aspect='auto')
# plt.colorbar(label='Value')
# plt.title('2D Color Plot of Matrix')
# plt.xlabel('Column Index')
# plt.ylabel('Row Index')
# plt.show()

# with open('.//pickles//'+str(nqubits)+'Q_EsolvedHeisBlockD_Delta'+str(1)+'splitMSavebyM.pickle', 'rb') as f:
#     [enrgy_val_i, E_S2_m] = pickle.load(f)


# enrgy_val_i_unsorted=enrgy_val_i
# E_S2_m_unsorted=E_S2_m
        
# Esort=np.argsort(enrgy_val_i)


# Sacc=np.zeros((7))

# for Svals in [0,1,2,3,4,5,6]:
    


#     for mvals in range(-int(Svals),int(Svals)+1,1):
        
  
#         with open('.//pickles//'+str(nqubits)+'Q_HeisBlockD_S='+str(int(Svals))+'M='+str(mvals)+'splitMSavebyM.pickle', 'rb') as f:
#             psisout = pickle.load(f)
            
#         for psiind in range(psisout.shape[1]):
#             psi=psisout[:,psiind].toarray()
#             Sacc[Svals]+=np.transpose(psi)@rho_NATS_gamma@psi
