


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


def F_NATS(opt_var):
    opVec=np.array([Heff-np.real(Etot)*np.identity(2**nqubits),x_tot-np.real(Sx_tot)*np.identity(2**nqubits),y_tot-np.real(Sy_tot)*np.identity(2**nqubits),z_tot-np.real(Sz_tot)*np.identity(2**nqubits)])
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

TSTART=time.time()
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

prune=False
prunefrac=0.5

nqubitsA=[10]
Obs_name='ObsT1mid'
DoCG=False
SolveH=False
#nqubitsA=[6,7,8,9,10,11,12]

Delta=1

random_frac=0.3

hist_size=35

hist_size_gaps=50

Bfield_z=0.00

Bfield_y=0.00

Bfield_x=0.00

S2_pick=[2]  #0,2,6,12,20
M_pick=[0]

#E_windows=[0.03,0.05,0.075,0.1,0.15,0.2]

E_window=2
CGwindow=0.2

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
    
    rnd.seed(0)
    
    nqubits=nqubitsA[kkk]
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

  # with open('14Q_EsolvedHeis_XYZtransition_Delta'+str(Delta)+'.pickle', 'wb') as f:
  #     pickle.dump([enrgy_val_i, enrgy_vec_i],f)




    if SolveH:
        
        x_tot=0.5*sp.csc_matrix(pauli_sum(x,nqubits))
        y_tot=0.5*sp.csc_matrix(pauli_sum(y,nqubits))
        z_tot=0.5*sp.csc_matrix(pauli_sum(z,nqubits))   
        
        S2=x_tot@x_tot+y_tot@y_tot+z_tot@z_tot
        
        if nqubits==14 and False:
            with open('14Q_EsolvedHeis_XYZtransition_Delta'+str(Delta)+'.pickle', 'rb') as f:
                [enrgy_val_i, enrgy_vec_i]=pickle.load(f)
        elif nqubits==12 and False:
            with open('12Q_EsolvedHeis_XYZtransition_Delta'+str(Delta)+'.pickle', 'rb') as f:
                [enrgy_val_i, enrgy_vec_i]=pickle.load(f)
        else:
            Heff=sp.csr_matrix((dim,dim))
            #Heff=np.zeros((dim,dim), dtype=np.complex64)
        
            Jplus1mod=0.5
            
            #Manual 4 qubits
            AAApair=[0,1]
            AAApairP1=[0,2]
            Heff=Heff  +J *( Delta*(pauli_kron(z,nqubits,AAApair))  + (pauli_kron(x,nqubits,AAApair))  + (pauli_kron(y,nqubits,AAApair)))  +(J*Jplus1mod) *((Delta*pauli_kron(z,nqubits,AAApairP1))  + (pauli_kron(x,nqubits,AAApairP1))  + (pauli_kron(y,nqubits,AAApairP1)))  
            
            AAApair=[1,2]
            AAApairP1=[1,3]
            Heff=Heff  +1.2*J *( Delta*(pauli_kron(z,nqubits,AAApair))  + (pauli_kron(x,nqubits,AAApair))  + (pauli_kron(y,nqubits,AAApair)))  +(0.3*J*Jplus1mod)  *((Delta*pauli_kron(z,nqubits,AAApairP1))  + (pauli_kron(x,nqubits,AAApairP1))  + (pauli_kron(y,nqubits,AAApairP1)))  
            
            AAApair=[2,3]
            AAApairP1=[0,3]
            Heff=Heff  +J *( Delta*(pauli_kron(z,nqubits,AAApair))  + (pauli_kron(x,nqubits,AAApair))  + (pauli_kron(y,nqubits,AAApair)))  +(0.3*J*Jplus1mod)  *((Delta*pauli_kron(z,nqubits,AAApairP1))  + (pauli_kron(x,nqubits,AAApairP1))  + (pauli_kron(y,nqubits,AAApairP1)))  
            # This term causes a breakdown in [0,1]?
            
            # AAApair=[0,3]
            # Heff=Heff  +J *( Delta*(pauli_kron(z,nqubits,AAApair))  + (pauli_kron(x,nqubits,AAApair))  + (pauli_kron(y,nqubits,AAApair)))  
            
            
            # for ii in range(nqubits-2):
            #     if ii==3:
            #         Jmod=1+random_frac
            #     else:
            #         Jmod=1
                    
                
            #     #Heff=Heff  - ((4+rnd.random())/5)*J *(pauli_kron(z,nqubits,[ii,ii+1]))  - h*pauli_single(z,ii,nqubits) - g*pauli_single(x,ii,nqubits)
            #     #Heff=Heff  +Jmod*J *( Delta*(pauli_kron(z,nqubits,[ii,ii+1]))  + (pauli_kron(x,nqubits,[ii,ii+1]))  + (pauli_kron(y,nqubits,[ii,ii+1])))  +(J/2) *((Delta*pauli_kron(z,nqubits,[ii,ii+2]))  + (pauli_kron(x,nqubits,[ii,ii+2]))  + (pauli_kron(y,nqubits,[ii,ii+2])))  
                
            #     #Heff=Heff  +Jmod*J *( Delta*(pauli_kron(z,nqubits,[ii,ii+1]))  + (pauli_kron(x,nqubits,[ii,ii+1]))  + (pauli_kron(y,nqubits,[ii,ii+1])))  +(J) *((Delta*pauli_kron(z,nqubits,[ii,ii+2]))  + (pauli_kron(x,nqubits,[ii,ii+2]))  + (pauli_kron(y,nqubits,[ii,ii+2])))  
                
                
            #     Heff=Heff  +((3+rnd.random())/4)*Jmod*J *( Delta*(pauli_kron(z,nqubits,[ii,ii+1]))  + (pauli_kron(x,nqubits,[ii,ii+1]))  + (pauli_kron(y,nqubits,[ii,ii+1])))  +((3+rnd.random())/4)*Jmod*(J) *((Delta*pauli_kron(z,nqubits,[ii,ii+2]))  + (pauli_kron(x,nqubits,[ii,ii+2]))  + (pauli_kron(y,nqubits,[ii,ii+2])))  
            # Heff=Heff  +((3+rnd.random())/4)*Jmod*J *( Delta*(pauli_kron(z,nqubits,[0,ii+1]))  + (pauli_kron(x,nqubits,[ii,ii+1]))  + (pauli_kron(y,nqubits,[ii,ii+1])))  +((3+rnd.random())/4)*Jmod*(J) *((Delta*pauli_kron(z,nqubits,[ii,ii+2]))  + (pauli_kron(x,nqubits,[ii,ii+2]))  + (pauli_kron(y,nqubits,[ii,ii+2])))  
                
                
                
                # Heff=Heff  +J *( Delta*(pauli_kron(z,nqubits,[ii,ii+1]))  + (pauli_kron(x,nqubits,[ii,ii+1]))  + (pauli_kron(y,nqubits,[ii,ii+1])))  +(0*J) *((Delta*pauli_kron(z,nqubits,[ii,ii+2]))  + (pauli_kron(x,nqubits,[ii,ii+2]))  + (pauli_kron(y,nqubits,[ii,ii+2])))  
            
            
            # Heff=Heff  +J *( Delta*(pauli_kron(z,nqubits,[ii+1,ii+2]))  + (pauli_kron(x,nqubits,[ii+1,ii+2]))  + (pauli_kron(y,nqubits,[ii+1,ii+2])))
            # Heff=Heff  +J *( Delta*(pauli_kron(z,nqubits,[0,ii+2]))  + (pauli_kron(x,nqubits,[0,ii+2]))  + (pauli_kron(y,nqubits,[0,ii+2])))
           
                
            
            
            #Heff=Heff +((1+random_frac*rnd.random())/(1+random_frac))*J *( (pauli_kron(z,nqubits,[nqubits-1,0]))  + (pauli_kron(x,nqubits,[nqubits-1,0]))  + (pauli_kron(y,nqubits,[nqubits-1,0]))) +((1+random_frac*rnd.random())/(1+random_frac))*(J/2) * ((pauli_kron(z,nqubits,[nqubits-1,1]))  + (pauli_kron(x,nqubits,[nqubits-1,1]))  + (pauli_kron(y,nqubits,[nqubits-1,1])))  
            
            #Heff=Heff- h*pauli_single(z,nqubits-1,nqubits) - g*pauli_single(x,nqubits-1,nqubits) #last on-site
            
            #Heff=Heff -((4+rnd.random())/5)*J *(pauli_kron(z,nqubits,[nqubits-1,0])) #open BC
            
           
    
         

         
        
        enrgy_val_iz, enrgy_vec_i=LA.eigh(Heff+1.1*S2+0.9*z_tot)
        
    
        
        enrgy_val_i=np.zeros(dim)
        
        S2_vals=np.zeros([dim])
        
        
        E_S2_m=np.zeros([dim,3])
        
        del Heff
        del x_tot
        del y_tot
        del z_tot
        
        for i in range(0,dim):
            S2_vals[i]=np.real(np.conjugate(np.transpose(enrgy_vec_i[:,i]))@S2@enrgy_vec_i[:,i])
            
            E_S2_m[i,1]=round(S2_vals[i])
            E_S2_m[i,0]=(np.real(np.conjugate(np.transpose(enrgy_vec_i[:,i]))@Heff@enrgy_vec_i[:,i]))
            enrgy_val_i[i]=E_S2_m[i,0]
            E_S2_m[i,2]=round(np.real(np.conjugate(np.transpose(enrgy_vec_i[:,i]))@z_tot@enrgy_vec_i[:,i])[0,0])
        
        S2_eval, S2_evec=LA.eigh(S2.toarray())
        
        
        
        Esort=np.argsort(enrgy_val_i)
        enrgy_val_i=enrgy_val_i[Esort]
        enrgy_vec_i=enrgy_vec_i[:,Esort]
        E_S2_m=E_S2_m[Esort,:]
        # enrgy_data=enrgy_data[Esort,:]
        
        enrgy_val_i=np.real(enrgy_val_i)
        enrgy_val_i=enrgy_val_i.round(decimals=10)
    
        # with open(str(nqubits)+'Q_EsolvedHeisDegenfix_XYZtransition_Delta'+str(Delta)+'.pickle', 'wb') as f:
        #     pickle.dump([enrgy_val_i, enrgy_vec_i,E_S2_m],f)
    
    else:
        with open(str(nqubits)+'Q_EsolvedHeisBlockD_Delta'+str(Delta)+'.pickle', 'rb') as f:
            [enrgy_val_i, E_S2_m] = pickle.load(f)
            
        enrgy_vec_i=sp.csc_matrix((dim,dim), dtype=np.float32)
        blockind=0
        
        for s in range(nqubits//2 + 1):
            with open(str(nqubits)+'Q_HeisBlockD_S='+str(s)+'.pickle', 'rb') as f:
                [enrgy_vec_S,Us] = pickle.load(f)
                # enrgy_vec_S=enrgy_vec_S[0]
                enrgy_vec_i[:,blockind:blockind+enrgy_vec_S.shape[0]]=(Us@enrgy_vec_S)
                blockind=blockind+enrgy_vec_S.shape[0]
        # with open(str(nqubits)+'Q_EsolvedHeisDegenfix_XYZtransition_Delta'+str(Delta)+'.pickle', 'rb') as f:
        #     [enrgy_val_i, enrgy_vec_i,E_S2_m]=pickle.load(f)
    
    
    # enrgy_vec_i=np.array(enrgy_vec_i, dtype=np.float16)
    
    # uniqueE, countsE = np.unique(enrgy_val_i, return_counts=True)#counts the degeneracy
            
    Esort=np.argsort(enrgy_val_i)
    enrgy_val_i=enrgy_val_i[Esort]
    enrgy_vec_i=enrgy_vec_i[:,Esort]
    E_S2_m=E_S2_m[Esort,:]
    
    del(Esort)
    
    E_mean=np.mean(enrgy_val_i)
   

    
    # enrgy_vec_i=enrgy_vec_i
    # enrgy_val_i=enrgy_val_i
    
    E_mean=np.mean(enrgy_val_i)
    E_std=np.std(enrgy_val_i)
    
    #center_offset=int((1/6)*dim)
  #   bot_cutoff=find_nearest(enrgy_val_i,E_mean-E_std/2)[1]
  #   top_cutoff=find_nearest(enrgy_val_i,E_mean+E_std/2)[1]
    
  #   enrgy_val_center=enrgy_val_i[bot_cutoff:top_cutoff]
  #   # enrgy_vec_center=enrgy_vec_i[:,bot_cutoff:top_cutoff]
  #   #center_shift=int(0.4*dim)

    
    
  #   dim_center=len(enrgy_val_center)
    
  #   enrgy_gaps=np.zeros([len(enrgy_val_center)])
    
  # #  enrgy_gapsU=np.zeros([len(uniqueE)-1])
    
  #   for i in range(0,len(enrgy_val_center)-1):
  #       enrgy_gaps[i]=enrgy_val_center[i+1]-enrgy_val_center[i]
    
  #   enrgy_gaps=enrgy_gaps/np.mean(enrgy_gaps)
    
  #   enrgy_gaps_sorted=np.sort(enrgy_gaps)
    
    
    Obs_basisA=[]
    m3s=[]
    
    OpNames=[]
    
    GlobalOutput=[]
    GlobalOutputDiag=[]
    

    
    # ObsT11test=-(pauli_single(x+1j*y,nqubits//2,nqubits)/np.sqrt(2))
    
    # ObsT10testDirect=-pauli_single(z,nqubits//2,nqubits)/2
    
    # ObsT10test = (1/(   (1+1)*(1-1+1)   )) * ( J_lower@ObsT11test - ObsT11test@J_lower)
    
    
    
    # J_raise_S=(x+1j*y)
    # J_lower_S=(x-1j*y)
    
    # ObsT11test_S=-((x+1j*y)/np.sqrt(2))
    
    # ObsT10testDirect_S=-(z)/2
    
    # ObsT10test_S = (1/(   (1+1)*(1-1+1)   )) * ( J_lower_S@ObsT11test_S - ObsT11test_S@J_lower_S)
    
    
    J_raise_D=pauli_kron_two(x+1j*y,x+1j*y,2,[0,1])
    J_lower_D=pauli_kron_two(x-1j*y,x-1j*y,2,[0,1])
    
    ObsT22test_D=0.5*pauli_kron_two(x+1j*y,x+1j*y,2,[0,1])
    
    ObsT21testDirect_D=-0.25* (pauli_kron_two(z,x+1j*y,2,[0,1])  + pauli_kron_two(x+1j*y,z,2,[0,1]) )
    
    ObsT21test_D = (1/(   (2+2)*(2-2+1)   )) * ( J_lower_D@ObsT22test_D - ObsT22test_D@J_lower_D)
    
    
    if Obs_name=='ObsT1mid':
        
        
            
        J_raise=pauli_single(x+1j*y,nqubits//2,nqubits)*(-np.sqrt(2)/4)
        J_lower=pauli_single(x-1j*y,nqubits//2,nqubits)*(-np.sqrt(2)/4)
        
        j3=1
        q3=1
        
        Operator=(pauli_single(x+1j*y,nqubits//2,nqubits)/np.sqrt(2))
        
        Obs_basisA.append(np.conjugate(np.transpose(enrgy_vec_i))@sp.csc_matrix(Operator)@enrgy_vec_i)
        m3s.append(q3)
        OpNames.append("ObsT"+Obs_name[4]+"1"+Obs_name[5:])
        
        # q3=q3-1
        Operator=(1/(   (j3+q3)*(j3-q3+1)   )) * ( J_lower@Operator - Operator@J_lower)
        
        Obs_basisA.append(np.conjugate(np.transpose(enrgy_vec_i))@sp.csc_matrix(Operator)@enrgy_vec_i)
        m3s.append(q3)
        OpNames.append("ObsT"+Obs_name[4]+"0"+Obs_name[5:])
        
        q3=q3-1
        Operator=(1/(   (j3+q3)*(j3-q3+1)   )) * ( J_lower@Operator - Operator@J_lower)
        
        
        Obs_basisA.append(np.conjugate(np.transpose(enrgy_vec_i))@sp.csc_matrix(pauli_single(x-1j*y,nqubits//2,nqubits)/np.sqrt(2))@enrgy_vec_i)
        m3s.append(q3)
        ObsNameQ=str(q3)
        ObsNameQ=ObsNameQ.replace('-','m')
        OpNames.append("ObsT"+Obs_name[4]+ObsNameQ+Obs_name[5:])
        
        
   
      
      
    elif Obs_name=='ObsT2mid':

            
        J_raise=pauli_kron_two(x+1j*y,x+1j*y,nqubits,[nqubits//2,nqubits//2 +1])*(-np.sqrt(2)/4)
        J_lower=pauli_kron_two(x-1j*y,x-1j*y,nqubits,[nqubits//2,nqubits//2 +1])*(-np.sqrt(2)/4)
        
        j3=2
        q3=2 
        Operator = 0.5*(pauli_kron_two((x+1j*y)/np.sqrt(2),(x+1j*y)/np.sqrt(2),nqubits,[nqubits//2,nqubits//2 +1]))
        
        
        Obs_basisA.append(  np.conjugate(np.transpose(enrgy_vec_i))@Operator@enrgy_vec_i )
        m3s.append(q3)
        OpNames.append("ObsT"+Obs_name[4]+str(q3)+Obs_name[5:])
        
        for ijk in range(1, 2*2 +1):
        
               
        
            Operator=(1/(   (j3+q3)*(j3-q3+1)   )) * ( J_lower@Operator - Operator@J_lower)
            
            Obs_basisA.append(  np.conjugate(np.transpose(enrgy_vec_i))@Operator@enrgy_vec_i )
            m3s.append(q3-1)
            ObsNameQ=str(q3-1)
            ObsNameQ=ObsNameQ.replace('-','m')
            OpNames.append("ObsT"+Obs_name[4]+ObsNameQ+Obs_name[5:])
            
            q3=q3-1 
            

    elif Obs_name=="ObsT3mid":
        
        J_raise=pauli_kron_three(x+1j*y,x+1j*y,x+1j*y,nqubits,[nqubits//2,nqubits//2 +1,nqubits//2 +2])*(-np.sqrt(2)/4)
        J_lower=pauli_kron_three(x-1j*y,x-1j*y,x-1j*y,nqubits,[nqubits//2,nqubits//2 +1,nqubits//2 +2])*(-np.sqrt(2)/4)
        
        j3=3
        q3=3 
        Operator = (-1/(2*np.sqrt(2)))*(pauli_kron_three((x+1j*y)/np.sqrt(2),(x+1j*y)/np.sqrt(2),(x+1j*y)/np.sqrt(2),nqubits,[nqubits//2,nqubits//2 +1,nqubits//2 +2]))
        
        
        Obs_basisA.append(  np.conjugate(np.transpose(enrgy_vec_i))@Operator@enrgy_vec_i )
        m3s.append(q3)
        OpNames.append("ObsT"+Obs_name[4]+str(q3)+Obs_name[5:])
        
        
        for ijk in range(1, 3*2 +1):
        
            
            
            Operator=(1/(   (j3+q3)*(j3-q3+1)   )) * ( J_lower@Operator - Operator@J_lower)
            
            Obs_basisA.append(  np.conjugate(np.transpose(enrgy_vec_i))@Operator@enrgy_vec_i )
            m3s.append(q3-1)
            ObsNameQ=str(q3-1)
            ObsNameQ=ObsNameQ.replace('-','m')
    
            OpNames.append("ObsT"+Obs_name[4]+ObsNameQ+Obs_name[5:])
            
            q3=q3-1
    
    # del(enrgy_vec_i)
    
    
    print('Done Obs')
    
    
    # Obs_basis=Obs_basis.astype(np.float32)
    # Obs_basis=sp.csc_matrix(Obs_basis)
    # with open(str(nqubits)+'Q_Obs_'+Obs_name+'.pickle', 'wb') as f:
    #     pickle.dump(sp.csc_matrix(Obs_basis),f)
    
    
    for zzz in range(len(Obs_basisA)):
        
        
        # Obs_basis= Obs_basisA[zzz].toarray()
    
        Obs_basis= Obs_basisA[zzz]
        clebshPre = clebshPrecalc(nqubits, j3, m3s[zzz])
        
        clebshPreTEST = clebshPrecalcTEST(nqubits, j3, m3s[zzz])
        
        E_density=np.zeros(len(enrgy_val_i))
        
        for i in range(0,len(enrgy_val_i)):
            E_density[i]=enrgy_val_i[i]/nqubits
        
        # E_dens_focus_ind=len(E_density)//2 
        # E_dens_focus=E_density[E_dens_focus_ind]
        
        # w=0
        
        
    
        # E_dens_focus_top=find_nearest(E_density,E_dens_focus+E_window )[1]
        # E_dens_focus_bot=find_nearest(E_density,E_dens_focus-E_window )[1]
        
        # E_dens_focus_hwidth=(E_dens_focus_top-E_dens_focus_bot)//2
        
        
    
        
        # E_dens_focus_vals=E_density[E_dens_focus_bot:E_dens_focus_top]
        # dim=len(E_dens_focus_vals)
        
        
        Obs_diag=np.zeros(dim)
        # Obs_offdiag=np.zeros([dim,dim])
       
        Obs_diag_raw=np.zeros(dim) 
        
        
        for i in range(0,dim):
            Obs_diag_raw[i]=(Obs_basis[i,i])
        
        # Obs_offdiag_list=[]
        # Obs_offdiag_EX_list=[]
        # Obs_offdiag_EY_list=[]
        # for i in range(0,dim):
        #     for j in range(0,dim):
        #         if i!=j:
        #             Obs_offdiag[i,j]=(Obs_basis[i,j])
                    # Obs_offdiag_list.append(Obs_offdiag[i,j])
                    # Obs_offdiag_EX_list.append(E_dens_focus_vals[i])
                    # Obs_offdiag_EY_list.append(E_dens_focus_vals[j])
        
        #PLUG IN TFIM AND CHECK SCATTER3D
        
        Obs_basis=Obs_basis.toarray()
        Obs_diag_global=np.zeros(len(Obs_basis))
        for i in range(0,len(Obs_basis)):
            Obs_diag_global[i]=(Obs_basis[i,i])
        
        # del(Obs_basis)
    
        # plt.scatter(E_density,Obs_diag_global)
        title='Q='+str(nqubits)+' '+Obs_name+' Diagonal element global'+'_transition_Delta'+str(Delta)
        # plt.title(title)
        # plt.xlabel('Energy density')
        # plt.ylabel('Diagonal element')
        # plt.savefig('Heis_'+Obs_name+'\\'+title+'.jpg',dpi=300)
        # plt.show()
    
        with open('Heis_'+OpNames[zzz]+'\\'+title+'Ladder.pickle', 'wb') as f:
            pickle.dump([E_density,Obs_diag_global],f)  
     
        # del(Obs_diag_global)
    
        
        fig = plt.figure(figsize=(12, 12))
        ax = fig.add_subplot(projection='3d')
      
        
        # ax.scatter3D(Obs_offdiag_EX_list, Obs_offdiag_EY_list, Obs_offdiag_list, c=abs(np.array(Obs_offdiag_list)), cmap='hot')
        # plt.xlabel('Ed')
        # plt.ylabel('Ed')
        # plt.show()
        
        Xaxis_focus=E_density
        
        #Xaxis_focus=np.reshape(Xaxis_focus,Xaxis_focus.shape[0])
        
        Obs_diag_raw=np.array(Obs_diag_raw)
        Obs_diag_raw=np.reshape(Obs_diag_raw,Obs_diag_raw.shape[0])
        
        fitdiag = scipy.optimize.curve_fit(cfitlin, Xaxis_focus ,Obs_diag_raw )
        
        diagtrend= fitdiag[0][0]*Xaxis_focus+fitdiag[0][1]
    
    
        
        Obs_minus_trend=Obs_diag_raw-diagtrend
        
        for i in range(0,len(Obs_minus_trend)):
            Obs_diag[i]=(Obs_minus_trend[i])
        # plt.scatter(np.arange(len(Obs_offdiag)),(Obs_offdiag))
        # title='Q='+str(nqubits)+' '+Obs_name+' Off-diagonal element delta E='+str(E_window)
        # plt.title(title)
        # plt.xlabel('Number')
        # plt.ylabel('Off-diagonal element')
        # plt.savefig(title+'.jpg',dpi=300)
        # plt.show()
            
            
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
        
        diag_hists[kkk,:]=bins
        diag_counts[kkk,:]=counts
        
    
        
        T_Obs_diag_raw=[]
        T_Obs_diag_Js=[]
        T_Obs_diag_Jms=[]
        T_Obs_diag_EDs=[]
        T_nonzero_diag_inds=[]
        
       # WEtest=[]
        
        for i in range(0,len(Obs_diag_raw)):
            j1=round((-1 + np.sqrt(1+4*E_S2_m[i,1]))/2)
            j2=j1
            m1=round(E_S2_m[i,2])
            m2=m1
            
            print([j1,m1])
           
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
                T_Obs_diag_EDs.append(E_S2_m[i,0]/nqubits)
                T_Obs_diag_raw.append(Obs_diag_raw[i]/cb)
                #WEtest.append([Obs_diag_raw[i]/cb,E_S2_m[i+E_dens_focus_bot,0],j1,m1,m2])
        
        if len(T_Obs_diag_raw)>0:
            GlobalOutputDiag.append([T_Obs_diag_EDs,T_Obs_diag_raw,T_Obs_diag_Jms,zzz])
        
        plt.hist(T_Obs_diag_raw,50)
        title ='Q='+str(nqubits)+' '+str(OpNames[zzz])+ 'Histogram Diagonal absT elements'+'_transition_Delta'+str(Delta)
        plt.title(title)
        plt.xlabel('Matrix element')
        plt.ylabel('Count')
        plt.savefig('Heis_'+OpNames[zzz]+'\\'+title+'Ladder.jpg',dpi=300)
        plt.show()
    
    
        # with open('Heis_'+Obs_name+'\\'+title+'.pickle', 'wb') as f:
        #     pickle.dump([T_Obs_diag_raw],f)    
        # del(T_Obs_diag_raw)
        
        with open('Heis_'+OpNames[zzz]+'\\Q='+str(nqubits)+'T_Obs_diag_Js'+'_Delta='+str(Delta)+'Ladder.pickle', 'wb') as f:
            pickle.dump([list(set((T_Obs_diag_Js)))],f)   
        
        
        for j in list(set((T_Obs_diag_Js))):
            T_Obs_diag_filterJ=[]
            Xaxis_J=[]
            for i in range(0,len(T_Obs_diag_raw)):
                if T_Obs_diag_Js[i]==j:
                    T_Obs_diag_filterJ.append(T_Obs_diag_raw[i])
                    Xaxis_J.append(T_Obs_diag_EDs[i])
        
            Xaxis_J=np.array(Xaxis_J)
            plt.scatter(Xaxis_J,T_Obs_diag_filterJ,label='s='+str(j))
            
            with open('Heis_'+OpNames[zzz]+'\\Q='+str(nqubits)+'T_Obs_diag_filterJ='+str(j)+'_Delta='+str(Delta)+'Ladder.pickle', 'wb') as f:
                pickle.dump([Xaxis_J,T_Obs_diag_filterJ],f)    
            
        title ='Q='+str(nqubits)+' '+str(OpNames[zzz])+ 'scatter Diagonal absT elements global by j'+'_transition_Delta'+str(Delta)
        plt.title(title)
        plt.xlabel('Energy density')
        plt.ylabel('Matrix element')
        plt.legend()
        plt.savefig('Heis_'+OpNames[zzz]+'\\'+title+'Ladder.jpg',dpi=300) 
        plt.show()
        
    
        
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
                    plt.savefig('Heis_'+OpNames[zzz]+'\\'+title+'Ladder.jpg',dpi=300) 
                    plt.show()
                except:
                    pass
    
        # del(T_Obs_diag_filterJ)
        # del(T_Obs_diag_raw)
        
        T_Obs_offdiag_raw=np.zeros([dim,dim])
        T_nonzero_offdiag_mask=np.zeros([dim,dim], dtype=np.bool8)
        # T_nonzero_offdiag_jm=np.zeros([dim,dim,4], dtype=np.int8)
        # T_nonzero_offdiag_j=np.zeros([dim,dim,2], dtype=np.int8)
        T_nonzero_offdiag_j_list=[]
        T_nonzero_offdiag_jm_list=[]
        indslist=[]
        T_Obs_offdiag_masked=[]
        EX_list=[]
        EY_list=[]
        
        T_Obs_offdiag_masked_nocb=[]
        T_Obs_offdiag_RAWTEST=[]
        keys_offdiag_RAWTEST=[]
        # WEtest=[]
        for i in range(0,dim):
            for j in range(0,dim):
                if i!=j:
                    j1=round((-1 + np.sqrt(1+4*E_S2_m[i,1]))/2)
                    j2=round((-1 + np.sqrt(1+4*E_S2_m[j,1]))/2)
                    m1=round(E_S2_m[i,2])
                    m2=round(E_S2_m[j,2])
                    
                    #print([j1,m1])
                    
        
                    cbfail=False
                    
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
                        # print(key)
                        # print(cb)
                        # print(Obs_basis[i,j])
                        # print(Obs_basis[i,j]/cb)
                        # print('\n')
                        #cb=1
                        # T_nonzero_offdiag_mask[i,j]=1
                        # T_nonzero_offdiag_jm[i,j,:]=[j1,j2,m1,m2]
                        # T_nonzero_offdiag_j[i,j,:]=[j1,j2]
                        T_nonzero_offdiag_j_list.append([j1,j2])
                        T_nonzero_offdiag_jm_list.append([j1,j2,m1,m2])
                        indslist.append([i,j])
                        T_Obs_offdiag_masked.append(Obs_basis[i,j]/cb)
                        T_Obs_offdiag_masked_nocb.append((Obs_basis[i,j]))
                        T_Obs_offdiag_raw[i,j]=(Obs_basis[i,j]/cb)
                        T_Obs_offdiag_RAWTEST.append(Obs_basis[i,j])
                        keys_offdiag_RAWTEST.append(key)
                        EX_list.append(E_S2_m[i,0]/nqubits)
                        EY_list.append(E_S2_m[j,0]/nqubits)
                        # WEtest.append([Obs_basis[i,j]/cb,E_S2_m[i,0],E_S2_m[j,0],j1,j2,m1,m2])
        
        Ed_local=np.zeros(len(T_Obs_offdiag_raw))
        
        for i in range(0,len(T_Obs_offdiag_raw)):
            Ed_local[i]=E_S2_m[i,0]/nqubits
                
        
            
            
        # for i in range(0,len(T_Obs_offdiag_raw)):
        #     if T_nonzero_offdiag_mask[i,len(T_Obs_offdiag_raw)-1-i]==1:
        #         plt.scatter((Ed_local[i] - Ed_local[len(T_Obs_offdiag_raw)-1-i]), T_Obs_offdiag_raw[i,len(T_Obs_offdiag_raw)-1-i])
        
        # plt.show()
    
        unique_jj = [list(x) for x in set(tuple(x) for x in T_nonzero_offdiag_j_list)]
        
        # unique_jjmm = [list(x) for x in set(tuple(x) for x in T_nonzero_offdiag_jm_list)]
        
    
   

        omegacut_axis_G=[]
        omegacut_G=[]
        
        actual_jj=[]
        
        ######ALT ATTEMPT AT OFFDIAG
        
        OBSOFFDIAGTEST=[]
        
        
        for j in range(0, len(unique_jj)):
            Obs_offdiag_filterM=[]
            Obs_offdiag_filterM_nocb=[]
            Obs_offdiag_jm_list=[]
            Obs_offdiag_filterM_EsX=[]
            Obs_offdiag_filterM_EsY=[]
            Obs_offdiag_filterM_Ms=[]
            Obs_offdiag_ind=[]
            
            T_Obs_offdiag_filterRAWTEST=[]
            keys_offdiag_filterRAWTEST=[]
            
            
            for i in range(0,len(T_Obs_offdiag_masked)):
                if ((T_nonzero_offdiag_j_list[i][0] == unique_jj[j][0]) and (T_nonzero_offdiag_j_list[i][1] == unique_jj[j][1])):
                    Obs_offdiag_filterM_EsX.append(EX_list[i])
                    Obs_offdiag_filterM_EsY.append(EY_list[i])
                    Obs_offdiag_filterM.append(T_Obs_offdiag_masked[i])
                    T_Obs_offdiag_filterRAWTEST.append(T_Obs_offdiag_RAWTEST[i])
                    keys_offdiag_filterRAWTEST.append(keys_offdiag_RAWTEST[i])
                    Obs_offdiag_ind.append(indslist[i])
                    Obs_offdiag_filterM_nocb.append(T_Obs_offdiag_masked_nocb[i])
                    Obs_offdiag_jm_list.append(T_nonzero_offdiag_jm_list[i])
                    
                    
            if True:#(len(Obs_offdiag_filterM)>1 and max(Obs_offdiag_filterM)>0.0001) :
                actual_jj.append(unique_jj[j])
                plt.hist(Obs_offdiag_filterM,50)
                counts, bins = np.histogram(Obs_offdiag_filterM,50)
                bins=bins+(bins[1]-bins[0])/2
                try:
                    poptdiagMn=scipy.optimize.curve_fit(cfitNorm,  bins[0:-1], counts,p0=[max(counts), 0.0, 0.0006],maxfev=5000)
                    plt.plot(bins[0:-1],  poptdiagMn[0][0] *  np.exp(-((bins[0:-1] - poptdiagMn[0][1])**2)/poptdiagMn[0][2]), label='var='+str((round(poptdiagMn[0][2],4))))
                except:
                    print('Skip Gaussian fit')
                title ='Q='+str(nqubits)+' '+str(OpNames[zzz])+ 'Histogram offdiagonal elements s=' +str(unique_jj[j])+'_transition_Delta'+str(Delta)
                plt.title(title)
                plt.xlabel('Matrix element')
                plt.ylabel('Count')
                plt.savefig('Heis_'+OpNames[zzz]+'\\'+title+'Ladder.jpg',dpi=300) 
                plt.show()
                
                
                fig = plt.figure(figsize=(12, 12))
                ax = fig.add_subplot(projection='3d')
              
                GlobalOutput.append([Obs_offdiag_filterM_EsX, Obs_offdiag_filterM_EsY, Obs_offdiag_filterM,Obs_offdiag_ind,unique_jj[j], zzz,Obs_offdiag_filterM_nocb,Obs_offdiag_jm_list])
                
                
                [Obs_offdiag_filterM_EsXwrite, Obs_offdiag_filterM_EsYwrite,Obs_offdiag_filterMwrite ] = outputVE(GlobalOutput, unique_jj[j], GlobalOutputDiag)
                
                
                
                
                ax.scatter3D(Obs_offdiag_filterM_EsXwrite, Obs_offdiag_filterM_EsYwrite, Obs_offdiag_filterMwrite ,c=abs(np.array(Obs_offdiag_filterMwrite)), cmap='hot')
                title ='Q='+str(nqubits)+' '+str(OpNames[zzz])+ 'Scatter offdiagonal  elements s=' +str(unique_jj[j])+'_transition_Delta'+str(Delta)
                plt.title(title)
                plt.xlabel('Ed')
                plt.ylabel('Ed')
                plt.savefig('Heis_'+OpNames[zzz]+'\\'+title+'Ladder.jpg',dpi=300) 
                plt.show()
                
                with open('Heis_'+OpNames[zzz]+'\\'+title+'Ladder.pickle', 'wb') as f:
                    pickle.dump([Obs_offdiag_filterM_EsXwrite, Obs_offdiag_filterM_EsYwrite,Obs_offdiag_filterMwrite],f)
                    print('Heis_'+OpNames[zzz]+'\\'+title+'Ladder.pickle')
                
            with open('Heis_'+OpNames[zzz]+'\\Q='+str(nqubits)+'jjs_Delta='+str(Delta)+'Ladder.pickle', 'wb') as f:
                pickle.dump ([unique_jj,actual_jj],f)
                # OBSOFFDIAGTEST.append([unique_jj[j], Obs_offdiag_filterM_EsX,Obs_offdiag_filterM_EsY,Obs_offdiag_filterM,T_Obs_offdiag_filterRAWTEST,keys_offdiag_filterRAWTEST])
                
     
                
                
                if prune:
                    [Obs_offdiag_filterM_pruned,Obs_offdiag_filterM_EsX_pruned,Obs_offdiag_filterM_EsY_pruned]=RemoveFraction(prunefrac,Obs_offdiag_filterM,Obs_offdiag_filterM_EsX,Obs_offdiag_filterM_EsY)
                else:
                    Obs_offdiag_filterM_pruned=Obs_offdiag_filterM
                    Obs_offdiag_filterM_EsX_pruned=Obs_offdiag_filterM_EsX
                    Obs_offdiag_filterM_EsY_pruned=Obs_offdiag_filterM_EsY
                    
                X_unique=list(set(Obs_offdiag_filterM_EsX_pruned))
                Y_unique=list(set(Obs_offdiag_filterM_EsY_pruned))
                X_unique=list(np.sort(X_unique))
                Y_unique=list(np.sort(Y_unique))
                Obs_offdiag_filterM_2D=np.zeros([len(X_unique),len(Y_unique)])
                Obs_offdiag_filterM_2D_CG=np.zeros([len(X_unique),len(Y_unique)])
                for ii in range(0,len(Obs_offdiag_filterM_pruned)):
                    Xind=X_unique.index(Obs_offdiag_filterM_EsX[ii])
                    Yind=Y_unique.index(Obs_offdiag_filterM_EsY[ii])
                    Obs_offdiag_filterM_2D[Xind,Yind]=Obs_offdiag_filterM_pruned[ii]
                
                
             
    
    TEND=time.time()
                        
    print("time elapsed:")
    print(TEND-TSTART)