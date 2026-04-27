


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
    opVec=np.array([Heff-np.real(eigenstate_E)*np.identity(2**nqubits)])
    rho=expm(-opt_var[0]*opVec[0])#+0.0001*np.identity(2**nqubits)
    return np.log(np.real(np.trace(rho)))

def F_GC(opt_var):
    opVec=np.array([Heff-np.real(eigenstate_E)*np.identity(2**nqubits),z_tot-np.real(Sz_tot)*np.identity(2**nqubits)])
    rho=expm(-opt_var[0]*opVec[0]-opt_var[1]*opVec[1])#+0.0001*np.identity(2**nqubits)
    return np.log(np.real(np.trace(rho)))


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


def densityOShalf(energies_prev,energies_next, out, window):
    for i in range(0, len(out)):
        
        window_min= energies_prev[i] - window/2
        window_max= energies_prev[i] + window/2
        for j in range(0, len(energies_prev)):
            if energies_prev[j]>=window_min and  energies_prev[j]<=window_max:
                out[i]=out[i]+1

        window_min= energies_next[i] - window/2
        window_max= energies_next[i] + window/2
        for j in range(0, len(energies_next)):
            if energies_next[j]>=window_min and  energies_next[j]<=window_max:
                out[i]=out[i]+1

def smooth_plot(x, y, window_size):
    window = np.ones(window_size) / window_size
    smoothed_y = np.convolve(y, window, mode='same')
    
    # plt.plot(x, y, label='Original')
    # plt.plot(x, smoothed_y, label='Smoothed')
    # plt.show()

    return smoothed_y



def withinEps(a,b,eps):
    if abs(a - b) <= eps:
        return True
    else:
        return False


def X_e(nu,s,m,k,k_prime,q):
    return clebsch(s, s+nu, k_prime, m, m+q, -q)*clebsch(s+nu, s, k, m+q, m, q)

timePerStep=15*0.001/36

steps=range(28,36+1)


Ts=[ 15*0.001]
#Ts=np.zeros(len(steps))


J=1


# stateS=3

# stateMSdiff=0


    
nqubitsA=[14]
Obs1_name='ObsT10mid'
Obs2_name='ObsT10mid'
q=0


findBeta=True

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

S2_pick=[0,2,6,12,20,30,42,56,72]


DOSwindow=0.3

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
    smoothingparam=int(10*nqubitsA[kkk]/8)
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



    
   
    with open(str(nqubits)+'Q_EsolvedHeisBlockD_Delta'+str(Delta)+'.pickle', 'rb') as f:
        [enrgy_val, E_S2_m] = pickle.load(f)
    # with open(str(nqubits)+'Q_EsolvedHeisDegenfix_XYZtransition_Delta'+str(Delta)+'.pickle', 'rb') as f:
    #     [enrgy_val, enrgy_vec,E_S2_m]=pickle.load(f)
        # enrgy_vec=enrgy_vec.toarray()

        # enrgy_val=np.reshape(enrgy_val,[dim])
        # enrgy_vec=enrgy_vec.toarray()
       
    
   
    
            
    Esort=np.argsort(enrgy_val)
    
    # enrgy_val=enrgy_val[Esort]
    # enrgy_vec=enrgy_vec[:,Esort]
    # E_S2_m=E_S2_m[Esort,:]
    
    # del(Esort)
    


    E_mean=np.mean(enrgy_val)
    E_std=np.std(enrgy_val)
    

    GOEfits=[]
    
    densityOSall=[]
    
   


     
            

    
    
    for S2value in S2_pick:
        s= round(0.5 *(np.sqrt(4 *S2value + 1) - 1))
    
        # with open(str(nqubits)+'Q_HeisBlockD_S='+str(s)+'.pickle', 'rb') as f:
        #     enrgy_vec_S = pickle.load(f)
        #     enrgy_vec_S=enrgy_vec_S[0]
        
        # enrgy_vec_offset=np.where(E_S2_m[:,1]==S2value*(S2value+1))[0]
        
        S2_filtered_vec=[]
        S2_filtered_val=[]
        S2_inds=[]    
        S2_moredata=[]
        
        for i in range(0,dim):
            if (round(E_S2_m[i,1]) == S2value) :
                S2_filtered_val.append(E_S2_m[i,0])
                S2_inds.append(i)
                S2_moredata.append([E_S2_m[i,0],E_S2_m[i,1],E_S2_m[i,2]])
                
                #print(str([S2_vals[i],E_S2_m[i,2]])) #PRINT TEST
        # if len(S2_inds)>0:
        #     S2_filtered_vec=np.zeros([dim,len(S2_inds)])
        #     for i in range(0,len(S2_inds)):
        #             S2_filtered_vec[:,i]=enrgy_vec_S.getcol(i).toarray()
        #             # S2_filtered_vec[:,i]=np.reshape(enrgy_vec[:,i],[dim,])
            
        
            
        if len(S2_inds)>0:
            S2_filtered_val=np.sort(S2_filtered_val)
    
    
            DOS_filtered=np.zeros(len(S2_filtered_val))
             
            densityOS(S2_filtered_val, DOS_filtered, DOSwindow)
             
            densityOSall.append([DOS_filtered,S2_filtered_val,s])
    
    
    # del(enrgy_vec)
    
    enrgy_vec=sp.csc_matrix((dim,dim), dtype=np.float32)
    blockind=0
    
    for s in range(nqubits//2 + 1):
        with open(str(nqubits)+'Q_HeisBlockD_S='+str(s)+'.pickle', 'rb') as f:
            [enrgy_vec_S,Us] = pickle.load(f)
            # enrgy_vec_S=enrgy_vec_S[0]
            enrgy_vec[:,blockind:blockind+enrgy_vec_S.shape[0]]=(Us@enrgy_vec_S)
            blockind=blockind+enrgy_vec_S.shape[0]
    
    
    
    maxDOS=[]
    
    for dos in densityOSall:
        plt.plot(dos[1],dos[0]/DOSwindow, label=dos[2])
        maxDOS.append([max(dos[0]),dos[2]])
    plt.xlabel('Energy')
    plt.ylabel('DOS')
    plt.legend()
    # plt.savefig('DOS_DOSbands_Q'+str(nqubits)+'.jpg',dpi=300)
    plt.show()
    
    maxS=0
    maxS_value=0
    for e in maxDOS:
        if e[0]>maxS_value:
            maxS_value=e[0]
            maxS=e[1]

    A=densityOSall[maxS]
    Ainds = np.where(A[0] == maxS_value)[0]
    

    
    # enrgy_vec_offset=np.where(E_S2_m[:,1]==maxS*(maxS+1))[0]
    # enrgy_vec_offset=
    
    for stateMSdiff in [0]:#range(maxS+1):
    
        # stateM=maxS-stateMSdiff
        stateM=0 # WATCH OUT HERE !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
        
        # Ainds_mzero=[]
        # for i in Ainds:
        #     if E_S2_m[i,2]==0:
        #         Ainds_mzero.append(i)
    
        
        A_E=A[1][Ainds]
        A_E=np.unique(A_E)
        for E in (A_E):
        
            eigenstate_inds = np.where(enrgy_val ==E)[0]
            for ind in eigenstate_inds:
                eigenstate_ind=ind
                eigenstate_E=E_S2_m[ind,0]
                eigenstate_S2=E_S2_m[ind,1]
                eigenstate_m=E_S2_m[ind,2]
                if eigenstate_m==stateM:
                    break
            if eigenstate_m==stateM:
                break
            
        eigenstate=enrgy_vec.getcol(eigenstate_ind)
        with open('FDT\\'+str(nqubits)+'Q_EigenstateEnergy_S='+str(maxS)+'_stateM='+str(stateM)+'.pickle', 'wb') as f:
            pickle.dump(eigenstate_E,f)
    
        if findBeta:
        
            x_tot=0.5*sp.csc_matrix(pauli_sum(x,nqubits))
            y_tot=0.5*sp.csc_matrix(pauli_sum(y,nqubits))
            z_tot=0.5*sp.csc_matrix(pauli_sum(z,nqubits))  
            
            # Sx_tot=np.conjugate(np.transpose(eigenstate))@(x_tot)@eigenstate
            # Sy_tot=np.conjugate(np.transpose(eigenstate))@(y_tot)@eigenstate
            Sz_tot=(np.conjugate(np.transpose(eigenstate))@(z_tot)@eigenstate).toarray()[0][0]
            
            Heff=sp.csr_matrix((dim,dim))
                    
            for ii in range(nqubits-2):
                if ii==3:
                    Jmod=1+random_frac
                else:
                    Jmod=1
                    
                Heff=Heff  +((3+rnd.random())/4)*Jmod*J *( Delta*(pauli_kron(z,nqubits,[ii,ii+1]))  + (pauli_kron(x,nqubits,[ii,ii+1]))  + (pauli_kron(y,nqubits,[ii,ii+1])))  +((3+rnd.random())/4)*Jmod*(J) *((Delta*pauli_kron(z,nqubits,[ii,ii+2]))  + (pauli_kron(x,nqubits,[ii,ii+2]))  + (pauli_kron(y,nqubits,[ii,ii+2])))  
            
            if stateM==0:
                ws = scipy.optimize.fmin_slsqp(F_C, np.array([0.0001]))
                ws=[ws[0],0.0]
            else:
                ws= scipy.optimize.fmin_slsqp(F_GC, np.array([0.0001, -0.477]))
           
            with open('FDT\\'+str(nqubits)+'Q_findBeta_stateM='+str(stateM)+'.pickle', 'wb') as f:
                pickle.dump([ws],f)
         
           # w_NATS = scipy.optimize.fmin_slsqp(F_NATS, np.array([0.0001, 0,0, 0]))
        else:
            with open('FDT\\'+str(nqubits)+'Q_findBeta_stateM='+str(stateM)+'.pickle', 'rb') as f:
                ws = pickle.load(f)
                ws=ws[0]
                
        # mu=-ws[1]/ws[0]
        
        
        
        
        if Obs1_name=='ObsT10mid':
            
            Obs1_basis=np.conjugate(np.transpose(enrgy_vec))@(pauli_single(z,nqubits//2,nqubits)/2)@enrgy_vec
            
            # Obs=ObsT10mid
            # Obs1_basis=ObsT10mid_basis
            
            j3=1
            m3=0
        elif Obs1_name=='ObsT11mid':
           
            Obs1_basis=np.conjugate(np.transpose(enrgy_vec))@(pauli_single(x+1j*y,nqubits//2,nqubits)/np.sqrt(2))@enrgy_vec
            
            # Obs=ObsT11mid
            # Obs1_basis=ObsT11mid_basis
            
            j3=1
            m3=1 
        elif Obs1_name=='ObsT1m1mid':
           
            Obs1_basis=-np.conjugate(np.transpose(enrgy_vec))@(pauli_single(x-1j*y,nqubits//2,nqubits)/np.sqrt(2))@enrgy_vec
            
            # Obs=ObsT11mid
            # Obs_basis=ObsT11mid_basis
            
            j3=1
            m3=-1 
        elif Obs1_name=='ObsT20mid':
            # ObsT20mid=((pauli_kron_sp(z,nqubits,[nqubits//2,nqubits//2 +1]) +pauli_kron_two_sp((x+1j*y)/np.sqrt(2),(x-1j*y)/np.sqrt(2),nqubits,[nqubits//2,nqubits//2 +1])+pauli_kron_two_sp((x-1j*y)/np.sqrt(2),(x+1j*y)/np.sqrt(2),nqubits,[nqubits//2,nqubits//2 +1]))/np.sqrt(24))
      
            Obs1_basis=np.conjugate(np.transpose(enrgy_vec))@((pauli_kron_sp(z,nqubits,[nqubits//2,nqubits//2 +1]) +pauli_kron_two_sp((x+1j*y)/np.sqrt(2),(x-1j*y)/np.sqrt(2),nqubits,[nqubits//2,nqubits//2 +1])+pauli_kron_two_sp((x-1j*y)/np.sqrt(2),(x+1j*y)/np.sqrt(2),nqubits,[nqubits//2,nqubits//2 +1]))/np.sqrt(24))@enrgy_vec
            
            # Obs=ObsT20mid
            # Obs1_basis=ObsT20mid_basis
            
            j3=2
            m3=0
        
        elif Obs1_name=='ObsT00mid':
            # ObsT00mid=(-(pauli_kron_sp(z,nqubits,[nqubits//2,nqubits//2 +1]) + 2*pauli_kron_two_sp((x+1j*y)/np.sqrt(2),(x-1j*y)/np.sqrt(2),nqubits,[nqubits//2,nqubits//2 +1])+2*pauli_kron_two_sp((x-1j*y)/np.sqrt(2),(x+1j*y)/np.sqrt(2),nqubits,[nqubits//2,nqubits//2 +1]))/np.sqrt(12))
            
            Obs1_basis=np.conjugate(np.transpose(enrgy_vec))@(-(pauli_kron_sp(z,nqubits,[nqubits//2,nqubits//2 +1]) + 2*pauli_kron_two_sp((x+1j*y)/np.sqrt(2),(x-1j*y)/np.sqrt(2),nqubits,[nqubits//2,nqubits//2 +1])+2*pauli_kron_two_sp((x-1j*y)/np.sqrt(2),(x+1j*y)/np.sqrt(2),nqubits,[nqubits//2,nqubits//2 +1]))/np.sqrt(12))@enrgy_vec
            
            # Obs=ObsT00mid
            # Obs1_basis=ObsT00mid_basis
            
            j3=0
            m3=0
        
        # del(enrgy_vec)
        print('Done Obs1')
        
        E_density=np.zeros(len(enrgy_val))
        
        for i in range(0,len(enrgy_val)):
            E_density[i]=enrgy_val[i]/nqubits
        
        
        if Obs1_name==Obs2_name:
            
          
            
            # del(enrgy_vec)
            
            
            E_density=np.zeros(len(enrgy_val))
            
            for i in range(0,len(enrgy_val)):
                E_density[i]=enrgy_val[i]/nqubits
            
        
            
            S_AB=[]
            S_AB_omegas=[]
            # WEtest=[]
            for i in range(0,dim):
                
                if i!=eigenstate_ind:
                    j1=round((-1 + np.sqrt(1+4*E_S2_m[i,1]))/2)
                    
                    m1=E_S2_m[i,2]
                    
                    
                    #print([j1,m1])
                    
        
                    cbfail=False
                    try:
                        cb=clebsch(maxS,j3,j1,stateM,m3,m1)
                    except:
                        cbfail=True
                        
                    if (not cbfail) and abs(cb)>0:
                        Eprime=E_S2_m[i,0]
                        omega=Eprime-eigenstate_E
                        S_AB.append((Obs1_basis[i,eigenstate_ind])**2)
                        S_AB_omegas.append(omega)
                        
        else:
            if Obs2_name=='ObsT10mid':
                
                Obs2_basis=np.conjugate(np.transpose(enrgy_vec))@(pauli_single(z,nqubits//2,nqubits)/2)@enrgy_vec
                
                # Obs=ObsT10mid
                # Obs2_basis=ObsT10mid_basis
                
                j3=1
                m3=0
            elif Obs2_name=='ObsT11mid':
               
                Obs2_basis=np.conjugate(np.transpose(enrgy_vec))@(pauli_single(x+1j*y,nqubits//2,nqubits)/np.sqrt(2))@enrgy_vec
                
                # Obs=ObsT11mid
                # Obs2_basis=ObsT11mid_basis
                
                j3=1
                m3=1 
            elif Obs2_name=='ObsT1m1mid':
               
                Obs2_basis=-np.conjugate(np.transpose(enrgy_vec))@(pauli_single(x-1j*y,nqubits//2,nqubits)/np.sqrt(2))@enrgy_vec
                
                # Obs=ObsT11mid
                # Obs_basis=ObsT11mid_basis
                
                j3=1
                m3=-1 
            elif Obs2_name=='ObsT20mid':
                # ObsT20mid=((pauli_kron_sp(z,nqubits,[nqubits//2,nqubits//2 +1]) +pauli_kron_two_sp((x+1j*y)/np.sqrt(2),(x-1j*y)/np.sqrt(2),nqubits,[nqubits//2,nqubits//2 +1])+pauli_kron_two_sp((x-1j*y)/np.sqrt(2),(x+1j*y)/np.sqrt(2),nqubits,[nqubits//2,nqubits//2 +1]))/np.sqrt(24))
          
                Obs2_basis=np.conjugate(np.transpose(enrgy_vec))@((pauli_kron_sp(z,nqubits,[nqubits//2,nqubits//2 +1]) +pauli_kron_two_sp((x+1j*y)/np.sqrt(2),(x-1j*y)/np.sqrt(2),nqubits,[nqubits//2,nqubits//2 +1])+pauli_kron_two_sp((x-1j*y)/np.sqrt(2),(x+1j*y)/np.sqrt(2),nqubits,[nqubits//2,nqubits//2 +1]))/np.sqrt(24))@enrgy_vec
                
                # Obs=ObsT20mid
                # Obs2_basis=ObsT20mid_basis
                
                j3=2
                m3=0
            
            elif Obs2_name=='ObsT00mid':
                # ObsT00mid=(-(pauli_kron_sp(z,nqubits,[nqubits//2,nqubits//2 +1]) + 2*pauli_kron_two_sp((x+1j*y)/np.sqrt(2),(x-1j*y)/np.sqrt(2),nqubits,[nqubits//2,nqubits//2 +1])+2*pauli_kron_two_sp((x-1j*y)/np.sqrt(2),(x+1j*y)/np.sqrt(2),nqubits,[nqubits//2,nqubits//2 +1]))/np.sqrt(12))
                
                Obs2_basis=np.conjugate(np.transpose(enrgy_vec))@(-(pauli_kron_sp(z,nqubits,[nqubits//2,nqubits//2 +1]) + 2*pauli_kron_two_sp((x+1j*y)/np.sqrt(2),(x-1j*y)/np.sqrt(2),nqubits,[nqubits//2,nqubits//2 +1])+2*pauli_kron_two_sp((x-1j*y)/np.sqrt(2),(x+1j*y)/np.sqrt(2),nqubits,[nqubits//2,nqubits//2 +1]))/np.sqrt(12))@enrgy_vec
                
                # Obs=ObsT00mid
                # Obs2_basis=ObsT00mid_basis
                
                j3=0
                m3=0
            
            del(enrgy_vec)
            print('Done Obs2')
      
        S_AB_omegas=np.array(S_AB_omegas)
        S_AB=np.array(S_AB)
        
            
        omegasort=np.argsort(S_AB_omegas)
        S_AB_omegas=S_AB_omegas[omegasort]
        S_AB=S_AB[omegasort]

                
        plt.plot(S_AB_omegas,S_AB)
        plt.xlabel("Omega")
        plt.ylabel("S")
        plt.title("S_AB")
        plt.show()
        
        
        S_AB_exp=np.exp(ws[0]*S_AB_omegas +ws[1]*q )*S_AB[::-1]
        plt.plot(S_AB_omegas,S_AB_exp)
        plt.xlabel("Omega")
        plt.ylabel("S")
        plt.title("S_AB_exp")
        plt.show()
                
        
        S_AB_smoothed = smooth_plot(S_AB_omegas, S_AB, smoothingparam)
        
        S_AB_exp_smoothed = smooth_plot(S_AB_omegas, S_AB_exp, smoothingparam)
        
        
        plt.plot(S_AB_omegas, S_AB, label="original")
        plt.plot(S_AB_omegas, S_AB_smoothed, label="smoothed")
        plt.legend()
        plt.xlabel("Omega")
        plt.ylabel("S")
        plt.title("S_AB smoothing comaprison")
        plt.show()
        
        plt.plot(S_AB_omegas, S_AB_exp, label="original")
        plt.plot(S_AB_omegas, S_AB_exp_smoothed, label="smoothed")
        plt.legend()
        plt.xlabel("Omega")
        plt.ylabel("S")
        plt.title("S_AB_exp smoothing comaprison")
        plt.show()
        
        
        plt.plot(S_AB_omegas,S_AB_smoothed, label="LHS")
        plt.plot(S_AB_omegas[::-1],S_AB_exp_smoothed, label="RHS")
        plt.legend()
        plt.xlabel("Omega")
        plt.ylabel("S")
        plt.title("LHS RHS comaprison")
        plt.show()
                    
        
        LRHSdiff= S_AB_smoothed-S_AB_exp_smoothed[::-1]
        plt.plot(S_AB_omegas,LRHSdiff)
        plt.xlabel("Omega")
        plt.ylabel("S")
        plt.title("LHS RHS difference")
        plt.show()
                   
            
        with open('FDT\\Q='+str(nqubits)+'_'+Obs1_name+'_'+Obs2_name+'_s='+str(maxS)+'_m='+str(stateM)+'_FDTdata.pickle', 'wb') as f:
            pickle.dump([S_AB_omegas,S_AB,S_AB_exp,LRHSdiff, ws],f)   
              



# CORRECTION
        
        Es=[eigenstate_E/nqubits]

        Debug=[]

        Ladders=True
    
        if Ladders:
            postfix1="Ladder"
        else:
            postfix1=''
            
    
        if Ladders:
            postfix2="Ladder"
        else:
            postfix2='V2'

        # with open('Q='+str(nqubits)+'DOS.pickle', 'rb') as f:
        #     [densityOSall,DiagGaussFits, DOSwindow] = pickle.load(f)

        with open('Heis_'+Obs1_name+'\\Q='+str(nqubits)+'jjs_Delta='+str(Delta)+'.pickle', 'rb') as f:
            [unique_jj1,actual_jj1]=pickle.load(f)   
        
        # actual_jj1=np.sort(actual_jj1,0)
        
        with open('Heis_'+Obs2_name+'\\Q='+str(nqubits)+'jjs_Delta='+str(Delta)+'.pickle', 'rb') as f:
            [unique_jj2,actual_jj2]=pickle.load(f)   
        
        # actual_jj2=np.sort(actual_jj2,0)
        

        # if actual_jj1==actual_jj2:
        #     print('actual_jj equal')
        # else:
        #     print('actual_jj not equal!!!!!!!!!!!!!!')
        
        OffdiagGaussFits=[]
        
        
        donejj=[]
        
        f_nu_avs=[]
        
        for j in range(0, len(unique_jj1)):
            
            if (unique_jj1[j][0]==maxS or unique_jj1[j][1]==maxS ) or (unique_jj1[j][0]==maxS-1 and unique_jj1[j][1]==maxS-1)or (unique_jj1[j][0]==maxS+1 and unique_jj1[j][1]==maxS+1):
                
                avS=(unique_jj1[j][0] + unique_jj1[j][1])/2
                nu=(unique_jj1[j][1] - unique_jj1[j][0])
                title1 ='Q='+str(nqubits)+' '+str(Obs1_name)+ 'Scatter offdiagonal  elements s=' +str(list(unique_jj1[j]))+'_transition_Delta'+str(Delta)
               
                
                
                if os.path.exists('Heis_'+Obs1_name+'\\'+title1+postfix2+'.pickle'):
                
                
                    
                    with open('Heis_'+Obs1_name+'\\'+title1+postfix2+'.pickle', 'rb') as f:
                        [Obs_offdiag_filterM_EsX1, Obs_offdiag_filterM_EsY1,Obs_offdiag_filterM1]=pickle.load(f)
                        

          
                    Debug.append([unique_jj1[j], max(Obs_offdiag_filterM1), np.std(Obs_offdiag_filterM1)])
            
                
                    
                    
                #f2 calculation
                
                
            
                if True:#unique_jj1[j][0]==1:
            
                    omegasf2=np.arange(-2,2+ 0.025,0.025)
                    # omegasf2=[0.2]
                    f2_1=np.zeros(len(omegasf2))
                    
                    
                   
                
                    for iiii in range(len(omegasf2)):
                        
                        dvalf2=0.1#0.05
                        
                        # Ef2=0.2
                        
                        omegaEf2=omegasf2[iiii]
                        
                        Ef2=Es+ omegasf2[iiii]/2
                        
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
                        
                        for p in range(len(Obs_offdiag_filterM_EsX1)):
                            if ((Obs_offdiag_filterM_EsX1[p]+Obs_offdiag_filterM_EsY1[p] )/2)<= (Ef2 +dvalf2) and ((Obs_offdiag_filterM_EsX1[p]+Obs_offdiag_filterM_EsY1[p] )/2)>= (Ef2 -dvalf2):
                                if ((Obs_offdiag_filterM_EsX1[p]-Obs_offdiag_filterM_EsY1[p])<= (omegaEf2 +dvalf2)  and  (Obs_offdiag_filterM_EsX1[p]-Obs_offdiag_filterM_EsY1[p])>= (omegaEf2 -dvalf2)):# or ((Obs_offdiag_filterM_EsX1[p]-Obs_offdiag_filterM_EsY1[p])<= (-omegaEf2 +dvalf2)  and  (Obs_offdiag_filterM_EsX1[p]-Obs_offdiag_filterM_EsY1[p])>= (-omegaEf2 -dvalf2)):
                            # if abs(Ef2-(Obs_offdiag_filterM_EsX[p]+Obs_offdiag_filterM_EsY[p] )/2)<=dvalf2:
                             #     if abs(omegaEf2-(Obs_offdiag_filterM_EsX[p]-Obs_offdiag_filterM_EsY[p] ))<=dvalf2:
                                    indsf2_1.append(p)
                                    Esf2_1.append([Obs_offdiag_filterM_EsX1[p], Obs_offdiag_filterM_EsY1[p]])
                                    OffdiagvalsWindow1.append(Obs_offdiag_filterM1[p])
                                    # Esf2test.append([Obs_offdiag_filterM_EsX[p], Obs_offdiag_filterM_EsY[p]])
                                    # print('AAAA')
                        
                        usedinds=[]
                        for p in range(len(Esf2_1)):
                            # try:
                            #     ind=Esf2_1.index([Esf2_1[p][1], Esf2_1[p][0]])
                            for pp in range(p, len(Esf2_1)):
                                if withinEps(Esf2_1[p][0], Esf2_1[pp][1],1e-6) and withinEps(Esf2_1[p][1], Esf2_1[pp][0],1e-6) :
                                    
                            
                                    
                                    indsf2pair1_1.append(indsf2_1[p])
                                    indsf2pair2_1.append(indsf2_1[pp])
                                    
               
        
                            
                        c_nm=len(OffdiagvalsWindow1)
                        
                        
                        
                        f2_1[iiii]=np.std(OffdiagvalsWindow1)**2
                       
                        d=densityOSall[unique_jj1[j][0]]
                        countsDOS=d[0]
                        XDOS=d[1]
                        
                        [DOSval, DOSind]=find_nearest(XDOS, Ef2)
                        
                        DOS_f2=countsDOS[DOSind]/DOSwindow
                        
                        
                        if nu != int(nu):
                            
                            d_1=densityOSall[unique_jj1[j][0] +1]
                            countsDOS_1=d_1[0]
                            XDOS_1=d_1[1]
                            
                            [DOSval_1, DOSind_1]=find_nearest(XDOS_1, Ef2)
                            
                            DOS_f2_1=countsDOS_1[DOSind_1]/DOSwindow
                        
                        
                            DOS_f2=(DOS_f2+DOS_f2_1)/2
                        
                        f2_1[iiii]=f2_1[iiii]*DOS_f2#/(c_nm)
                        
                        
                        for ie in range(len(f2_1)):
                            if math.isnan(f2_1[ie]):
                                f2_1[ie]=0
                        
                    f_nu_avs.append([f2_1,omegasf2, nu, avS])
                    
            # for X in f_nu_avs:
            #     plt.plot(X[1],X[0])
                
                          
        #Calculate the correction
        
        S_AB=np.zeros(len(omegasf2))
        
        for k in [-1,0,1]:
            
            ScriptF=np.zeros(len(omegasf2))
            
            f_ind_plus=0
            f_ind_minus=0
            for ff in range(len(f_nu_avs)):
                if f_nu_avs[ff][3] == maxS + k/2  and  f_nu_avs[ff][2] == k:
                    f_ind_plus=ff
                elif f_nu_avs[ff][3] == maxS + k/2  and  f_nu_avs[ff][2] == -k:
                    f_ind_minus=ff
            
            temp= f_nu_avs[f_ind_minus][0] [::-1]
            
            # ScriptF = [a * b for a, b in zip(f_nu_avs[f_ind_plus][0], temp)]
            ScriptF= f_nu_avs[f_ind_plus][0]*temp
            
            # e_D_Sth=np.zeros(len(omegasf2))  #ratio of densities 
            
            
            
            for ijk in range(len(omegasf2)):
                
                
                #Density 1
                
                d=densityOSall[maxS+k]
                countsDOS=d[0]
                XDOS=d[1]
                [DOSval, DOSind]=find_nearest(XDOS, Es+ omegasf2[ijk])
                DOS_1=countsDOS[DOSind]/DOSwindow
                
                
                #Density 2
                
                
                
                if (maxS+k/2) != int(maxS+k/2):
                    
           
                    
                    d=densityOSall[maxS+k -np.sign(k)]
                    countsDOS=d[0]
                    XDOS=d[1]
                    [DOSval, DOSind]=find_nearest(XDOS, Es+ omegasf2[ijk]/2)
                    DOS_2=countsDOS[DOSind]/DOSwindow
                
                
                    DOS_2=(DOS_1+DOS_2)/2
                
                e_D_Sth=DOS_1/DOS_2
                
                S_AB[ijk]=S_AB[ijk]+2*np.pi* (e_D_Sth/ (2*(maxS+k)+1) ) * X_e(k,maxS,0,1,1,0) *ScriptF[ijk]
        

        
                            
                            
        S_BA=S_AB[::-1]
       
        
        ln_SABBA=np.zeros(len(S_BA))
        for ijk in range(len(S_BA)):
            ln_SABBA[ijk]=np.log(S_AB[ijk]/S_BA[ijk])
                            
        
        plt.plot(omegasf2,ln_SABBA)
        plt.plot(omegasf2, ws[0]*omegasf2)
        plt.xlabel("Omega")
        plt.ylabel("S")
        plt.title("correction")
        plt.show()    
        print("Plotted ...")           
                          
        with open('FDT\\Q='+str(nqubits)+'_'+Obs1_name+'_'+Obs2_name+'ExactEq47'+'_data.pickle', 'wb') as f:
            pickle.dump([omegasf2,S_AB,ln_SABBA, ws],f)  
            