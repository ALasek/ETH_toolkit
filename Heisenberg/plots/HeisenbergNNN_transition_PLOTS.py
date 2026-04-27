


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


FitOffdiag='G'
Obs_name='ObsT11mid'
Obs_nameroot='ObsT1mid'
SolveH=False
DoCG=False
nqubitsA=[8,10,12]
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



    if SolveH:
        
        x_tot=0.5*sp.csc_matrix(pauli_sum(x,nqubits))
        y_tot=0.5*sp.csc_matrix(pauli_sum(y,nqubits))
        z_tot=0.5*sp.csc_matrix(pauli_sum(z,nqubits))   
        
        S2=x_tot@x_tot+y_tot@y_tot+z_tot@z_tot
        
        if nqubits==14 and False:
            with open('14Q_EsolvedHeis_XYZtransition_Delta'+str(Delta)+'.pickle', 'rb') as f:
                [enrgy_val_i, enrgy_vec]=pickle.load(f)
        elif nqubits==12 and False:
            with open('12Q_EsolvedHeis_XYZtransition_Delta'+str(Delta)+'.pickle', 'rb') as f:
                [enrgy_val_i, enrgy_vec]=pickle.load(f)
        else:
            Heff=sp.csr_matrix((dim,dim))
            #Heff=np.zeros((dim,dim), dtype=np.complex64)
        
                
                    
            for ii in range(nqubits-2):
                if ii==3:
                    Jmod=1+random_frac
                else:
                    Jmod=1
                    
                
                #Heff=Heff  - ((4+rnd.random())/5)*J *(pauli_kron(z,nqubits,[ii,ii+1]))  - h*pauli_single(z,ii,nqubits) - g*pauli_single(x,ii,nqubits)
                #Heff=Heff  +Jmod*J *( Delta*(pauli_kron(z,nqubits,[ii,ii+1]))  + (pauli_kron(x,nqubits,[ii,ii+1]))  + (pauli_kron(y,nqubits,[ii,ii+1])))  +(J/2) *((Delta*pauli_kron(z,nqubits,[ii,ii+2]))  + (pauli_kron(x,nqubits,[ii,ii+2]))  + (pauli_kron(y,nqubits,[ii,ii+2])))  
                
                #Heff=Heff  +Jmod*J *( Delta*(pauli_kron(z,nqubits,[ii,ii+1]))  + (pauli_kron(x,nqubits,[ii,ii+1]))  + (pauli_kron(y,nqubits,[ii,ii+1])))  +(J) *((Delta*pauli_kron(z,nqubits,[ii,ii+2]))  + (pauli_kron(x,nqubits,[ii,ii+2]))  + (pauli_kron(y,nqubits,[ii,ii+2])))  
                
                
                Heff=Heff  +((3+rnd.random())/4)*Jmod*J *( Delta*(pauli_kron(z,nqubits,[ii,ii+1]))  + (pauli_kron(x,nqubits,[ii,ii+1]))  + (pauli_kron(y,nqubits,[ii,ii+1])))  +((3+rnd.random())/4)*Jmod*(J) *((Delta*pauli_kron(z,nqubits,[ii,ii+2]))  + (pauli_kron(x,nqubits,[ii,ii+2]))  + (pauli_kron(y,nqubits,[ii,ii+2])))  
                 
                
            
            
            #Heff=Heff +((1+random_frac*rnd.random())/(1+random_frac))*J *( (pauli_kron(z,nqubits,[nqubits-1,0]))  + (pauli_kron(x,nqubits,[nqubits-1,0]))  + (pauli_kron(y,nqubits,[nqubits-1,0]))) +((1+random_frac*rnd.random())/(1+random_frac))*(J/2) * ((pauli_kron(z,nqubits,[nqubits-1,1]))  + (pauli_kron(x,nqubits,[nqubits-1,1]))  + (pauli_kron(y,nqubits,[nqubits-1,1])))  
            
            #Heff=Heff- h*pauli_single(z,nqubits-1,nqubits) - g*pauli_single(x,nqubits-1,nqubits) #last on-site
            
            #Heff=Heff -((4+rnd.random())/5)*J *(pauli_kron(z,nqubits,[nqubits-1,0])) #open BC
            
           
    
         

         
        
        enrgy_val_iz, enrgy_vec=LA.eigh(Heff+1.1*S2+0.9*z_tot)
        
    
        
        enrgy_val_i=np.zeros(dim)
        
        S2_vals=np.zeros([dim])
        
        
        E_S2_m=np.zeros([dim,3])
        
        for i in range(0,dim):
            S2_vals[i]=np.real(np.conjugate(np.transpose(enrgy_vec[:,i]))@S2@enrgy_vec[:,i])
            
            E_S2_m[i,1]=round(S2_vals[i])
            E_S2_m[i,0]=(np.real(np.conjugate(np.transpose(enrgy_vec[:,i]))@Heff@enrgy_vec[:,i]))
            enrgy_val_i[i]=E_S2_m[i,0]
            E_S2_m[i,2]=round(np.real(np.conjugate(np.transpose(enrgy_vec[:,i]))@z_tot@enrgy_vec[:,i])[0,0])
        
        S2_eval, S2_evec=LA.eigh(S2.toarray())
        
        
        
        Esort=np.argsort(enrgy_val_i)
        enrgy_val_i=enrgy_val_i[Esort]
        enrgy_vec=enrgy_vec[:,Esort]
        E_S2_m=E_S2_m[Esort,:]
        # enrgy_data=enrgy_data[Esort,:]
        
        enrgy_val_i=np.real(enrgy_val_i)
        enrgy_val_i=enrgy_val_i.round(decimals=10)
    
    else:
        with open(str(nqubits)+'Q_EsolvedHeisBlockD_Delta'+str(Delta)+'.pickle', 'rb') as f:
            [enrgy_val, E_S2_m] = pickle.load(f)
            
        enrgy_vec=sp.csc_matrix((dim,dim), dtype=np.float32)
        blockind=0
        
        for s in range(nqubits//2 + 1):
            with open(str(nqubits)+'Q_HeisBlockD_S='+str(s)+'.pickle', 'rb') as f:
                [enrgy_vec_S,Us] = pickle.load(f)
                # enrgy_vec_S=enrgy_vec_S[0]
                enrgy_vec[:,blockind:blockind+enrgy_vec_S.shape[0]]=(Us@enrgy_vec_S)
                blockind=blockind+enrgy_vec_S.shape[0]
       
        Esort=np.argsort(enrgy_val)
        enrgy_val=enrgy_val[Esort]
        enrgy_vec=enrgy_vec[:,Esort]
        E_S2_m=E_S2_m[Esort,:]
        
        enrgy_vec=enrgy_vec.toarray()
        
        del(Esort)
        # enrgy_gaps_raw=np.zeros(dim)
       
        # for i in range(int(0.1*dim),dim-1-int(0.1*dim)):
        #     enrgy_gaps_raw[i]=enrgy_val_i[i+1]-enrgy_val_i[i]
        
        # enrgy_gaps_raw=enrgy_gaps_raw/np.mean(enrgy_gaps_raw)
        
        # enrgy_gaps_raw=np.sort(enrgy_gaps_raw)
       
    
    
        
    
        

        
        E_mean=np.mean(enrgy_val)
        E_std=np.std(enrgy_val)
        
        #center_offset=int((1/6)*dim)
        # bot_cutoff=find_nearest(enrgy_val,E_mean-E_std/2)[1]
        # top_cutoff=find_nearest(enrgy_val,E_mean+E_std/2)[1]
        
        # enrgy_val_center=enrgy_val[bot_cutoff:top_cutoff]
        # enrgy_vec_center=enrgy_vec[:,bot_cutoff:top_cutoff]
        # #center_shift=int(0.4*dim)
    
        
        
        # dim_center=len(enrgy_val_center)
        
        # enrgy_gaps=np.zeros([len(enrgy_val_center)])
        
      #  enrgy_gapsU=np.zeros([len(uniqueE)-1])
        
        # for i in range(0,len(enrgy_val_center)-1):
        #     enrgy_gaps[i]=enrgy_val_center[i+1]-enrgy_val_center[i]
        
        # #enrgy_gaps=enrgy_gaps/np.mean(enrgy_gaps)
        
        # enrgy_gaps_sorted=np.sort(enrgy_gaps)
        
        GOEfits=[]
        
        densityOSall=[]
        
        for S2value in S2_pick:
            s= round(0.5 *(np.sqrt(4 *S2value + 1) - 1))
            for mvalue in range(-s,s+1):
        
                if True:#S2value==2:
                #if S2value==2:
                    
                    S2_filtered_vec=[]
                    S2_filtered_val=[]
                    S2_inds=[]    
                    S2_moredata=[]
                    
                    for i in range(0,dim):
                        if (round(E_S2_m[i,1]) == S2value and E_S2_m[i,2]==mvalue) :
                            S2_filtered_val.append(E_S2_m[i,0])
                            S2_inds.append(i)
                            S2_moredata.append([E_S2_m[i,0],E_S2_m[i,1],E_S2_m[i,2]])
                            
                            #print(str([S2_vals[i],E_S2_m[i,2]])) #PRINT TEST
                    
                    if len(S2_inds)>0:
                        S2_filtered_vec=np.zeros([dim,len(S2_inds)])
                        for i in range(0,len(S2_inds)):
                                S2_filtered_vec[:,i]=np.reshape(enrgy_vec[:,i],[dim,])
                        
                    
                        
                        
                        S2_filtered_val=np.sort(S2_filtered_val)
                        
                      
                        
                        S2_filtered_val_center=[]
                        
                        S2_filtered_val_m=np.mean(S2_filtered_val)
                        S2_filtered_val_std=np.std(S2_filtered_val)
                        
                        for ev in S2_filtered_val:
                            if abs(ev-S2_filtered_val_m)<=S2_filtered_val_std:
                                S2_filtered_val_center.append(ev)
                        
                      #  enrgy_gapsU=np.zeros([len(uniqueE)-1])
                        
                        enrgy_gaps_filtered=np.zeros(len(S2_filtered_val_center)-1)
                        
                        for i in range(0,len(S2_filtered_val_center)-1):
                            enrgy_gaps_filtered[i]=S2_filtered_val_center[i+1]-S2_filtered_val_center[i]
                        
                        enrgy_gaps_filtered=enrgy_gaps_filtered/np.mean(enrgy_gaps_filtered)
                        
                        enrgy_gaps_filtered_sort=np.sort(enrgy_gaps_filtered)    
                
                  
                        # counts, bins = np.histogram(enrgy_gaps_filtered,100)
                        counts, bins = np.histogram(enrgy_gaps_filtered,np.arange(0,3,3/61))
                        counts2=[]
                        bins2=[]
                        
                        bins2=bins
                        counts2=counts
                        
                        # countmax=np.sort(counts)[-2]
                        # for c in range(0,len(counts)):
                        #     if counts[len(counts)-c-1]>=0.2*countmax:
                        #         startc=c
                        #         break
                        # cmid=list(counts).index(countmax)
                        
                        # counts2=counts[0:startc+1]
                        # bins2=bins[0:startc+1]
                        
                        popt1 = scipy.optimize.curve_fit(GOE_beta1,  bins2[0:-1], counts2, p0=[100,1])
                       
                        perr1=np.sqrt(np.diag(popt1[1]))
                        
                        R2_1=r2_score( counts2, popt1[0][0] * bins2[0:-1] * np.exp(-popt1[0][1]*bins2[0:-1]**2))
                       
                        popt2=scipy.optimize.curve_fit(Poisson,  bins2[0:-1], counts2)
                        R2_2=r2_score( counts2, popt2[0][0]  * np.exp(-popt2[0][1]*bins2[0:-1]))
                       
                        if R2_1>=R2_2:
                            popt=popt1
                            fit_label='GOE'
                        else:
                            fit_label='Poisson'
                            popt=popt2
                        
                        
                        #plt.hist(enrgy_gaps,hist_size_gaps)
                        if fit_label=='GOE':
                            plt.plot(bins2[0:-1], popt[0][0] * bins2[0:-1] * np.exp(-popt[0][1]*bins2[0:-1]**2)  ,label=fit_label +' R2='+str(round(R2_1,3)))
                        else:
                            plt.plot(bins2[0:-1], popt[0][0] * np.exp(-popt[0][1]*bins2[0:-1])  ,label=fit_label+' R2='+str(round(R2_2,3)))
                        
                        plt.hist(bins2[:-1], bins2, weights=counts2)
                        bins2=bins2+(bins2[1]-bins2[0])/2
                
                        #plt.hist(enrgy_gaps_filtered,51)
                        title='Q='+str(nqubits)+' '+str(Obs_name)+ 'energy gap statistics S='+str(round((-1 + np.sqrt(1+4*(S2value)))/2))+'_m='+str(mvalue)+'_transition_Delta'+str(Delta)
                        plt.title(title)
                        plt.legend()
                        plt.xlabel('Normalized energy gap')
                        plt.ylabel('Count')
                        plt.savefig('Heis_'+Obs_name+'_plots\\'+title+'.jpg',dpi=300) 
                        plt.show()
               
                        GOEfits.append([S2value,mvalue,popt[0][1],perr1[1]])
    
    title='Q='+str(nqubits)+' '+Obs_nameroot+' Diagonal element global'+'_transition_Delta'+str(Delta)
    with open('Heis_'+Obs_name+'\\'+title+'.pickle', 'rb') as f:
        [E_density,Obs_diag_global]=pickle.load(f)  
     
    
    
    plt.scatter(E_density,Obs_diag_global)
   
    plt.title(title)
    plt.xlabel('Energy density')
    plt.ylabel('Diagonal element')
    plt.savefig('Heis_'+Obs_name+'_plots\\'+title+'.jpg',dpi=300)
    plt.show()




    for S2value in S2_pick:
        s= round(0.5 *(np.sqrt(4 *S2value + 1) - 1))

        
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
        if len(S2_inds)>0:
            S2_filtered_vec=np.zeros([dim,len(S2_inds)])
            for i in range(0,len(S2_inds)):
                    S2_filtered_vec[:,i]=np.reshape(enrgy_vec[:,i],[dim,])
            
        
            
            
            S2_filtered_val=np.sort(S2_filtered_val)
    
    
            DOS_filtered=np.zeros(len(S2_filtered_val))
             
            densityOS(S2_filtered_val, DOS_filtered, DOSwindow)
             
            densityOSall.append([DOS_filtered,S2_filtered_val,s])


    del(enrgy_vec)

    maxDOS=[]
    for dos in densityOSall:
        plt.plot(dos[1],dos[0]/DOSwindow, label=dos[2])
        maxDOS.append([max(dos[0]),dos[2]])
    plt.xlabel('Energy')
    plt.ylabel('DOS')
    plt.legend()
    plt.savefig('DOS_DOSbands_Q'+str(nqubits)+'.jpg',dpi=300)
    plt.show()

    


    
    # title ='Q='+str(nqubits)+' '+str(Obs_name)+ 'Histogram Diagonal absT elements'+'_transition_Delta'+str(Delta)
    # with open('Heis_'+Obs_name+'\\'+title+'.pickle', 'rb') as f:
    #     T_Obs_diag_raw=pickle.load(f)   
    
    # plt.hist(T_Obs_diag_raw,50)
   
    # plt.title(title)
    # plt.xlabel('Matrix element')
    # plt.ylabel('Count')
    # plt.savefig('Heis_'+Obs_name+'_plots\\'+title+'.jpg',dpi=300)
    # plt.show()


    
    
    with open('Heis_'+Obs_name+'\\Q='+str(nqubits)+'T_Obs_diag_Js'+'_Delta='+str(Delta)+'.pickle', 'rb') as f:
        T_Obs_diag_Js=pickle.load(f)   
    
    
    for j in T_Obs_diag_Js[0]:
        # T_Obs_diag_filterJ=[]
        # Xaxis_J=[]
        # for i in range(0,len(T_Obs_diag_raw)):
        #     if T_Obs_diag_Js[i]==j:
        #         T_Obs_diag_filterJ.append(T_Obs_diag_raw[i])
        #         Xaxis_J.append(T_Obs_diag_EDs[i])
    
        # Xaxis_J=np.array(Xaxis_J)
        with open('Heis_'+Obs_name+'\\Q='+str(nqubits)+'T_Obs_diag_filterJ='+str(j)+'_Delta='+str(Delta)+'.pickle', 'rb') as f:
            [Xaxis_J,T_Obs_diag_filterJ]=pickle.load(f)    
        
        plt.scatter(Xaxis_J,T_Obs_diag_filterJ,label='s='+str(j))
        

    title ='Q='+str(nqubits)+' '+str(Obs_name)+ 'scatter Diagonal absT elements global by j'+'_transition_Delta'+str(Delta)
    plt.title(title)
    plt.xlabel('Energy density')
    plt.ylabel('Matrix element')
    plt.legend()
    plt.savefig('Heis_'+Obs_name+'_plots\\'+title+'.jpg',dpi=300) 
    plt.show()
    

    DiagGaussFits=[]
    
    for j in T_Obs_diag_Js[0]:

            
           
            with open('Heis_'+Obs_name+'\\Q='+str(nqubits)+'T_Obs_diag_filterJ='+str(j)+'_Delta='+str(Delta)+'.pickle', 'rb') as f:
                [Xaxis_J,T_Obs_diag_filterJ]=pickle.load(f)    
                
            
            try:
                fitdiag = scipy.optimize.curve_fit(cfitlin, Xaxis_J ,T_Obs_diag_filterJ )
                
                diagtrend= fitdiag[0][0]*Xaxis_J+fitdiag[0][1]
                
                T_Obs_diag_filterJ=T_Obs_diag_filterJ-diagtrend
            except:
                pass
                
            Xaxis_J_mean=np.mean(Xaxis_J)
            Xaxis_J_std=np.std(Xaxis_J)
            T_Obs_diag_filterJ_trunc=[]
            
            for truncs in range(0, len(T_Obs_diag_filterJ)):
                if abs(Xaxis_J[truncs] - Xaxis_J_mean)<=Xaxis_J_std :
                    T_Obs_diag_filterJ_trunc.append(T_Obs_diag_filterJ[truncs])
        
        
        
            
        
            counts, bins = np.histogram(T_Obs_diag_filterJ_trunc,51)
            bins=bins+(bins[1]-bins[0])/2
            
            plt.hist(T_Obs_diag_filterJ_trunc,51)
            if FitOffdiag=='G':
                try:
                    poptdiagJn=scipy.optimize.curve_fit(cfitNorm,  bins[0:-1], counts,p0=[max(counts), 0.0, 0.0006],maxfev=5000)
                    plt.plot(bins[0:-1],  poptdiagJn[0][0] *  np.exp(-((bins[0:-1] - poptdiagJn[0][1])**2)/poptdiagJn[0][2]), label='var='+str((round(poptdiagJn[0][2],4))))
                    perrJn=np.sqrt(np.diag(poptdiagJn[1]))
                except:
                    print('Skip Gaussian fit')
            else:
                try:
                    poptdiagJn=scipy.optimize.curve_fit(cfitLorentz,  bins[0:-1], counts,p0=[max(counts), 0.0, 0.0006],maxfev=5000)
                    plt.plot(bins[0:-1],  poptdiagJn[0][0] *(1/np.pi)*( poptdiagJn[0][2]/((bins[0:-1]- poptdiagJn[0][1])**2+ poptdiagJn[0][2]**2)), label='gamma='+str((round(poptdiagJn[0][2],4))))
                except:
                    print('Skip Lorentz fit')                
            title ='Q='+str(nqubits)+' '+str(Obs_name)+ 'Histogram Diagonal absT elements j=' +str(j)+'_transition_Delta'+str(Delta)
            plt.title(title)
            plt.xlabel('Energy density')
            plt.ylabel('Matrix element')
            plt.legend()
            plt.savefig('Heis_'+Obs_name+'_plots\\'+title+'.jpg',dpi=300) 
            plt.show()
    
            DiagGaussFits.append([j,poptdiagJn[0][2],perrJn[2]])

    

    
    omegacut_axis_G=[]
    omegacut_G=[]
    
    
    # actual_jj=[]
    
    ######ALT ATTEMPT AT OFFDIAG
    with open('Heis_'+Obs_name+'\\Q='+str(nqubits)+'jjs_Delta='+str(Delta)+'.pickle', 'rb') as f:
        [unique_jj,actual_jj]=pickle.load(f)   
    
    
    
    OffdiagGaussFits=[]
    
    for j in range(0, len(unique_jj)):
        
        
        
        try:
        
            title ='Q='+str(nqubits)+' '+str(Obs_name)+ 'Scatter offdiagonal  elements s=' +str(list(unique_jj[j]))+'_transition_Delta'+str(Delta)
            with open('Heis_'+Obs_name+'\\'+title+'.pickle', 'rb') as f:
                [Obs_offdiag_filterM_EsX, Obs_offdiag_filterM_EsY,Obs_offdiag_filterM]=pickle.load(f)
                
                
    
    
    
    
    
            
            
            Obs_offdiag_filterM_BG=[]
            Obs_offdiag_filterM_omegawindow=[]
            for iii in range(0,len(Obs_offdiag_filterM)):
                if abs(Obs_offdiag_filterM_EsX[iii]-Obs_offdiag_filterM_EsY[iii])<=HistWindowW and abs(Obs_offdiag_filterM_EsX[iii]+Obs_offdiag_filterM_EsY[iii])<=HistWindowL : 
                    Obs_offdiag_filterM_omegawindow.append(Obs_offdiag_filterM[iii])
                # if abs(Obs_offdiag_filterM_EsX[iii])<=HistWindowW and abs(Obs_offdiag_filterM_EsY[iii])<=HistWindowW  : 
                #     Obs_offdiag_filterM_omegawindow.append(Obs_offdiag_filterM[iii])
                if abs(Obs_offdiag_filterM_EsX[iii]-Obs_offdiag_filterM_EsY[iii]+HistWindowBGOffset)<=(HistWindowW) and abs(Obs_offdiag_filterM_EsX[iii]+Obs_offdiag_filterM_EsY[iii])<=HistWindowL : 
                    Obs_offdiag_filterM_BG.append(Obs_offdiag_filterM[iii])
                
            counts, bins = np.histogram(Obs_offdiag_filterM_omegawindow,61)
            counts2=[]
            bins2=[]
            
            countmax=np.sort(counts)[-2]
            for c in range(0,len(counts)):
                if counts[c]>=0.01*countmax:
                    startc=c
                    break
            cmid=list(counts).index(countmax)
            
            counts2=counts[startc:startc+1+2*(cmid-startc)]
            bins2=bins[startc:startc+2+2*(cmid-startc)]
            
            
            plt.hist(bins2[:-1], bins2, weights=counts2)
            bins2=bins2+(bins2[1]-bins2[0])/2
            try:
                poptdiagMn=scipy.optimize.curve_fit(cfitNorm,  bins2[0:-1], counts2,p0=[max(counts2), 0.0, 0.0006],maxfev=5000)
                plt.plot(bins2[0:-1],  poptdiagMn[0][0] *  np.exp(-((bins2[0:-1] - poptdiagMn[0][1])**2)/poptdiagMn[0][2]), label='var='+str((round(poptdiagMn[0][2],6))))
                perrMn=np.sqrt(np.diag(poptdiagMn[1]))
                OffdiagGaussFits.append([actual_jj[j],poptdiagMn[0][2],perrMn[2]])
            except:
                print('Skip Gaussian fit')
            title ='Q='+str(nqubits)+' '+str(Obs_name)+ 'Histogram offdiagonal elements s=' +str(unique_jj[j])+'_transition_Delta'+str(Delta)
            plt.title(title)
            plt.xlabel('Matrix element')
            plt.ylabel('Count')
            plt.legend()
            plt.savefig('Heis_'+Obs_name+'_plots\\'+title+'.jpg',dpi=300) 
            plt.show()
            
            
            plt.hist(Obs_offdiag_filterM_BG,41)
            title ='Q='+str(nqubits)+' '+str(Obs_name)+ 'Histogram BG offdiagonal elements s=' +str(unique_jj[j])+'_transition_Delta'+str(Delta)
            plt.title(title)
            plt.xlabel('Matrix element')
            plt.ylabel('Count')
            plt.legend()
            plt.show()
            
            
            fig = plt.figure(figsize=(12, 12))
            ax = fig.add_subplot(projection='3d')
          
            
            ax.scatter3D(Obs_offdiag_filterM_EsX, Obs_offdiag_filterM_EsY, Obs_offdiag_filterM, c=abs(np.array(Obs_offdiag_filterM)), cmap='hot')
            title ='Q='+str(nqubits)+' '+str(Obs_name)+ 'Scatter offdiagonal  elements s=' +str(unique_jj[j])+'_transition_Delta'+str(Delta)
            plt.title(title)
            plt.xlabel('Ed')
            plt.ylabel('Ed')
            plt.savefig('Heis_'+Obs_name+'_plots\\'+title+'.jpg',dpi=300) 
            plt.show()
            
    
            if DoCG:
    
                title ='Q='+str(nqubits)+' '+str(Obs_name)+ 'Scatter offdiagonal CG squared elements  jj=' +str(list(unique_jj[j]))+'_transition_Delta'+str(Delta)
                with open('Heis_'+Obs_name+'\\'+title+'.pickle', 'rb') as f:
                    [X_unique, Y_unique,Obs_offdiag_filterM_2D_CG]=pickle.load(f)
                    
                # Obs_offdiag_filterM_2D=np.zeros([len(X_unique),len(Y_unique)])
                # for ii in range(0,len(Obs_offdiag_filterM)):
                #     Xind=X_unique.index(Obs_offdiag_filterM_EsX[ii])
                #     Yind=Y_unique.index(Obs_offdiag_filterM_EsY[ii])
                #     Obs_offdiag_filterM_2D[Xind,Yind]=Obs_offdiag_filterM[ii]
                    
                # Obs_offdiag_filterM_2D_BG=np.zeros([len(X_unique),len(Y_unique)])
                # if ((len(X_unique))>0 and (len(Y_unique))>0):
                #     Ewindow_CG_X=CGwindow*(X_unique[-1]-X_unique[0])
                #     Ewindow_CG_Y=CGwindow*(Y_unique[-1]-Y_unique[0])
                #     BackgroundAvOpt(X_unique,Y_unique,Obs_offdiag_filterM_2D,Obs_offdiag_filterM_2D_BG,Ewindow_CG_X,Ewindow_CG_Y)
                    
                    
                Xmesh, Ymesh = np.meshgrid(X_unique,Y_unique)
                fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
                
               
           
                surf = ax.plot_surface((Xmesh), (Ymesh), np.transpose(np.reshape(Obs_offdiag_filterM_2D_CG,[len(X_unique),len(Y_unique)])), cmap=cm.coolwarm,linewidth=0, antialiased=False)
              
                
                # Add a color bar which maps values to colors.
                fig.colorbar(surf, shrink=0.9, aspect=5)
                
          
              
                
               
                title ='Q='+str(nqubits)+' '+str(Obs_name)+ 'Scatter offdiagonal CG squared elements  jj=' +str(unique_jj[j])+'_transition_Delta'+str(Delta)
                plt.title(title)
                plt.xlabel('Ed')
                plt.ylabel('Ed')
                plt.savefig('Heis_'+Obs_name+'_plots\\'+title+'.jpg',dpi=300) 
                plt.show()          
            
    
    
        
                omegacut=np.zeros(len(Obs_offdiag_filterM_2D_CG))
                omegacut_axis=np.zeros(len(Obs_offdiag_filterM_2D_CG))
                
                # X_zero = find_nearest(X_unique,0 )
                # Y_zero = find_nearest(Y_unique,0 )
                
                ratiocut=len(X_unique)/len(Y_unique)
                
                for i in range(0,len(Obs_offdiag_filterM_2D_CG)):
                    omegacut[i]=Obs_offdiag_filterM_2D_CG[i,(Obs_offdiag_filterM_2D_CG.shape[1])-round(i/ratiocut)-1]
                    omegacut_axis[i]=X_unique[i]-Y_unique[(Obs_offdiag_filterM_2D_CG.shape[1])-round(i/ratiocut)-1]
                
                omegacut_G.append(omegacut)
                omegacut_axis_G.append(omegacut_axis)
                    
    
            #Obs_offdiag_filterM_EsX, Obs_offdiag_filterM_EsY, Obs_offdiag_filterM
            
            # offdiag_BGwindow=[]
            # for iii in range(0,len(Obs_offdiag_filterM_EsX)):
            #     EX=Obs_offdiag_filterM_EsX[iii]
            #     EY=Obs_offdiag_filterM_EsY[iii]
            #     if EX>0.2 and EX<=(0.2+0.02):
            #         if EY<-0.2 and EY>=(-0.2-0.02):
            #             offdiag_BGwindow.append(Obs_offdiag_filterM[iii])
            
            # plt.hist(offdiag_BGwindow,50)
            # plt.show()
        except:
            pass
    if DoCG:
        
        for j in range(0,len(actual_jj)):
            if max(omegacut_G[j])>0:
                plt.plot(omegacut_axis_G[j],omegacut_G[j],label='s,s` ='+str(unique_jj[j]))
        plt.xlabel('Omega')
        plt.ylabel('|T|^2')
        plt.legend()
        title ='Q='+str(nqubits)+' '+str(Obs_name)+ 'Omega cut all'+'_transition_Delta'+str(Delta)
        plt.savefig('Heis_'+Obs_name+'_plots\\'+title+'.jpg',dpi=300)
        plt.show()
        
        for j in range(0,len(actual_jj)):
            if max(omegacut_G[j])>0:
                plt.plot(omegacut_axis_G[j],omegacut_G[j],label='s,s` ='+str(unique_jj[j]))
                plt.xlabel('Omega')
                plt.ylabel('|T|^2')
                plt.legend()
                title ='Q='+str(nqubits)+' '+str(Obs_name)+ 'Omega cut'+'_transition_Delta'+str(Delta)
                plt.savefig('Heis_'+Obs_name+'_plots\\'+title+'.jpg',dpi=300)
                plt.show()
    
        
        for j in range(0,len(actual_jj)):
            if max(omegacut_G[j])>0:
                omegacut_G_assym=np.zeros(len((omegacut_G[j])))
                for jjj in range(0,len((omegacut_G[j]))):
                    omegacut_G_assym[jjj]= abs(omegacut_G[j][jjj] - omegacut_G[j][-jjj -1])/1#max(omegacut_G[j][:])
                plt.plot(omegacut_axis_G[j],  omegacut_G_assym ,label='s,s` ='+str(unique_jj[j]))
        plt.xlabel('Omega')
        plt.ylabel('|T|^2 relative assymetry')
        plt.legend()
        title ='Q='+str(nqubits)+' '+str(Obs_name)+ 'Omega cut all assym_'+'transition_Delta'+str(Delta)
        plt.savefig('Heis_'+Obs_name+'_plots\\'+title+'.jpg',dpi=300)
        plt.show()

    
    # for j in range(0,len(unique_jj)):
    #     if max(omegacut_G[j])>0:
    #         plt.plot(omegacut_axis_G[j],omegacut_G[j],label='s,s` ='+str(unique_jj[j]))
    #         plt.show()
    

Xratio=[]
Yratio=[]
Errratio=[]
for i in range(0, len(DiagGaussFits)):
    try:
        j=DiagGaussFits[i][0]
        diagVar=DiagGaussFits[i][1]
        diagErr=DiagGaussFits[i][2]
        
        for e in OffdiagGaussFits:
            if e[0][0]==j:
                offdiagVar=e[1]
                offdiagErr=e[2]
                break
        Xratio.append(j)
        Yratio.append(diagVar/offdiagVar)
        Errratio.append(np.sqrt((diagErr**2 +offdiagErr**2)/2))
    except:
        pass
    
try:
    title ='Q='+str(nqubits)+' '+str(Obs_name)+ 'VarianceRatios'
    plt.errorbar(Xratio, Yratio,  yerr = Errratio )
    plt.xlabel('j')
    plt.ylabel('Diag to Offdiag variance ratio')
    plt.savefig('Heis_'+Obs_name+'_plots\\'+title+'.jpg',dpi=300)
    plt.show()
    
    print(DiagGaussFits)
    print(OffdiagGaussFits)
except:
    pass

with open('Q='+str(nqubits)+'DOS.pickle', 'wb') as f:
    pickle.dump([densityOSall,DiagGaussFits, DOSwindow],f)
    