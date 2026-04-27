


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

def pauli_kron_two(sigma1,sigma2,n,pair):
    arr=[np.array([[1,0],[0,1]],dtype=np.complex64)]*n
    arr[pair[0]]=sigma1
    arr[pair[1]]=sigma2
    outvar=arr[0]
    for ll in range(1,n):
            outvar=np.kron(outvar,arr[ll])
    return outvar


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

nqubitsA=[12]
Obs_name='ObsT20mid'
DoCG=False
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

    if nqubits==14 and True:
        with open('14Q_EsolvedHeis_XYZtransition_Delta'+str(Delta)+'.pickle', 'rb') as f:
            [enrgy_val_i, enrgy_vec_i]=pickle.load(f)
    elif nqubits==12 and True:
        with open('12Q_EsolvedHeis_XYZtransition_Delta'+str(Delta)+'.pickle', 'rb') as f:
            [enrgy_val_i, enrgy_vec_i]=pickle.load(f)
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
             
            
            Heff=Heff  + Bfield_z*pauli_single(z,ii,nqubits)
            Heff=Heff  + Bfield_y*pauli_single(y,ii,nqubits)
            Heff=Heff  + Bfield_x*pauli_single(x,ii,nqubits)
         
        Heff=Heff  + Bfield_z*pauli_single(z,nqubits-2,nqubits)
        Heff=Heff  + Bfield_z*pauli_single(z,nqubits-1,nqubits)
        
        Heff=Heff  + Bfield_y*pauli_single(y,nqubits-2,nqubits)
        Heff=Heff  + Bfield_y*pauli_single(y,nqubits-1,nqubits)
        
        Heff=Heff  + Bfield_x*pauli_single(x,nqubits-2,nqubits)
        Heff=Heff  + Bfield_x*pauli_single(x,nqubits-1,nqubits)
        
        #Heff=Heff +((1+random_frac*rnd.random())/(1+random_frac))*J *( (pauli_kron(z,nqubits,[nqubits-1,0]))  + (pauli_kron(x,nqubits,[nqubits-1,0]))  + (pauli_kron(y,nqubits,[nqubits-1,0]))) +((1+random_frac*rnd.random())/(1+random_frac))*(J/2) * ((pauli_kron(z,nqubits,[nqubits-1,1]))  + (pauli_kron(x,nqubits,[nqubits-1,1]))  + (pauli_kron(y,nqubits,[nqubits-1,1])))  
        
        #Heff=Heff- h*pauli_single(z,nqubits-1,nqubits) - g*pauli_single(x,nqubits-1,nqubits) #last on-site
        
        #Heff=Heff -((4+rnd.random())/5)*J *(pauli_kron(z,nqubits,[nqubits-1,0])) #open BC
        
       
          
    
                
        enrgy_val_i, enrgy_vec_i=LA.eigh(Heff)
        
        # with open(str(nqubits)+'Q_EsolvedHeis_XYZtransition_Delta'+str(Delta)+'.pickle', 'wb') as f:
        #     pickle.dump([enrgy_val_i, enrgy_vec_i],f)
     
    x_tot=0.5*sp.csc_matrix(pauli_sum(x,nqubits))
    y_tot=0.5*sp.csc_matrix(pauli_sum(y,nqubits))
    z_tot=0.5*sp.csc_matrix(pauli_sum(z,nqubits))   
    
    S2=x_tot@x_tot+y_tot@y_tot+z_tot@z_tot
     
    S2_vals=np.zeros([dim])
    
    
    E_S2_m=np.zeros([dim,3])
    
    for i in range(0,dim):
        S2_vals[i]=np.real(np.conjugate(np.transpose(enrgy_vec_i[:,i]))@S2@enrgy_vec_i[:,i])
        
        E_S2_m[i,1]=round(S2_vals[i])
        E_S2_m[i,0]=enrgy_val_i[i]
        E_S2_m[i,2]=round(np.real(np.conjugate(np.transpose(enrgy_vec_i[:,i]))@z_tot@enrgy_vec_i[:,i])[0,0])
    
    S2_eval, S2_evec=LA.eigh(S2.toarray())
    
    enrgy_val_i=np.real(enrgy_val_i)
    enrgy_val_i=enrgy_val_i.round(decimals=10)
    uniqueE, countsE = np.unique(enrgy_val_i, return_counts=True)#counts the degeneracy
            
    
    E_mean=np.mean(enrgy_val_i)
   

    
    enrgy_vec=enrgy_vec_i
    enrgy_val=enrgy_val_i
    
    E_mean=np.mean(enrgy_val)
    E_std=np.std(enrgy_val)
    
    #center_offset=int((1/6)*dim)
    bot_cutoff=find_nearest(enrgy_val,E_mean-E_std/2)[1]
    top_cutoff=find_nearest(enrgy_val,E_mean+E_std/2)[1]
    
    enrgy_val_center=enrgy_val[bot_cutoff:top_cutoff]
    enrgy_vec_center=enrgy_vec[:,bot_cutoff:top_cutoff]
    #center_shift=int(0.4*dim)

    
    
    dim_center=len(enrgy_val_center)
    
    enrgy_gaps=np.zeros([len(enrgy_val_center)])
    
  #  enrgy_gapsU=np.zeros([len(uniqueE)-1])
    
    for i in range(0,len(enrgy_val_center)-1):
        enrgy_gaps[i]=enrgy_val_center[i+1]-enrgy_val_center[i]
    
    enrgy_gaps=enrgy_gaps/np.mean(enrgy_gaps)
    
    enrgy_gaps_sorted=np.sort(enrgy_gaps)
    
    


    
    
    if Obs_name=='ObsT10mid':
        ObsT10mid=pauli_single(z,nqubits//2,nqubits)/2
        ObsT10mid_basis=np.conjugate(np.transpose(enrgy_vec))@ObsT10mid@enrgy_vec
        
        Obs=ObsT10mid
        Obs_basis=ObsT10mid_basis
        
        j3=1
        m3=0
    elif Obs_name=='ObsT11mid':
        ObsT11mid=pauli_single(x+1j*y,nqubits//2,nqubits)/np.sqrt(2)
        ObsT11mid_basis=np.conjugate(np.transpose(enrgy_vec))@ObsT11mid@enrgy_vec
        
        Obs=ObsT11mid
        Obs_basis=ObsT11mid_basis
        
        j3=1
        m3=1 
    elif Obs_name=='ObsT20mid':
        ObsT20mid=pauli_kron(z,nqubits,[nqubits//2,nqubits//2 +1]) +pauli_kron_two((x+1j*y)/np.sqrt(2),(x-1j*y)/np.sqrt(2),nqubits,[nqubits//2,nqubits//2 +1])+pauli_kron_two((x-1j*y)/np.sqrt(2),(x+1j*y)/np.sqrt(2),nqubits,[nqubits//2,nqubits//2 +1])
        ObsT20mid=ObsT20mid/np.sqrt(24)
        ObsT20mid_basis=np.conjugate(np.transpose(enrgy_vec))@ObsT20mid@enrgy_vec
        
        Obs=ObsT20mid
        Obs_basis=ObsT20mid_basis
        
        j3=2
        m3=0
    
    elif Obs_name=='ObsT00mid':
        ObsT00mid=pauli_kron(z,nqubits,[nqubits//2,nqubits//2 +1]) + 2*pauli_kron_two((x+1j*y)/np.sqrt(2),(x-1j*y)/np.sqrt(2),nqubits,[nqubits//2,nqubits//2 +1])+2*pauli_kron_two((x-1j*y)/np.sqrt(2),(x+1j*y)/np.sqrt(2),nqubits,[nqubits//2,nqubits//2 +1])
        ObsT00mid=-ObsT00mid/np.sqrt(12)
        ObsT00mid_basis=np.conjugate(np.transpose(enrgy_vec))@ObsT00mid@enrgy_vec
        
        Obs=ObsT00mid
        Obs_basis=ObsT00mid_basis
        
        j3=0
        m3=0
    
    
    E_density=np.zeros(len(enrgy_val))
    
    for i in range(0,len(enrgy_val)):
        E_density[i]=enrgy_val[i]/nqubits
    
    E_dens_focus_ind=len(E_density)//2 
    E_dens_focus=E_density[E_dens_focus_ind]
    
    w=0
    
    

   
 

    E_dens_focus_top=find_nearest(E_density,E_dens_focus+E_window )[1]
    E_dens_focus_bot=find_nearest(E_density,E_dens_focus-E_window )[1]
    
    E_dens_focus_hwidth=(E_dens_focus_top-E_dens_focus_bot)//2
    
    

    
    E_dens_focus_vals=E_density[E_dens_focus_bot:E_dens_focus_top]
    dim_focus=len(E_dens_focus_vals)
    
    
    Obs_diag=np.zeros(dim_focus)
    Obs_offdiag=np.zeros([dim_focus,dim_focus])
   
    Obs_diag_raw=np.zeros(dim_focus) 
    
    
    for i in range(0,dim_focus):
        Obs_diag_raw[i]=(Obs_basis[i+E_dens_focus_bot,i+E_dens_focus_bot])
    
    Obs_offdiag_list=[]
    Obs_offdiag_EX_list=[]
    Obs_offdiag_EY_list=[]
    for i in range(0,dim_focus):
        for j in range(0,dim_focus):
            if i!=j:
                Obs_offdiag[i,j]=(Obs_basis[i+E_dens_focus_bot,j+E_dens_focus_bot])
                Obs_offdiag_list.append(Obs_offdiag[i,j])
                Obs_offdiag_EX_list.append(E_dens_focus_vals[i])
                Obs_offdiag_EY_list.append(E_dens_focus_vals[j])
    
    #PLUG IN TFIM AND CHECK SCATTER3D
    
    fig = plt.figure(figsize=(12, 12))
    ax = fig.add_subplot(projection='3d')
  
    
    ax.scatter3D(Obs_offdiag_EX_list, Obs_offdiag_EY_list, Obs_offdiag_list, c=abs(np.array(Obs_offdiag_list)), cmap='hot')
    plt.xlabel('Ed')
    plt.ylabel('Ed')
    plt.show()
    
    Xaxis_focus=E_dens_focus_vals
    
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
        
        
    Obs_offdiag=np.array(Obs_offdiag)
    Obs_diag=np.array(Obs_diag)
    
    Obs_diag=np.real(Obs_diag)
    Obs_offdiag=np.real(Obs_offdiag)
   
    
    counts, bins = np.histogram(Obs_diag,hist_size)
    bins=bins+(bins[1]-bins[0])/2
    
    diag_hists[kkk,:]=bins
    diag_counts[kkk,:]=counts
    
    poptdiag=scipy.optimize.curve_fit(cfitNorm,  bins[0:-1], counts,p0=[max(counts), 0.0, 0.0006],maxfev=5000)
    
    perr_diag = np.sqrt(np.diag(poptdiag[1]))
    R2_diag=r2_score( counts, poptdiag[0][0] *  np.exp(-((bins[0:-1] - poptdiag[0][1])**2)/poptdiag[0][2]))
   
    
   
    vars_diag[kkk]=poptdiag[0][2]
    vars_err_diag[kkk]=perr_diag[2]
    
    # plt.hist(Obs_diag,hist_size)
    # plt.plot(bins[0:-1],  poptdiag[0][0] *  np.exp(-((bins[0:-1] - poptdiag[0][1])**2)/poptdiag[0][2]), label='var='+str((round(poptdiag[0][2],4))))
    # title='Q='+str(nqubits)+' '+str(Obs_name)+'Diagonal minus trend Histogram delta E='+str(round(E_window,3))+'_transition_Delta'+str(Delta)
    # plt.title(title)
    # plt.xlabel('Value')
    # plt.ylabel('Count')
    # plt.legend()
    # plt.savefig('Heis_'+Obs_name+'\\'+title+'.jpg',dpi=300)

    # plt.show()
    
    
    counts, bins = np.histogram(Obs_offdiag,hist_size)
    bins=bins+(bins[1]-bins[0])/2
    
    offdiag_hists[kkk,:]=bins
    offdiag_counts[kkk,:]=counts
    
    poptoffdiag=scipy.optimize.curve_fit(cfitNorm,  bins[0:-1], counts,p0=[max(counts), 0, 0.0003],maxfev=5000)
    R2_offdiag=r2_score( counts, poptoffdiag[0][0] *  np.exp(-((np.real(bins[0:-1]) - poptoffdiag[0][1])**2)/poptoffdiag[0][2]))
   
    perr_offdiag = np.sqrt(np.diag(poptoffdiag[1]))
    vars_offdiag[kkk]=poptoffdiag[0][2]
    vars_err_offdiag[kkk]=perr_offdiag[2]
    
    # plt.hist((Obs_offdiag),hist_size)
    # plt.plot(np.real(bins[0:-1]),  poptoffdiag[0][0] *  np.exp(-((bins[0:-1] - poptoffdiag[0][1])**2)/poptoffdiag[0][2]), label='var='+str((round(poptoffdiag[0][2],4))))
    # title='Q='+str(nqubits)+' '+str(Obs_name)+'Off-diagonal Histogram delta E='+str(round(E_window,3))+'_transition_Delta'+str(Delta)
    # plt.title(title)
    # plt.xlabel('Value')
    # plt.ylabel('Count')
    # plt.legend()
    # plt.savefig('Heis_'+Obs_name+'\\'+title+'.jpg',dpi=300)

    # plt.show()
        
    w=w+1
    
        
    
    
    
    
    title='Q='+str(nqubits)+' '+'Histogram '
    enrgy_gaps=enrgy_gaps_sorted[:]

    plt.plot(enrgy_gaps)
    title='Q='+str(nqubits)+' '+'Plot '+'_transition_Delta'+str(Delta)
    plt.title(title)
    plt.savefig('Heis_'+Obs_name+'\\'+title+'.jpg',dpi=300)

    plt.show()
    
    
        
    counts, bins = np.histogram(enrgy_gaps,hist_size_gaps)

    popt1 = scipy.optimize.curve_fit(GOE_beta1,  bins[0:-1], counts, p0=[100,1])
   
    perr1=np.sqrt(np.diag(popt1[1]))
    
    R2_1=r2_score( counts, popt1[0][0] * bins[0:-1] * np.exp(-popt1[0][1]*bins[0:-1]**2))
   
    popt2=scipy.optimize.curve_fit(Poisson,  bins[0:-1], counts)
    R2_2=r2_score( counts, popt2[0][0]  * np.exp(-popt2[0][1]*bins[0:-1]))
   
    if R2_1>=R2_2:
        popt=popt1
        fit_label='GOE'
    else:
        fit_label='Poisson'
        popt=popt2
    
    
    plt.hist(enrgy_gaps,hist_size_gaps)
    if fit_label=='GOE':
        plt.plot(bins[0:-1], popt[0][0] * bins[0:-1] * np.exp(-popt[0][1]*bins[0:-1]**2)  ,label=fit_label +' R2='+str(round(R2_1,3)))
    else:
        plt.plot(bins[0:-1], popt[0][0] * np.exp(-popt[0][1]*bins[0:-1])  ,label=fit_label+' R2='+str(round(R2_2,3)))
    plt.legend()
    title ='Q='+str(nqubits)+' '+str(Obs_name)+ 'Histogram fit to theory'+'_transition_Delta'+str(Delta)
    plt.title(title)
    plt.xlabel('Normalized energy gap')
    plt.ylabel('Count')
    plt.savefig('Heis_'+Obs_name+'\\'+title+'.jpg',dpi=300)

    plt.show()
    
    vars_ratio=vars_offdiag/vars_diag
    
    
    
    # plt.scatter(diag_hists[kkk,0:-1],diag_counts[kkk,:]/sum(diag_counts[kkk,:]), label='dE=')
    # plt.xlabel('Value')
    # plt.ylabel('Normalized count')
    # plt.legend()
    # title= 'Q='+str(nqubits)+' '+str(Obs_name)+ 'Diagonal Combined Histogram '+str(Obs_name)+'_transition_Delta'+str(Delta)
    # plt.title(title)
    # plt.savefig('Heis_'+Obs_name+'\\'+title+'.jpg',dpi=300)
    # plt.show()
    
   
    # plt.scatter(offdiag_hists[kkk,0:-1],offdiag_counts[kkk,:]/sum(offdiag_counts[kkk,:]), label='dE=')
    # plt.xlabel('Value')
    # plt.ylabel('Normalized count')
    # plt.legend()
    # title= 'Q='+str(nqubits)+' '+str(Obs_name)+ 'Off-diagonal Combined Histogram '+str(Obs_name)+'_transition_Delta'+str(Delta)
    # plt.title(title)
    # plt.savefig('Heis_'+Obs_name+'\\'+title+'.jpg',dpi=300)
    # plt.show()  
    
    
    
    Obs_diag_global=np.zeros(len(Obs_basis))
    for i in range(0,len(Obs_basis)):
        Obs_diag_global[i]=(Obs_basis[i,i])
    

    plt.scatter(E_density,Obs_diag_global)
    title='Q='+str(nqubits)+' '+Obs_name+' Diagonal element global'+'_transition_Delta'+str(Delta)
    plt.title(title)
    plt.xlabel('Energy density')
    plt.ylabel('Diagonal element')
    plt.savefig('Heis_'+Obs_name+'\\'+title+'.jpg',dpi=300)
    plt.show()

    with open('Heis_'+Obs_name+'\\'+title+'.pickle', 'wb') as f:
        pickle.dump([E_density,Obs_diag_global],f)  
    
    
    
    T_Obs_diag_raw=[]
    T_Obs_diag_Js=[]
    T_Obs_diag_EDs=[]
    T_nonzero_diag_inds=[]
    
   # WEtest=[]
    
    for i in range(0,len(Obs_diag_raw)):
        j1=round((-1 + np.sqrt(1+4*E_S2_m[i+E_dens_focus_bot,1]))/2)
        j2=j1
        m1=E_S2_m[i+E_dens_focus_bot,2]
        m2=m1
        
        print([j1,m1])
       
        try:
            cb=clebsch(j2,j3,j1,m2,m3,m1)
        except:
            cb=0
            
        if abs(cb)>0 and j2==m2 and j1==m1:
            T_nonzero_diag_inds.append(i)
            T_Obs_diag_Js.append(j1)
            T_Obs_diag_EDs.append(E_S2_m[i+E_dens_focus_bot,0]/nqubits)
            T_Obs_diag_raw.append(Obs_diag_raw[i]/cb)
            #WEtest.append([Obs_diag_raw[i]/cb,E_S2_m[i+E_dens_focus_bot,0],j1,m1,m2])
    
    
    
    plt.hist(T_Obs_diag_raw,50)
    title ='Q='+str(nqubits)+' '+str(Obs_name)+ 'Histogram Diagonal absT elements'+'_transition_Delta'+str(Delta)
    plt.title(title)
    plt.xlabel('Matrix element')
    plt.ylabel('Count')
    plt.savefig('Heis_'+Obs_name+'\\'+title+'.jpg',dpi=300)
    plt.show()


    with open('Heis_'+Obs_name+'\\'+title+'.pickle', 'wb') as f:
        pickle.dump([T_Obs_diag_raw],f)       
    
    with open('Heis_'+Obs_name+'\\Q='+str(nqubits)+'T_Obs_diag_Js'+'_Delta='+str(Delta)+'.pickle', 'wb') as f:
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
        
        with open('Heis_'+Obs_name+'\\Q='+str(nqubits)+'T_Obs_diag_filterJ='+str(j)+'_Delta='+str(Delta)+'.pickle', 'wb') as f:
            pickle.dump([Xaxis_J,T_Obs_diag_filterJ],f)    
        
    title ='Q='+str(nqubits)+' '+str(Obs_name)+ 'scatter Diagonal absT elements global by j'+'_transition_Delta'+str(Delta)
    plt.title(title)
    plt.xlabel('Energy density')
    plt.ylabel('Matrix element')
    plt.legend()
    plt.savefig('Heis_'+Obs_name+'\\'+title+'.jpg',dpi=300) 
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
                
            title ='Q='+str(nqubits)+' '+str(Obs_name)+ 'Histogram Diagonal absT elements j=' +str(j)+'_transition_Delta'+str(Delta)
            plt.title(title)
            plt.xlabel('Energy density')
            plt.ylabel('Matrix element')
            plt.legend()
            plt.savefig('Heis_'+Obs_name+'\\'+title+'.jpg',dpi=300) 
            plt.show()
    

    
    
    T_Obs_offdiag_raw=np.zeros([len(Obs_offdiag),len(Obs_offdiag)])
    T_nonzero_offdiag_mask=np.zeros([len(Obs_offdiag),len(Obs_offdiag)])
    T_nonzero_offdiag_jm=np.zeros([len(Obs_offdiag),len(Obs_offdiag),4])
    T_nonzero_offdiag_j=np.zeros([len(Obs_offdiag),len(Obs_offdiag),2])
    T_nonzero_offdiag_j_list=[]
    T_nonzero_offdiag_jm_list=[]
    indslist=[]
    T_Obs_offdiag_masked=[]
    EX_list=[]
    EY_list=[]
    WEtest=[]
    for i in range(0,len(Obs_offdiag)):
        for j in range(0,len(Obs_offdiag)):
            if i!=j:
                j1=round((-1 + np.sqrt(1+4*E_S2_m[i+E_dens_focus_bot,1]))/2)
                j2=round((-1 + np.sqrt(1+4*E_S2_m[j+E_dens_focus_bot,1]))/2)
                m1=E_S2_m[i+E_dens_focus_bot,2]
                m2=E_S2_m[j+E_dens_focus_bot,2]
                
                #print([j1,m1])
                
    
                cbfail=False
                try:
                    cb=clebsch(j2,j3,j1,m2,m3,m1)
                except:
                    cbfail=True
                    
                if abs(cb)>0 and cbfail==False and j2==m2 and j1==m1:
                    #cb=1
                    T_nonzero_offdiag_mask[i,j]=1
                    T_nonzero_offdiag_jm[i,j,:]=[j1,j2,m1,m2]
                    T_nonzero_offdiag_j[i,j,:]=[j1,j2]
                    T_nonzero_offdiag_j_list.append([j1,j2])
                    T_nonzero_offdiag_jm_list.append([j1,j2,m1,m2])
                    indslist.append([i,j])
                    T_Obs_offdiag_masked.append(Obs_offdiag[i,j]/cb)
                    T_Obs_offdiag_raw[i,j]=(Obs_offdiag[i,j]/cb)
                    EX_list.append(E_S2_m[i+E_dens_focus_bot,0]/nqubits)
                    EY_list.append(E_S2_m[j+E_dens_focus_bot,0]/nqubits)
                    WEtest.append([Obs_offdiag[i,j]/cb,E_S2_m[i+E_dens_focus_bot,0],E_S2_m[j+E_dens_focus_bot,0],j1,j2,m1,m2])
    
    Ed_local=np.zeros(len(T_Obs_offdiag_raw))
    
    for i in range(0,len(T_Obs_offdiag_raw)):
        Ed_local[i]=E_S2_m[i+E_dens_focus_bot,0]/nqubits
            
    
        
        
    # for i in range(0,len(T_Obs_offdiag_raw)):
    #     if T_nonzero_offdiag_mask[i,len(T_Obs_offdiag_raw)-1-i]==1:
    #         plt.scatter((Ed_local[i] - Ed_local[len(T_Obs_offdiag_raw)-1-i]), T_Obs_offdiag_raw[i,len(T_Obs_offdiag_raw)-1-i])
    
    # plt.show()

    unique_jj = [list(x) for x in set(tuple(x) for x in T_nonzero_offdiag_j_list)]
    
    unique_jjmm = [list(x) for x in set(tuple(x) for x in T_nonzero_offdiag_jm_list)]
    

            
            
            
            
            #Course grained window
    #Ewindow_CG=0.25
    
    unique_jj_cpy=unique_jj
    for temp in unique_jj:
        if temp[1]!=temp[0]:
            unique_jj_cpy.remove([temp[1],temp[0]])
    unique_jj=unique_jj_cpy
    
    omegacut_axis_G=[]
    omegacut_G=[]
    
    actual_jj=[]
    
    ######ALT ATTEMPT AT OFFDIAG
    
    for j in range(0, len(unique_jj)):
        Obs_offdiag_filterM=[]
        Obs_offdiag_filterM_EsX=[]
        Obs_offdiag_filterM_EsY=[]
        Obs_offdiag_filterM_Ms=[]
        for i in range(0,len(T_Obs_offdiag_masked)):
            if ((T_nonzero_offdiag_j_list[i][0] == unique_jj[j][0]) and (T_nonzero_offdiag_j_list[i][1] == unique_jj[j][1])) or ((T_nonzero_offdiag_j_list[i][0] == unique_jj[j][1]) and (T_nonzero_offdiag_j_list[i][1] == unique_jj[j][0])):
                Obs_offdiag_filterM_EsX.append(EX_list[i])
                Obs_offdiag_filterM_EsY.append(EY_list[i])
                Obs_offdiag_filterM.append(T_Obs_offdiag_masked[i])
        if len(Obs_offdiag_filterM)>1 and max(Obs_offdiag_filterM)>0.0001:
            actual_jj.append(unique_jj[j])
            plt.hist(Obs_offdiag_filterM,50)
            counts, bins = np.histogram(Obs_offdiag_filterM,50)
            bins=bins+(bins[1]-bins[0])/2
            try:
                poptdiagMn=scipy.optimize.curve_fit(cfitNorm,  bins[0:-1], counts,p0=[max(counts), 0.0, 0.0006],maxfev=5000)
                plt.plot(bins[0:-1],  poptdiagMn[0][0] *  np.exp(-((bins[0:-1] - poptdiagMn[0][1])**2)/poptdiagMn[0][2]), label='var='+str((round(poptdiagMn[0][2],4))))
            except:
                print('Skip Gaussian fit')
            title ='Q='+str(nqubits)+' '+str(Obs_name)+ 'Histogram offdiagonal elements s=' +str(unique_jj[j])+'_transition_Delta'+str(Delta)
            plt.title(title)
            plt.xlabel('Matrix element')
            plt.ylabel('Count')
            plt.savefig('Heis_'+Obs_name+'\\'+title+'.jpg',dpi=300) 
            plt.show()
            
            
            fig = plt.figure(figsize=(12, 12))
            ax = fig.add_subplot(projection='3d')
          
            
            ax.scatter3D(Obs_offdiag_filterM_EsX, Obs_offdiag_filterM_EsY, Obs_offdiag_filterM ,c=abs(np.array(Obs_offdiag_filterM)), cmap='hot')
            title ='Q='+str(nqubits)+' '+str(Obs_name)+ 'Scatter offdiagonal  elements s=' +str(unique_jj[j])+'_transition_Delta'+str(Delta)
            plt.title(title)
            plt.xlabel('Ed')
            plt.ylabel('Ed')
            plt.savefig('Heis_'+Obs_name+'\\'+title+'.jpg',dpi=300) 
            plt.show()
            
            with open('Heis_'+Obs_name+'\\'+title+'.pickle', 'wb') as f:
                pickle.dump([Obs_offdiag_filterM_EsX, Obs_offdiag_filterM_EsY,Obs_offdiag_filterM],f)
            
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
            
            
            if DoCG:
            
                if ((len(X_unique))>0 and (len(Y_unique))>0):
                    Ewindow_CG_X=CGwindow*(X_unique[-1]-X_unique[0])
                    Ewindow_CG_Y=CGwindow*(Y_unique[-1]-Y_unique[0])
                    CoarsegrainAvSqAlt(X_unique,Y_unique,Obs_offdiag_filterM_2D,Obs_offdiag_filterM_2D_CG,Ewindow_CG_X,Ewindow_CG_Y)
                    
                # for ii in range(0,(Obs_offdiag_filterM_2D).shape[0]):
                #     for jj in range(0,(Obs_offdiag_filterM_2D).shape[1]):
                #         X_bot=find_nearest(X_unique,X_unique[ii]-Ewindow_CG/2)[1]
                #         X_top=find_nearest(X_unique,X_unique[ii]+Ewindow_CG/2)[1]
                #         Y_bot=find_nearest(Y_unique,Y_unique[jj]-Ewindow_CG/2)[1]
                #         Y_top=find_nearest(Y_unique,Y_unique[jj]+Ewindow_CG/2)[1]
                #         for xx in range(X_bot,X_top):
                #             for yy in range(Y_bot,Y_top):
                #                 Obs_offdiag_filterM_2D_CG[ii,jj]=Obs_offdiag_filterM_2D_CG[ii,jj]+abs(Obs_offdiag_filterM_2D[xx,yy])**2
                #         Obs_offdiag_filterM_2D_CG[ii,jj]=Obs_offdiag_filterM_2D_CG[ii,jj]/((X_top-X_bot)*(Y_top-Y_bot))
                
                
                    Xmesh, Ymesh = np.meshgrid(X_unique,Y_unique)
                    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
                    
                   
               
                    surf = ax.plot_surface((Xmesh), (Ymesh), np.transpose(Obs_offdiag_filterM_2D_CG), cmap=cm.coolwarm,linewidth=0, antialiased=False)
                  
                    
                    # Add a color bar which maps values to colors.
                    fig.colorbar(surf, shrink=0.5, aspect=5)
                    
              
                  
                    
                   
                    title ='Q='+str(nqubits)+' '+str(Obs_name)+ 'Scatter offdiagonal CG squared elements  jj=' +str(unique_jj[j])+'_transition_Delta'+str(Delta)
                    plt.title(title)
                    plt.xlabel('Ed')
                    plt.ylabel('Ed')
                    plt.savefig('Heis_'+Obs_name+'\\'+title+'.jpg',dpi=300) 
                    plt.show()          
                    
                    
                    with open('Heis_'+Obs_name+'\\'+title+'.pickle', 'wb') as f:
                        pickle.dump([X_unique, Y_unique, Obs_offdiag_filterM_2D_CG],f)
    
                
                    omegacut=np.zeros(len(Obs_offdiag_filterM_2D_CG))
                    omegacut_axis=np.zeros(len(Obs_offdiag_filterM_2D_CG))
                    for i in range(0,min(len(X_unique),len(Y_unique))):
                        omegacut[i]=Obs_offdiag_filterM_2D_CG[i,min(len(X_unique),len(Y_unique))-i-1]
                        omegacut_axis[i]=X_unique[i]-Y_unique[min(len(X_unique),len(Y_unique))-i-1]
                    
                    omegacut_G.append(omegacut)
                    omegacut_axis_G.append(omegacut_axis)
                

          
    with open('Heis_'+Obs_name+'\\Q='+str(nqubits)+'jjs_Delta='+str(Delta)+'.pickle', 'wb') as f:
        pickle.dump([unique_jj,actual_jj],f)      
       
    if DoCG:
         
        for j in range(0,len(actual_jj)):
            if max(omegacut_G[j])>0:
                plt.plot(omegacut_axis_G[j],omegacut_G[j],label='s,s` ='+str(actual_jj[j]))
        plt.xlabel('Omega')
        plt.ylabel('|T|^2')
        plt.legend()
        title ='Q='+str(nqubits)+' '+str(Obs_name)+ 'Omega cut all'+'_transition_Delta'+str(Delta)
        plt.savefig('Heis_'+Obs_name+'\\'+title+'.jpg',dpi=300)
        plt.show()
    
        
        for j in range(0,len(actual_jj)):
            if max(omegacut_G[j])>0:
                omegacut_G_assym=np.zeros(len((omegacut_G[j])))
                for jjj in range(0,len((omegacut_G[j]))):
                    omegacut_G_assym[jjj]= abs(omegacut_G[j][jjj] - omegacut_G[j][-jjj -1])/1#max(omegacut_G[j][:])
                plt.plot(omegacut_axis_G[j],  omegacut_G_assym ,label='s,s` ='+str(actual_jj[j]))
        plt.xlabel('Omega')
        plt.ylabel('|T|^2 relative assymetry')
        plt.legend()
        title ='Q='+str(nqubits)+' '+str(Obs_name)+ 'Omega cut all assym_'+'transition_Delta'+str(Delta)
        plt.savefig('Heis_'+Obs_name+'\\'+title+'.jpg',dpi=300)
        plt.show()

    
  
    
    
    # AAAunique=np.unique(T_Obs_offdiag_masked)
    # countA=0
    # maxCountA=0
    # printA=[]
    # for i in range(0,len(AAAunique)):
    #     for j in range(0,len(WEtest)):
    #         if WEtest[j][0]==AAAunique[i]:
    #             printA.append(WEtest[j])
    #             countA=countA+1
    #     if countA>1:
    #         if maxCountA<countA:
    #             maxCountA=countA
    #         print(printA)
    #         print('\n')
    #     countA=0
    #     printA=[]
    
