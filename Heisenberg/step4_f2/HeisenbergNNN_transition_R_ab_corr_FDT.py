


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


# Es=[0, 0.1, 0.2, 0.3, 0.4]

FitOffdiag='G'
Obs1_name='ObsT10mid'
Obs2_name='ObsT10mid'

op_k=1

SolveH=False
DoCG=False
nqubitsA=[4]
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
    nqubits=nqubitsA[kkk]
    
    # with open(str(nqubits)+'Q_EsolvedHeisBlockD_Delta'+str(Delta)+'.pickle', 'rb') as f:
    #     [enrgy_val, enrgy_vec, E_S2_m] = pickle.load(f)
 
    # enrgy_vec=np.array(enrgy_vec, dtype=np.float16)


    with open('Q='+str(nqubits)+'DOS.pickle', 'rb') as f:
        [densityOSall,DiagGaussFits, DOSwindow] = pickle.load(f)

    # with open('Heis_'+Obs1_name+'\\Q='+str(nqubits)+'jjs_Delta='+str(Delta)+'.pickle', 'rb') as f:
    #     [unique_jj1,actual_jj1]=pickle.load(f)   
    
    # actual_jj1=np.sort(actual_jj1,0)
    
    # with open('Heis_'+Obs2_name+'\\Q='+str(nqubits)+'jjs_Delta='+str(Delta)+'.pickle', 'rb') as f:
    #     [unique_jj2,actual_jj2]=pickle.load(f)   
    
    # actual_jj2=np.sort(actual_jj2,0)
    

    # if actual_jj1==actual_jj2:
    #     print('actual_jj equal')
    # else:
    #     print('actual_jj not equal!!!!!!!!!!!!!!')
    
    OffdiagGaussFits=[]
    
    
    eigenstateS=1
    eigenstateM=0
    
    # with open('FDT\\'+str(nqubits)+'Q_EigensteteEnergy_S='+str(eigenstateS)+'_stateM='+str(0)+'.pickle', 'rb') as f:
    #     eigenstate_E= pickle.load(f)
    
    eigenstate_E=0
    
    
    
    actual_jj1=[]
    for k in range(-op_k,op_k+1):
        actual_jj1.append([eigenstateS,eigenstateS-k])
    
    for j in range(0, len(actual_jj1)):
        
        
        
        try:
            title ='Q='+str(nqubits)+' '+str(Obs1_name)+ 'Scatter offdiagonal  elements s=' +str(list(actual_jj1[j]))+'_transition_Delta'+str(Delta)
            with open('Heis_'+Obs1_name+'\\'+title+'.pickle', 'rb') as f:
                [Obs_offdiag_filterM_EsX1, Obs_offdiag_filterM_EsY1,Obs_offdiag_filterM1]=pickle.load(f)
        except:
            title ='Q='+str(nqubits)+' '+str(Obs1_name)+ 'Scatter offdiagonal  elements s=' +str(list([actual_jj1[j][1],actual_jj1[j][0]]))+'_transition_Delta'+str(Delta)
            with open('Heis_'+Obs1_name+'\\'+title+'.pickle', 'rb') as f:
                [Obs_offdiag_filterM_EsX1, Obs_offdiag_filterM_EsY1,Obs_offdiag_filterM1]=pickle.load(f)
            
            
        try:
            title ='Q='+str(nqubits)+' '+str(Obs2_name)+ 'Scatter offdiagonal  elements s=' +str(list(actual_jj1[j]))+'_transition_Delta'+str(Delta)
            with open('Heis_'+Obs2_name+'\\'+title+'.pickle', 'rb') as f:
                [Obs_offdiag_filterM_EsX2, Obs_offdiag_filterM_EsY2,Obs_offdiag_filterM2]=pickle.load(f)
        except:
            title ='Q='+str(nqubits)+' '+str(Obs2_name)+ 'Scatter offdiagonal  elements s=' +str(list([actual_jj1[j][1],actual_jj1[j][0]]))+'_transition_Delta'+str(Delta)
            with open('Heis_'+Obs2_name+'\\'+title+'.pickle', 'rb') as f:
                [Obs_offdiag_filterM_EsX2, Obs_offdiag_filterM_EsY2,Obs_offdiag_filterM2]=pickle.load(f)
    
    
    
    
    #f2 calculation
    
        for Ef2 in [eigenstate_E]:
            Ef2=Ef2/nqubits
            if True:#actual_jj1[j][0]==1:
        
                omegasf2=np.arange(0,2+ 0.025,0.025)
                # omegasf2=[0.2]
                f2_1=np.zeros(len(omegasf2))
                f2_2=np.zeros(len(omegasf2))
                R_AB=np.zeros(len(omegasf2))
                # f2=np.zeros(len(omegasf2))
            
                for iiii in range(len(omegasf2)):
                    dvalf2=0.05
                    
                    # Ef2=0.2
                    
                    omegaEf2=omegasf2[iiii]
                    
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
                    
                    
                    for p in range(len(Obs_offdiag_filterM_EsX1)):
                        if ((Obs_offdiag_filterM_EsX1[p]+Obs_offdiag_filterM_EsY1[p] )/2)<= (Ef2 +dvalf2) and ((Obs_offdiag_filterM_EsX1[p]+Obs_offdiag_filterM_EsY1[p] )/2)>= (Ef2 -dvalf2):
                            if ((Obs_offdiag_filterM_EsX1[p]-Obs_offdiag_filterM_EsY1[p])<= (omegaEf2 +dvalf2)  and  (Obs_offdiag_filterM_EsX1[p]-Obs_offdiag_filterM_EsY1[p])>= (omegaEf2 -dvalf2)) or ((Obs_offdiag_filterM_EsX1[p]-Obs_offdiag_filterM_EsY1[p])<= (-omegaEf2 +dvalf2)  and  (Obs_offdiag_filterM_EsX1[p]-Obs_offdiag_filterM_EsY1[p])>= (-omegaEf2 -dvalf2)):
                        # if abs(Ef2-(Obs_offdiag_filterM_EsX[p]+Obs_offdiag_filterM_EsY[p] )/2)<=dvalf2:
                         #     if abs(omegaEf2-(Obs_offdiag_filterM_EsX[p]-Obs_offdiag_filterM_EsY[p] ))<=dvalf2:
                                indsf2_1.append(p)
                                Esf2_1.append([Obs_offdiag_filterM_EsX1[p], Obs_offdiag_filterM_EsY1[p]])
                                # Esf2test.append([Obs_offdiag_filterM_EsX[p], Obs_offdiag_filterM_EsY[p]])
                                # print('AAAA')
                    
                    
                    usedinds=[]
                    for p in range(len(Esf2_1)):
                        try:
                            ind=Esf2_1.index([Esf2_1[p][1], Esf2_1[p][0]])
                            if ind > p:
                                indsf2pair1_1.append(indsf2_1[p])
                                indsf2pair2_1.append(indsf2_1[ind])
                                
                                # print('\n')
                                # print(Esf2[p])
                                # print(Esf2[ind])
                                # print(Obs_offdiag_filterM[indsf2pair1[-1]])
                                # print(Obs_offdiag_filterM[indsf2pair2[-1]])
                                # print('\n')
                                
                            # Esf2.remove([Esf2[p][1], Esf2[p][0]])
                        except:
                            pass
                        
                    c_nm=len(indsf2pair1_1)
                    
                    
                    
                    for p in range(len(indsf2pair1_1)):
                        f2_1[iiii]=f2_1[iiii]+Obs_offdiag_filterM1[indsf2pair1_1[p]]*Obs_offdiag_filterM1[indsf2pair2_1[p]]
                        # print('\n')
                        # print(Obs_offdiag_filterM[indsf2pair1[p]])
                        # print(Obs_offdiag_filterM[indsf2pair2[p]])
                        # print('\n')
                    
                    d=densityOSall[actual_jj1[j][0]+1]
                    countsDOS=d[0]
                    XDOS=d[1]
                    
                    [DOSval, DOSind]=find_nearest(XDOS, Ef2)
                    
                    DOS_f2=countsDOS[DOSind]/DOSwindow
                    
                    
                    
                    f2_1[iiii]=f2_1[iiii]*DOS_f2/c_nm
                    
                    
                    
                    ##do 2nd obs
                    
                    for p in range(len(Obs_offdiag_filterM_EsX2)):
                        if ((Obs_offdiag_filterM_EsX2[p]+Obs_offdiag_filterM_EsY2[p] )/2)<= (Ef2 +dvalf2) and ((Obs_offdiag_filterM_EsX2[p]+Obs_offdiag_filterM_EsY2[p] )/2)>= (Ef2 -dvalf2):
                            if ((Obs_offdiag_filterM_EsX2[p]-Obs_offdiag_filterM_EsY2[p])<= (omegaEf2 +dvalf2)  and  (Obs_offdiag_filterM_EsX2[p]-Obs_offdiag_filterM_EsY2[p])>= (omegaEf2 -dvalf2)) or ((Obs_offdiag_filterM_EsX2[p]-Obs_offdiag_filterM_EsY2[p])<= (-omegaEf2 +dvalf2)  and  (Obs_offdiag_filterM_EsX2[p]-Obs_offdiag_filterM_EsY2[p])>= (-omegaEf2 -dvalf2)):
                        # if abs(Ef2-(Obs_offdiag_filterM_EsX[p]+Obs_offdiag_filterM_EsY[p] )/2)<=dvalf2:
                         #     if abs(omegaEf2-(Obs_offdiag_filterM_EsX[p]-Obs_offdiag_filterM_EsY[p] ))<=dvalf2:
                                indsf2_2.append(p)
                                Esf2_2.append([Obs_offdiag_filterM_EsX2[p], Obs_offdiag_filterM_EsY2[p]])
                                # Esf2test.append([Obs_offdiag_filterM_EsX[p], Obs_offdiag_filterM_EsY[p]])
                                # print('AAAA')
                    
                    
                    usedinds=[]
                    for p in range(len(Esf2_2)):
                        try:
                            ind=Esf2_2.index([Esf2_2[p][1], Esf2_2[p][0]])
                            if ind > p:
                                indsf2pair1_2.append(indsf2_2[p])
                                indsf2pair2_2.append(indsf2_2[ind])
                                
                                # print('\n')
                                # print(Esf2[p])
                                # print(Esf2[ind])
                                # print(Obs_offdiag_filterM[indsf2pair1[-1]])
                                # print(Obs_offdiag_filterM[indsf2pair2[-1]])
                                # print('\n')
                                
                            # Esf2.remove([Esf2[p][1], Esf2[p][0]])
                        except:
                            pass
                        
                    c_nm=len(indsf2pair1_2)
                    
                    
                    
                    for p in range(len(indsf2pair1_2)):
                        f2_2[iiii]=f2_2[iiii]+Obs_offdiag_filterM2[indsf2pair1_2[p]]*Obs_offdiag_filterM2[indsf2pair2_2[p]]
                        # print('\n')
                        # print(Obs_offdiag_filterM[indsf2pair1[p]])
                        # print(Obs_offdiag_filterM[indsf2pair2[p]])
                        # print('\n')
                    
                    d=densityOSall[actual_jj1[j][0]+1]
                    countsDOS=d[0]
                    XDOS=d[1]
                    
                    [DOSval, DOSind]=find_nearest(XDOS, Ef2)
                    
                    DOS_f2=countsDOS[DOSind]/DOSwindow
                    
                    
                    
                    f2_2[iiii]=f2_2[iiii]*DOS_f2/c_nm
                    
                    
                    if Esf2_1!=Esf2_2:
                        print('Esf2 not equal!!!!!!!!!!!!!!')
                    
                    
                    for p in range(len(indsf2pair1_2)):
                        R_AB[iiii]=R_AB[iiii]+Obs_offdiag_filterM1[indsf2pair1_1[p]]*Obs_offdiag_filterM2[indsf2pair2_2[p]]
                        # print('\n')
                        # print(Obs_offdiag_filterM[indsf2pair1[p]])
                        # print(Obs_offdiag_filterM[indsf2pair2[p]])
                        # print('\n')
                    
                    d=densityOSall[actual_jj1[j][0]+1]
                    countsDOS=d[0]
                    XDOS=d[1]
                    
                    [DOSval, DOSind]=find_nearest(XDOS, Ef2)
                    
                    DOS_f2=countsDOS[DOSind]/DOSwindow
                    
                    
                    
                    R_AB[iiii]=R_AB[iiii]*DOS_f2/c_nm
                    R_AB[iiii]=R_AB[iiii]/(np.sqrt(f2_1[iiii]*f2_2[iiii]))
                    
                    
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
                    
                    
                  # fig = plt.figure(figsize=(12, 12))
                  # ax = fig.add_subplot(projection='3d')

                  # ax.scatter3D(Obs_offdiag_filterM_EsX1, Obs_offdiag_filterM_EsY1, Obs_offdiag_filterM1 ,c=abs(np.array(Obs_offdiag_filterM1)), cmap='hot')
                  # title ="test"
                  # plt.title(title)
                  # plt.xlabel('Ed')
                  # plt.ylabel('Ed')
                  # plt.show()
                    
                with open('FDT\\Q'+str(nqubits)+'f2_1_s='+str(actual_jj1[j])+str('EeigS=')+str(eigenstateS)+'_M='+str(eigenstateM)+'.pickle', 'wb') as f:
                    pickle.dump([f2_1,omegasf2,actual_jj1[j]], f)
                    
                with open('FDT\\Q'+str(nqubits)+'f2_2_s='+str(actual_jj1[j])+str('EeigS=')+str(eigenstateS)+'_M='+str(eigenstateM)+'.pickle', 'wb') as f:
                    pickle.dump([f2_2,omegasf2,actual_jj1[j]], f)
            
                with open('FDT\\Q'+str(nqubits)+'R_AB_s='+str(actual_jj1[j])+str('EeigS=')+str(eigenstateS)+'_M='+str(eigenstateM)+'.pickle', 'wb') as f:
                    pickle.dump([R_AB,omegasf2,actual_jj1[j]], f)
                    
                plt.plot(omegasf2,f2_1)
                title='Q= '+str(nqubits)+' f2  at '+' E='+str('EeigS=')+str(eigenstateS)+'_M='+str(eigenstateM)+' S='+str(actual_jj1[j][0])+' ' + str(Obs1_name)
                plt.ylabel('|f|^2 ')
                plt.xlabel('Omega')
                plt.title(title)
                # plt.savefig('Heis_'+Obs1_name+'_plots\\'+title+'.jpg',dpi=300) 
                plt.show()
    
                
    
                plt.plot(omegasf2,f2_2)
                title='Q= '+str(nqubits)+' f2  at E='+str(Ef2)+' S='+str(actual_jj1[j][0]) +' '+ str(Obs2_name)
                plt.ylabel('|f|^2 ')
                plt.xlabel('Omega')
                plt.title(title)
                # plt.savefig('Heis_'+Obs2_name+'_plots\\'+title+'.jpg',dpi=300) 
                plt.show()
          
                plt.plot(omegasf2,R_AB)
                title='Q= '+str(nqubits)+' f2  at E='+str(Ef2)+' S='+str(actual_jj1[j][0]) +' Corr' +str(Obs1_name) + str(Obs2_name)
                plt.ylabel('R_AB ')
                plt.xlabel('Omega')
                plt.title(title)
                # plt.savefig('Heis_'+Obs1_name+'_plots\\'+title+'.jpg',dpi=300) 
                # plt.savefig('Heis_'+Obs2_name+'_plots\\'+title+'.jpg',dpi=300) 
                plt.show()