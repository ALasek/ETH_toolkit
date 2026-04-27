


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



def cfitlin(x,a,b):
    return a*np.float64(x)+b

def cfit(x,a,b):
    return a*x**b

def cfit2(x,a,b,c):
    return (a*x**b)+c

def cfitNorm(x,a,mu,var):
    return a*np.exp(-((x-mu)**2)/var)


def find_nearest(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return [array[idx],idx]



    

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
            
            
        HERE
        
        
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
        
        HERE
            
        S2_pick=[]
        
        for iii in range(nqubits//2 +1):
            S2_pick.append(iii*(iii+1))
            
        

        
        for Ei, E0 in enumerate(Es):
            
            beta=betas[Ei]
                
            with open('FDT//Heis_'+Obs1_name+'_Q='+str(nqubits)+'f2_E_omegas_s='+str([2,2])+' E0='+str(E0)+'nu='+str(abs(0))+'.pickle', 'rb') as f:
                [f2_E_omega_ex,omegasf2_ex,j_ex,omega2_step_ex,omega_dvalf2] = pickle.load(f)
            
            HERE
            
            omega_resolution=int((omegasf2_ex[-1] - omegasf2_ex[0])/omega2_step_ex) + 1
        
            
            maxDOS=[]
            
       
            
            

        
            
            


            
            DOS_total=np.zeros(len(enrgy_val_i))
             
            densityOS(enrgy_val_i, DOS_total, DOSwindow)
            

        
            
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
                       
                    
                        with open('.//pickles//'+Obs1_name+'Q='+str(nqubits)+'OperatorObsBasisSplitassembleSavebyM.pickle', 'rb') as f:
                            Obs_basis = pickle.load(f)   
                    
                        HERE
                        
                        
                        # Obs_basis_t=Obs_basis
                        
                        
                        #not needed ?
                        # eigenvalues, eigenvectors = np.linalg.eigh(Heff.toarray())
                        
                        
                        # eigenstate_vec=eigenvectors[:,eigenstate_index]
                        # eigenstate_ED_direct = 
                        
                        with open('.//pickles//'+str(nqubits)+'Q_HeisBlockD_BlockcountsSavebyM.pickle', 'rb') as f:
                            blockcounts = pickle.load(f)
                        
                        with open('.//pickles//'+str(nqubits)+'Q_HeisBlockD_S='+str(int(s0))+'M='+str(statem)+'splitMSavebyM.pickle', 'rb') as f:
                            psisout = pickle.load(f)
                        
                        
                        HERE
                        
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
                                
                                HERE
                                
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
                            
                            HERE???
                            
                            print('Nr of Averaging estates: '+str(len(EaveragingStates)))
                            
                            writeLog('Nr of Averaging estates: '+str(len(EaveragingStates)),nqubits,logid)
                            
           
                    
                              

                else:
                    print('skip s=' +str(s0)+' no valid states')