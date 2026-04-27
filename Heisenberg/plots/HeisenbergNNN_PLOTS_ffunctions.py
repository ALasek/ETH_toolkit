#%%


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
import matplotlib
from mpl_toolkits.mplot3d import Axes3D

import os
import glob

import re

# Call a stylesheet to be used for all plots (but, this can be changed throughout the code too)
matplotlib.style.use('NAETH_graphs.mplstyle')
plt.rcParams['text.usetex'] = True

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
            
def count_elements_in_intervals(numbers, interval_size, start_point):
    # Initialize a list to store the counts for each interval
    interval_counts = [0]

    # Calculate the number of intervals needed
    num_intervals = int((max(numbers) - start_point) / interval_size) + 1

    # Iterate through each interval and count the elements in it
    for i in range(num_intervals):
        interval_start = start_point + i * interval_size
        interval_end = interval_start + interval_size
        count = sum(interval_start <= num < interval_end for num in numbers)
        interval_counts.append(count)

    return interval_counts            
            
def CGByEnergy(Xaxis,Yaxis,inputA,outputA,windowX,windowY):

    countsX = count_elements_in_intervals(Xaxis, windowX, round(Xaxis[0], 1))
    countsY = count_elements_in_intervals(Yaxis, windowY, round(Yaxis[0], 1))
    
    outputA = outputA[0:len(countsX)-1,0:len(countsY)-1]
    varA = np.zeros(np.shape(outputA))
    meanA = np.zeros(np.shape(outputA))
    
    # print("size of outputA: ", np.shape(outputA))
    
    counterX = 0
    counterY = 0
    
    for i in range(0,len(countsX)-1):
        counterX += countsX[i]
        counterY = 0
        for j in range(0,len(countsY)-1):
            counterY += countsY[j]
            block = inputA[counterX:counterX+countsX[i+1], counterY:counterY+countsY[j+1]]
            # print("Block [{},{}] is: ".format(i,j), block)
            if len(block) == 0: 
                outputA[i,j] = 0
                varA[i,j] = 0
                meanA[i,j] = 0
            else:                
                outputA[i,j] = (block.ravel()**2).mean()
                varA[i,j] = np.var(block.ravel())
                meanA[i,j] = block.ravel().mean()

    return outputA, varA, meanA, countsX, countsY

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
            
            
        
import numpy as np

def moving_average(data, W):
    """
    Apply moving average smoothing to a 1D array with window size W.
    
    Parameters:
        data (array-like): Input data (jagged function values).
        W (int): Window size (should be odd).
    
    Returns:
        smoothed_data (ndarray): Smoothed data array.
    """
    # Ensure W is odd and valid
    if W % 2 == 0:
        W += 1  # Make W odd
        print(f"Window size adjusted to {W} to ensure odd number.")
    if W < 1:
        raise ValueError("Window size W must be positive.")
    
    # Convert input to NumPy array
    data = np.array(data)
    
    # Apply moving average using convolution
    return np.convolve(data, np.ones(W)/W, mode='valid')

if __name__ == "__main__":
    
    Delta=1
    
    FitOffdiag='G'
    
    ObsNamePairs=[['ObsT20mid','ObsT20mid']]
    
    k=1
    
    Es=[0]
    
    # with open("DataPath.txt", "r") as file: #make a text file containing your data directory, probobly just .//
    #     DataPath = file.read()
    

    
    DataPath = ".//" #replace with your local data path, or just ".//" for data generated from this repository
    
    DoCG=0
    
    nqubitsA=[18]
    
    nqubits=nqubitsA[0]
    
    
    plot1Scutoff=3
    
    separateLegend=True
    legendNcol=1
    
    show_title = False
    
    do3Dscatter= True
    
    plot_histAll= True
    
    #E_windows=[0.03,0.05,0.075,0.1,0.15,0.2]
    
    E_window=2
    HistWindowL=0.1
    HistWindowW=0.1
   
    hist_bins=61
    
   
    CGwindow=0.2
    
    #DOSwindow=0.3
    

    for Obs_name_pair in ObsNamePairs:
        
        Obs1_name=Obs_name_pair[0]
        # Obs2_name=Obs_name_pair[1]
        
        
        Obs1folder="Heis_"+Obs1_name
        # Obs2folder="Heis_"+Obs2_name
        
        Obs1files = glob.glob(DataPath + Obs1folder+'//pickles//Q='+str(nqubits)+'*f2_1'+'*.pickle')
        # Obs2files=  glob.glob(DataPath + Obs2folder+'//pickles//Q='+str(nqubits)+'*Histogram'+'*.pickle')
        

    #
        jjs=[]
        
        for file in Obs1files:
            jj=  re.findall(r'\[(.*?)\]', file)
            ind= jj[0].index(',')
            jjs.append([int(jj[0][:ind]),int(jj[0][(ind+2):])])
        
        unique_jjs = list(set(tuple(sublist) for sublist in jjs))

        # Convert back to a list of lists if needed
        unique_jjs = [list(item) for item in unique_jjs]
        
        # Sort if you want to maintain order
        unique_jjs.sort()
        
        jjs=unique_jjs
        
        # Obs1files2 = glob.glob(DataPath + Obs1folder+'//pickles//Q='+str(nqubits)+'f2_1_s=*E=0.0'+'*.pickle')
        
        # for file in Obs1files2:
        #     jj=  re.findall(r'\[(.*?)\]', file)
        #     ind= jj[0].index(',')
        #     jjs.append([int(jj[0][:ind]),int(jj[0][(ind+2):])])
        
        for j in jjs:
        
            nu=j[1]-j[0]  
            for Ef2 in [0.0]:
            
                try:
                    
                    with open(DataPath + 'Heis_'+Obs1_name+'//pickles//'+'Q='+str(nqubits)+'f2_1_s='+str(j)+' E='+str(Ef2)+'nu='+str(nu)+'VAR.pickle', 'rb') as f:
                        [f2_1,omegasf2,j] = pickle.load( f)
                                            
                    # with open('Heis_'+Obs2_name+'\\pickles\\'+'f2_1_s='+str(j)+' E='+str(Ef2)+'VAR.pickle', 'rb') as f:
                    #     [f2_2,omegasf2,j] = pickle.load( f)
                    
                    # with open('Heis_'+Obs1_name+'\\pickles\\'+'R_AB_s='+str(j)+' E='+str(Ef2)+'VAR.pickle', 'rb') as f:
                    #     [R_AB,omegasf2,j] =  pickle.load( f)
                    # if nu==-1:
                    #     f2_1=f2_1/2
                    Sav=(j[0] + j[1])/2
                    
                    # if Sav==1.5 and nu==1:
                    #     S15nu1=f2_1
                    # elif Sav==1.5 and nu==-1:
                    #     S15num1=f2_1
                    # # elif Sav==1 and nu==-1:
                    # #     S1num1=f2_1
            
                    # if Sav>4:
                    #     pass
                    # else:
                        
                    if Sav<plot1Scutoff:

                        plt.plot(omegasf2,np.sqrt(f2_1)/( np.sqrt(2*Sav +1) ), label=('$\\mathcal{S}=$'+str(Sav)+' $\\nu=$'+str(nu) ) )
                        # plt.show()
                        # aaa=5
                except:
                    pass
                
        plt.ylabel('$\\mid f_{\\nu}^{(T)} \\mid$')
        plt.xlabel('$\\omega$')
        # plt.text(0.05,0.95, '(b)', transform=plt.gca().transAxes,  horizontalalignment='left', verticalalignment='top',fontsize=20)
        legend = plt.legend( bbox_to_anchor=(1.02, 1), loc='upper left')
        if separateLegend:
            legend.set_visible(False)
        else:
            plt.legend()
        plt.tight_layout()
        print(str(Sav))
        title='Q='+str(nqubits)+'f2_E='+str(Ef2) + str(Obs1_name) + 'all'
        
        if not separateLegend:
            plt.savefig('Heis_'+Obs1_name+'_plots//'+title+'.jpg',dpi=300, bbox_inches='tight') 
            plt.show()
        
        # Extract legend handles and labels
        if separateLegend:
            
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0., ncol=1)
            
            # handles, labels = legend.legendHandles, [text.get_text() for text in legend.get_texts()]
    
            # # Now, create a new figure for the legend
            # fig_leg = plt.figure(figsize=(2, 1))  # New figure for the legend
            # ax_leg = fig_leg.add_subplot(111)
            # ax_leg.axis('off')  # Hide axes
    
            # # Add the extracted legend to the new figure
            # fig_leg.legend(handles, labels, ncol=legendNcol, loc='center')
    
            # Show or save the standalone legend
            plt.savefig('Heis_'+Obs1_name+'_plots//'+title+'LEGEND.jpg',dpi=300, bbox_inches='tight') 
            plt.show()
                    
        if False:
            for j in jjs:
                    
                nu=j[1]-j[0]  
                for Ef2 in [0.0]:
                        
                    try:
                        
                        with open(DataPath + 'Heis_'+Obs1_name+'//pickles//'+'Q='+str(nqubits)+'f2_1_s='+str(j)+' E='+str(Ef2)+'nu='+str(nu)+'VAR.pickle', 'rb') as f:
                            [f2_1,omegasf2,j] = pickle.load( f)
                            
                        Sav=(j[0] + j[1])/2
                        
                        if nu != 0:
                            j_opp = [j[1],j[0]]
                            print('Big Script F for ',j, " nu = ", nu)
                            
                            with open(DataPath + 'Heis_'+Obs1_name+'//pickles//'+'Q='+str(nqubits)+'f2_1_s='+str(j_opp)+' E='+str(Ef2)+'nu='+str(-nu)+'VAR.pickle', 'rb') as f:
                                [f2_1_opp,omegasf2_opp,j_opp] = pickle.load( f)
                                
                            neg_f2_1_opp = f2_1_opp[::-1]
                            # print(neg_f2_1_opp)
                            plt.plot(omegasf2,(np.sqrt(neg_f2_1_opp)/( np.sqrt(2*Sav +1) ))*(np.sqrt(f2_1)/( np.sqrt(2*Sav +1) )), label=('$\\mathcal{S}=$'+str(Sav)) )
                            # plt.ylabel('$\\mid f_{-\\nu}(E,S,-\omega) f_{\\nu}(E,S,\omega) \\mid$')
                            plt.ylabel('$F_{\\nu}(E,S,\omega)')
                            plt.xlabel('$\\omega$')
                            # plt.text(0.05,0.95, '(b)', transform=plt.gca().transAxes,  horizontalalignment='left', verticalalignment='top',fontsize=20)
                            plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
                            plt.tight_layout()
                            title='Q='+str(nqubits)+'f2_E='+str(Ef2) + str(Obs1_name) + 'scriptF'
                            plt.savefig('Heis_'+Obs1_name+'_plots//'+title+'.jpg',dpi=300, bbox_inches='tight') 
                            plt.show()
                            
                            
                            assym = np.sqrt(f2_1_opp[::-1])/( np.sqrt(2*Sav +1) )*(np.sqrt(f2_1)/( np.sqrt(2*Sav +1) )) -  np.sqrt(f2_1_opp)/( np.sqrt(2*Sav +1) )*(np.sqrt(f2_1[::-1])/( np.sqrt(2*Sav +1) ) )
                            # plt.ylabel('Asymmetry $f_{-\\nu}(E,S,-\omega) f_{\\nu}(E,S,\omega) - f_{\\nu}(E,S,-\omega) f_{-\\nu}(E,S,\omega)$')
                            plt.ylabel('Asymmetry $F_{\\nu}(E,S,\omega) - F_{-\\nu}(E,S,\omega)$')
                            plt.xlabel('$\\omega$')
                            plt.plot(omegasf2,assym,  label=('$\\mathcal{S}=$'+str(Sav)))
                            plt.legend()
                            plt.show()
                            
                        else:
                            pass
                        
                        # plt.title(title)
                        # plt.savefig('Heis_'+Obs1_name+'_plots//'+title+'.jpg',dpi=300) 
                        # plt.show()
                        
    
                    except:
                        pass
                           
        
       
        for j in [[3, 3]]:
            nu=j[1]-j[0]  
            for Ef2 in [-0.3,-0.2,-0.1,0.0,0.1,0.2,0.3]:
                
                try:
                    
                    with open(DataPath + 'Heis_'+Obs1_name+'//pickles//'+'Q='+str(nqubits)+'f2_1_s='+str(j)+' E='+str(Ef2)+'nu='+str(nu)+'VAR.pickle', 'rb') as f:
                        [f2_1,omegasf2,j] = pickle.load( f)
                    
                    # with open('Heis_'+Obs2_name+'\\pickles\\'+'f2_1_s='+str(j)+' E='+str(Ef2)+'VAR.pickle', 'rb') as f:
                    #     [f2_2,omegasf2,j] = pickle.load( f)
                    
                    # with open('Heis_'+Obs1_name+'\\pickles\\'+'R_AB_s='+str(j)+' E='+str(Ef2)+'VAR.pickle', 'rb') as f:
                    #     [R_AB,omegasf2,j] =  pickle.load( f)
    
                   
                    Sav=(j[0] + j[1])/2
                    
                    if False:
                        pass
                    else:
                        
                        plt.plot(omegasf2,np.sqrt(f2_1) /( 2*Sav +1 ), label='$d \\mathcal{E}=$'+str(Ef2), linewidth=2)
                        
                        plt.ylabel('$\\mid f_{\\nu}^{(T)} \\mid$')
                        plt.xlabel('$\\omega$')
                        # plt.text(0.05,0.95, '(a)', transform=plt.gca().transAxes,  horizontalalignment='left', verticalalignment='top',fontsize=20)
                        plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
                        # plt.tight_layout()
                        
                        # plt.title(title)
                        # plt.savefig('Heis_'+Obs1_name+'_plots//'+title+'.jpg',dpi=300) 
                        # plt.show()
                except:
                    pass
                    
        title='Q='+str(nqubits)+'f2_S='+str(j[0])+str(j[1])+'_' + str(Obs1_name)
        plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
        plt.savefig('Heis_'+Obs1_name+'_plots//'+title+'.jpg',dpi=300, bbox_inches='tight') 
        plt.show()
                
                # plt.plot(omegasf2,f2_2)
                # title='Q='+str(nqubits)+'f2_E='+str(Ef2)+'S='+str(j[0])+'_'+str(j[1])+'_' + str(Obs2_name)
                # plt.ylabel('|f|^2 ')
                # plt.xlabel('Omega')
                # plt.title(title)
                # plt.savefig('Heis_'+Obs2_name+'_plots//'+title+'.jpg',dpi=300) 
                # plt.show()
                  
                # plt.plot(omegasf2,R_AB)
                # title='Q='+str(nqubits)+'f2_E='+str(Ef2)+'S='+str(j[0]) +'_'+str(j[1])+'_'+'Corr' +str(Obs1_name) + str(Obs2_name)
                # plt.ylabel('R_AB ')
                # plt.xlabel('Omega')
                # plt.ylim(0.8,1.2)
                # plt.title(title)
                # plt.savefig('Heis_'+Obs1_name+'_plots//'+title+'.jpg',dpi=300) 
                # plt.savefig('Heis_'+Obs2_name+'_plots//'+title+'.jpg',dpi=300) 
                # plt.show()
                

        # F15=S15nu1*S15num1[::-1]
        # Fm15=S15nu1[::-1]*S15num1
        
        if False:
            s0 = 2.0
            E0 = 0.0
            
            nus = {}
            Fsbynus = {}
            dFdS = {}
            calcjs = []
            jsbynus = {}
            omegasf2 = []
            Xes = {}
            
            for j in jjs:
                Sav=(j[0] + j[1])/2
                
                if s0 - 0.5 <= Sav <= s0+0.5:
                    calcjs.append(j)
                    nu=j[1]-j[0]
                    keystr = "nu" + str(nu)
                    
                    if keystr in nus:
                        pass
                    else:
                        nus[keystr] = nu
                        
                    if keystr in Fsbynus:
                        pass
                    else:
                        Fsbynus[keystr] = {}
                        
                    if keystr in dFdS:
                        pass
                    else:
                        dFdS[keystr] = {}
                        
                    if keystr in jsbynus:
                        pass
                    else:
                        jsbynus[keystr] = {}
                        
                    if keystr in Xes:
                        pass
                    else:
                        Xes[keystr] = {}
                    
                    Fsbynus[keystr][tuple(j)] = []
                    jsbynus[keystr] = []    
                       
            for j in calcjs:
                
                nu=j[1]-j[0]
                keystr = "nu" + str(nu)
                
                jsbynus[keystr].append(j)
                
                try:                    
                    with open(DataPath + 'Heis_'+Obs1_name+'//pickles//'+'Q='+str(nqubits)+'f2_1_s='+str(j)+' E='+str(E0)+'nu='+str(nu)+'VAR.pickle', 'rb') as f:
                        [f2_1,omegasf2,j] = pickle.load(f)
                        
                except:
                    pass
                
                omegasf2 = omegasf2
                j_opp = [j[1],j[0]]
                
                try:
                    with open(DataPath + 'Heis_'+Obs1_name+'//pickles//'+'Q='+str(nqubits)+'f2_1_s='+str(j_opp)+' E='+str(E0)+'nu='+str(-nu)+'VAR.pickle', 'rb') as f:
                        [f2_1_opp,omegasf2_opp,j_opp] = pickle.load( f)
                    
                except:
                    pass
                
                # print(f2_1)
                # print(f2_1_opp)
                
                neg_f2_1_opp = f2_1_opp[::-1]
                # print(neg_f2_1_opp)
                F = (np.sqrt(neg_f2_1_opp)/( np.sqrt(2*Sav +1) ))*(np.sqrt(f2_1)/( np.sqrt(2*Sav +1) ))
                # print("F is: ", F)
                
                Fsbynus[keystr][tuple(j)] = F
            
            # print(calcjs)
            # print(jsbynus)                          
            # print(nus)
            # print(Fsbynus)
            
            # Just the dF/dS calculation
            for key in dFdS:
                if key == "nu0":
                    pass
                else:
                    dFdS[key] = Fsbynus[key][tuple(jsbynus[key][1])] - Fsbynus[key][tuple(jsbynus[key][0])]
            
            # print(dFdS)
            
            #plot dFdS
            # plt.plot(omegasf2,Fsbynus["nu0"][(2,2)],  label=(r'$\mathcal{F}, \nu = 0, \mathcal{S}= $'+str(s0)))
            plt.plot(omegasf2,Fsbynus["nu1"][(1,2)],  label=(r'$\mathcal{F}, \nu = 1, \mathcal{S}= $'+str((2+1)/2)))
            plt.plot(omegasf2,Fsbynus["nu-1"][(2,1)],  label=(r'$\mathcal{F}, \nu = -1, \mathcal{S}= $'+str((1+2)/2)))
            plt.plot(omegasf2,Fsbynus["nu1"][(2,3)],  label=(r'$\mathcal{F}, \nu = 1, \mathcal{S}= $'+str((3+2)/2)))
            plt.plot(omegasf2,Fsbynus["nu-1"][(3,2)],  label=(r'$\mathcal{F}, \nu = -1, \mathcal{S}= $'+str((2+3)/2)))
            plt.plot(omegasf2,dFdS["nu1"],  label=(r'$\frac{\partial \mathcal{F}}{\partial S}, \nu = 1, \mathcal{S}= $'+str(s0)))
            plt.plot(omegasf2,dFdS["nu-1"],  label=(r'$\frac{\partial \mathcal{F}}{\partial S}, \nu = -1, \mathcal{S}= $'+str(s0)))
            plt.ylabel(r"$\frac{\partial F_{\nu}(E,S,\omega)}{\partial S}$")
            plt.xlabel('$\\omega$')
    
            plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
            plt.show()
            
            
            #print(np.array([2,5,3])/np.array([2,3,15]))
            
            
            
            for key in Xes:
                Xe = clebsch(s0+nus[key],k,s0,0,0,0)*clebsch(s0,k,s0+nus[key],0,0,0)
                Xes[key] = Xe
            
            numer1 = np.zeros(len(omegasf2))
            for key in nus:
                
                F_av=np.zeros(len(omegasf2))
                
                for F_int in Fsbynus[key].values():
                    F_av+= F_int/2
                
                numer1 += nus[key]*Xes[key]*F_av#Fsbynus[key] # ** PROBLEM **
                
            numer2 = np.zeros(len(omegasf2))
            for key in nus:
                if len(dFdS[key])<0:
                    dFdS_val=dFdS[key]
                else:
                    dFdS_val=np.zeros(len(omegasf2))
                numer2 += nus[key]*Xes[key]*dFdS_val#dFdS[key]
                
            denom = np.zeros(len(omegasf2))
            for key in nus:
                
                F_av=np.zeros(len(omegasf2))
                
                for F_int in Fsbynus[key].values():
                    F_av+= F_int/2
                
                denom += Xes[key]*F_av#Fsbynus[key]
                
            #just multiply and divide and add the entire matrices
           
            rhs_corr =  (2/(s0+0.5))*(numer1/denom) + (numer2/denom)
            
            plt.plot(omegasf2,rhs_corr,  label=(r'$\mathcal{S}= $'+str(s0)))
            plt.ylabel("RHS")
            plt.xlabel('$\\omega$')
    
            plt.legend()
            plt.show()
            
            # plt.plot(F15-Fm15)
        
        
        
        
        
        
# %%
