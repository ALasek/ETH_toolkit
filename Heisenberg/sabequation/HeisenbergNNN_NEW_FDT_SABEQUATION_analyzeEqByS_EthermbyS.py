# -*- coding: utf-8 -*-
"""
Created on Wed May 28 23:47:01 2025

@author: Olek
"""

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


def linear_model(x, a, b):
    return a * x + b

def interpolate_missing(arr):
    arr = np.asarray(arr, dtype=float)
    mask = ~np.isfinite(arr)  # True where arr is inf or nan
    
    if mask.all():
        raise ValueError("All values are inf or nan; cannot interpolate.")
    
    x = np.arange(len(arr))
    arr[mask] = np.interp(x[mask], x[~mask], arr[~mask])
    
    return arr

Obs1_name='ObsT00midJD'

plotall=False

# nqubitsA=[12,14,16]
nqubitsA=[14]

omega_smallcutoff=0.2

betas=[-0.2,0.0,0.2]

Svals=[0,1,2,3,4,5,6]

betadict12={}

betadict14={}

betadict16={}

betadict12[0.0]=0.0
betadict14[0.0]=0.0
betadict16[0.0]=0.0


betadict12[-0.2]=7.93657112
betadict14[-0.2]=9.34386444
betadict16[-0.2]=10.751157760000002

betadict12[0.2]=-7.49429321
betadict14[0.2]=-8.77492905
betadict16[0.2]=-10.055564890000001


fitlins=np.zeros([len(nqubitsA),len(betas),len(Svals)])

fitlins_std=np.zeros([len(nqubitsA),len(betas),len(Svals)])

deltaGavs=np.zeros([len(nqubitsA),len(betas),len(Svals)])

DeltaGs=np.zeros([len(nqubitsA),len(betas),len(Svals)])

betaeffs=np.zeros([len(nqubitsA),len(betas),len(Svals)])

GGavs=np.zeros([len(nqubitsA),len(betas),len(Svals)])

GGstds=np.zeros([len(nqubitsA),len(betas),len(Svals)])

deltaOmega=0.1
    
thresholdMult=0.07




for [betaind, beta] in enumerate(betas):
    
    nqubitind=0
    
    for [nqubitind,nqubits] in enumerate(nqubitsA):
        
        for [sind,s0] in enumerate(Svals):
    
            if nqubits==12:
                betadict=betadict12
            elif nqubits==14:
                betadict=betadict14
            elif nqubits==16:
                betadict=betadict16
            
            # pattern = re.compile(rf"^Heis_{re.escape(Obs1_name)}SABEQraw_Q={nqubits}eigindex=(\d+)\.pickle$")  # Matches any filename with digits before the extension
    
            # matching_files = []
            
            # for filename in os.listdir("."):  # Or specify a directory path
            #     if pattern.match(filename):
            #         matching_files.append(filename)
            
            matching_files=glob.glob('FDT//Heis_'+Obs1_name+'SABEQraw_Q='+str(nqubits)+'beta='+str(beta)+'s='+str(s0)+'EthermbyS.pickle')
            # matching_files=glob.glob("FDT//Heis_"+str(Obs1_name)+"SABEQraw_Q="+str(nqubits)+"eigindex=*.pickle")
            
            for mf in matching_files:
                with open(mf, 'rb') as f:
                    [omegasEq,S_AB_omegaEQ,E0]=pickle.load(f)
                    
                print([nqubits,beta,E0])
    
                if abs(E0-betadict[beta])<0.01:
                    print('file found')
                    break
                    
            Nsamples = S_AB_omegaEQ.shape[1]
            cutoffind= np.argmin(np.abs(omegasEq - omega_smallcutoff))
            omegasEq_c=omegasEq[cutoffind:]
            
            S_AB_omegaEQ_co=np.zeros([len(omegasEq_c),S_AB_omegaEQ.shape[1]])
            
            S_AB_omegaEQ_co_inv=np.zeros([len(omegasEq_c),S_AB_omegaEQ.shape[1]])
            
            for rowind in range(S_AB_omegaEQ.shape[1]):
                S_AB_omegaEQ_co[:,rowind]=S_AB_omegaEQ[cutoffind:,rowind]
                S_AB_omegaEQ_co_inv[:,rowind]=S_AB_omegaEQ[0:(len(omegasEq)//2 + len(omegasEq)//2-cutoffind)+1,rowind]
                S_AB_omegaEQ_co_inv[:,rowind]=S_AB_omegaEQ_co_inv[::-1,rowind]
                                    
            S_AB_omegaEQ_av=np.zeros(S_AB_omegaEQ_co.shape[0])
            
            S_AB_omegaEQ_inv_av=np.zeros(S_AB_omegaEQ_co_inv.shape[0])
            
            for ijk in range(S_AB_omegaEQ_co.shape[0]):
                S_AB_omegaEQ_av[ijk]=np.mean(S_AB_omegaEQ_co[ijk,:])
                S_AB_omegaEQ_inv_av[ijk]=np.mean(S_AB_omegaEQ_co_inv[ijk,:])
            # S_AB_omegaEQ_av=np.average(S_AB_omegaEQ,axis=1)
            
            S_AB_omegaEQ_std=np.zeros(S_AB_omegaEQ_co.shape[0])
            S_AB_omegaEQ_inv_std=np.zeros(S_AB_omegaEQ_co.shape[0])
            for ijk in range(S_AB_omegaEQ_co.shape[0]):
                S_AB_omegaEQ_std[ijk]=np.std(S_AB_omegaEQ_co[ijk,:])
                S_AB_omegaEQ_inv_std[ijk]=np.std(S_AB_omegaEQ_co_inv[ijk,:])
            # S_AB_omegaEQ_std=np.std(S_AB_omegaEQ,axis=1)
            
            S_AB_omegaEQ_std=S_AB_omegaEQ_std/np.sqrt(S_AB_omegaEQ_co.shape[1])    
            
            S_AB_omegaEQ_inv_std=S_AB_omegaEQ_inv_std/np.sqrt(S_AB_omegaEQ_co_inv.shape[1])    
            
            
            S_AB_omegaEQ_av=S_AB_omegaEQ_av * 2*np.pi/deltaOmega
            
            S_AB_omegaEQ_std=S_AB_omegaEQ_std * 2*np.pi/deltaOmega
            

            S_AB_omegaEQ_inv_av=S_AB_omegaEQ_inv_av * 2*np.pi/deltaOmega
            
            S_AB_omegaEQ_inv_std=S_AB_omegaEQ_inv_std * 2*np.pi/deltaOmega

           
            # S_AB_omegaEQ_av=S_AB_omegaEQ_av[cutoffind:]
            # S_AB_omegaEQ_std=S_AB_omegaEQ_std[cutoffind:]
            
            # Sratlog_Eq18=np.log(S_AB_omegaEQ_av/S_AB_omegaEQ_av[::-1])
            
            # Sratlog_Eq18_std= np.sqrt( (S_AB_omegaEQ_std/S_AB_omegaEQ_av)**2 + (S_AB_omegaEQ_std[::-1]/S_AB_omegaEQ_av[::-1])**2 )
            
            x_values = []
            y_values = []
            
            for x, y_group in enumerate(S_AB_omegaEQ_co):
                for y in y_group:
                    x_values.append(S_AB_omegaEQ_co[x])
                    y_values.append(y)
            
            y_values=np.array(y_values)
            y_values=y_values* 2*np.pi/deltaOmega
            
            
            
            LogRatiosAll=np.zeros([len(omegasEq_c),S_AB_omegaEQ.shape[1]])
            
            for rowind in range(LogRatiosAll.shape[1]):
                LogRatiosAll[:,rowind]=interpolate_missing(np.log(S_AB_omegaEQ_co[:,rowind]/S_AB_omegaEQ_co_inv[:,rowind]))
                
            LogRatiosAll=LogRatiosAll #* 2*np.pi/deltaOmega     # this factor???
            
            LogRatiosAllStd=np.zeros([len(omegasEq_c),1])
            LogRatiosAllStd=LogRatiosAllStd.ravel()
            
            for ijk in range(LogRatiosAllStd.shape[0]):
                LogRatiosAllStd[ijk]=np.std(LogRatiosAll[ijk,:])
                
            # LogRatiosAllStd=LogRatiosAllStd/np.sqrt(Nsamples) #divide by sqrt samples?
            
            if plotall:
                plt.scatter(x_values, y_values,    s=15,         facecolors='none',   edgecolors='blue',       linewidths=1)
                plt.title('KMS EQ Scatter 18' + 'N= '+str(nqubits)+' beta='+str(beta) +' S='+str(s0))
                plt.xlabel('$\\omega$')
                plt.ylabel('$S_{AA}$')
                plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'_S_AB_EquationScatter_E='+str(E0)+'N= '+str(nqubits)+' beta='+str(beta)+' S='+str(s0)+'EthermbyS.jpg',dpi=300)
                plt.show()
                
                
                plt.plot(omegasEq_c,S_AB_omegaEQ_av)
                plt.title('KMS EQ Av 18')
                plt.xlabel('$\\omega$')
                plt.ylabel('$S_{AA}$')
                # plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'_S_AB_Equation_E='+str(E0)+'.jpg',dpi=300)
                plt.show()
                
                
                
                plt.errorbar(omegasEq_c,S_AB_omegaEQ_av, yerr=S_AB_omegaEQ_std)
                plt.title('KMS EQ Av 18')
                plt.xlabel('$\\omega$')
                plt.ylabel('$S_{AA}$')
                # plt.savefig('FDT_plots//'+'Q'+str(nqubits)+'_'+Obs1_name+'_S_AB_EquationErrors_E='+str(E0)+'.jpg',dpi=300)
                plt.show()
            
            
               
            if False:
                threshold = thresholdMult*max(S_AB_omegaEQ_av)
                # Find first index from left where value drops below threshold
                first_below = next((i for i, val in enumerate(S_AB_omegaEQ_av) if val >= threshold), None)
                  
                # Find last index from right where value is still >= threshold
                last_above = next((i for i in reversed(range(len(S_AB_omegaEQ_av))) if S_AB_omegaEQ_av[i] >= threshold), None)
                  
                omegaabsmax= max(abs(omegasEq[first_below]), abs(omegasEq[last_above]) )
                
                
                
                omegaminind= min(range(len(omegasEq)), key=lambda i: abs(omegasEq[i] + omegaabsmax))
                omegamaxind=min(range(len(omegasEq)), key=lambda i: abs(omegasEq[i] - omegaabsmax))
                
                omegasEq_threshold = omegasEq[omegaminind:omegamaxind]
                S_AB_omegaEQ_av_threshold = S_AB_omegaEQ_av[omegaminind:omegamaxind]
                S_AB_omegaEQ_std_threshold=S_AB_omegaEQ_std[omegaminind:omegamaxind]
                
                
                   
                Sratlog_Eq18_threshold=np.log(S_AB_omegaEQ_av_threshold/S_AB_omegaEQ_av_threshold[::-1])
                
                Sratlog_Eq18_std_threshold= np.sqrt( (S_AB_omegaEQ_std_threshold/S_AB_omegaEQ_av_threshold)**2 + (S_AB_omegaEQ_std_threshold[::-1]/S_AB_omegaEQ_av_threshold[::-1])**2 )
                
                
                Sratlog_Eq18_threshold=interpolate_missing(Sratlog_Eq18_threshold)
                Sratlog_Eq18_std_threshold=interpolate_missing(Sratlog_Eq18_std_threshold)
            
            else:
                omegasEq_threshold=omegasEq_c
                S_AB_omegaEQ_av_threshold = S_AB_omegaEQ_av
                S_AB_omegaEQ_std_threshold=S_AB_omegaEQ_std
                
                S_AB_omegaEQ_av_threshold_inv = S_AB_omegaEQ_inv_av
                S_AB_omegaEQ_std_threshold_inv=S_AB_omegaEQ_inv_std
                
                Sratlog_Eq18_threshold=np.log(S_AB_omegaEQ_av_threshold/S_AB_omegaEQ_inv_av)
                
                Sratlog_Eq18_std_threshold= np.sqrt( (S_AB_omegaEQ_std_threshold/S_AB_omegaEQ_av_threshold)**2 + (S_AB_omegaEQ_std_threshold_inv/S_AB_omegaEQ_av_threshold_inv)**2 )
                
                Sratlog_Eq18_threshold=interpolate_missing(Sratlog_Eq18_threshold)
                Sratlog_Eq18_std_threshold=interpolate_missing(Sratlog_Eq18_std_threshold)
            
            
            if plotall:
                plt.plot(omegasEq_threshold,S_AB_omegaEQ_av_threshold)
                plt.title('KMS EQ 18')
                plt.xlabel('$\\omega$')
                plt.ylabel('$S_{AA}$')
                plt.tight_layout()
                # plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'_S_AB_EquationThr_E='+str(E0)+'.jpg',dpi=300)
                plt.show()
                
                
                
                plt.errorbar(omegasEq_threshold,S_AB_omegaEQ_av_threshold, yerr=S_AB_omegaEQ_std_threshold, label='N= '+str(nqubits)+' beta='+str(beta)+' S='+str(s0))
                plt.title('KMS EQ 18')
                plt.xlabel('$\\omega$')
                plt.ylabel('$S_{AA}$')
                plt.legend()
                plt.tight_layout()
                plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'_S_AB_EquationErrorsThr_E='+str(E0)+' S='+str(s0)+'EthermbyS.jpg',dpi=300)
                plt.show()
                
                
                beta_fitlin_Eq18, mu_fitlin_Eq18 = np.polyfit(omegasEq_threshold, Sratlog_Eq18_threshold, 1,rcond=1e-3)
                
                popt, pcov = curve_fit(linear_model, omegasEq_threshold, Sratlog_Eq18_threshold, sigma=Sratlog_Eq18_std_threshold, absolute_sigma=True)
                
                a_fit, b_fit = popt
                sigma_a = np.diag(pcov)[0]
                sigma_b =  np.diag(pcov)[1]
                
                
                
                plt.errorbar(omegasEq_threshold,np.log(S_AB_omegaEQ_av_threshold/S_AB_omegaEQ_av_threshold_inv), yerr=LogRatiosAllStd)
                # plt.plot(omegasEq_threshold,np.log(S_AB_omegaEQ_av_threshold/S_AB_omegaEQ_av_threshold[::-1]))
                plt.plot(omegasEq_threshold,a_fit*omegasEq_threshold , label='$\\beta * \\omega  fit Eq18 (\\beta='+str(round(a_fit,5))+' +/- '+str(round(sigma_a,5))+') N= '+str(nqubits)+' S='+str(s0)+'$')
                plt.title('KMS EQ 18')
                plt.xlabel('$\\omega$')
                plt.ylabel('$log [S_{AA}(\\omega)/S_{AA}(-\\omega)]$')
                plt.legend()
                plt.tight_layout()
                plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'KMSfit_E='+str(E0)+' S='+str(s0)+'EthermbyS.jpg',dpi=300)
                plt.show()
                
                print(a_fit)
                
                # G[nqubitind,betaind,sind]=a_fit
            
            
            
            g=np.log(S_AB_omegaEQ_av_threshold/S_AB_omegaEQ_av_threshold_inv) / omegasEq_threshold
            
            
            g_alt=np.zeros([len(g),1])
            g_alt=g_alt.ravel()
            for ijk in range(len(g_alt)):
                g_alt[ijk]=np.mean(LogRatiosAll[ijk,:])
           
            g_alt=g_alt/omegasEq_threshold
            
            plt.plot(g-g_alt)
            plt.title('g diff')
            plt.show()
            
            g=interpolate_missing(g)
            
            # plt.plot(omegasEq_threshold,g)
            # plt.show()
                
  
            
            delta_g = abs( LogRatiosAllStd/omegasEq_threshold)
            
            Delta_g_lowco= np.argmin(np.abs(omegasEq_threshold - 3))
            
            Delta_g_hico= np.argmin(np.abs(omegasEq_threshold - 6))
            
            
            delta_g_3to6=delta_g[Delta_g_lowco:Delta_g_hico+1]
                      
            plt.plot(omegasEq_threshold,delta_g)
            plt.show()
                
            # Delta_g=delta_g
            
            delta_omega_forG=0.1
            
            delta_g_av=np.mean(delta_g)
            
            Delta_g= np.mean(delta_g_3to6)
            
            # plt.plot(omegasEq_threshold,g)
            # # plt.plot(omegasEq_threshold,np.log(S_AB_omegaEQ_av_threshold/S_AB_omegaEQ_av_threshold[::-1]))
            # # plt.plot(omegasEq_threshold,a_fit*omegasEq_threshold , label='$\\beta * \\omega  fit Eq18 (\\beta='+str(round(a_fit,5))+' +/- '+str(round(sigma_a,5))+') N= '+str(nqubits)+'$')
            # plt.title('KMS EQ 18')
            # plt.xlabel('$\\omega$')
            # plt.ylabel('$G$')
            # plt.legend()
            # plt.tight_layout()
            # # plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'KMSfit_E='+str(E0)+'.jpg',dpi=300)
            # plt.show()
            
            
            g_av=np.mean(g)
            g_std=np.std(g)
            print(g_av)
            
            
            plt.errorbar(omegasEq_threshold,g, yerr =delta_g,  label='$G, \\beta= '+str(beta)+' S=$'+str(s0))
            # plt.plot(omegasEq_threshold,np.log(S_AB_omegaEQ_av_threshold/S_AB_omegaEQ_av_threshold[::-1]))
            # plt.plot(omegasEq_threshold,a_fit*omegasEq_threshold , label='$\\beta * \\omega  fit Eq18 (\\beta='+str(round(a_fit,5))+' +/- '+str(round(sigma_a,5))+') N= '+str(nqubits)+' S='+str(s0)+'$')
            plt.title('KMS EQ 18 G')
            plt.xlabel('$\\omega$')
            plt.ylabel('$G$')
            plt.legend()
            plt.tight_layout()
            plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'KMS_G_E='+str(E0)+' S='+str(s0)+'EthermbyS.jpg',dpi=300)
            plt.show()
            
            
            
            # plt.plot(omegasEq_threshold,Delta_g,  label='$\\Delta G, \\beta= '+str(beta)+' S=$'+str(s0))
            # # plt.plot(omegasEq_threshold,np.log(S_AB_omegaEQ_av_threshold/S_AB_omegaEQ_av_threshold[::-1]))
            # # plt.plot(omegasEq_threshold,a_fit*omegasEq_threshold , label='$\\beta * \\omega  fit Eq18 (\\beta='+str(round(a_fit,5))+' +/- '+str(round(sigma_a,5))+') N= '+str(nqubits)+' S='+str(s0)+'$')
            # plt.title('KMS EQ 18 Delta G')
            # plt.xlabel('$\\omega$')
            # plt.ylabel('$\\Delta G$')
            # plt.legend()
            # plt.tight_layout()
            # plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'KMS_G_E='+str(E0)+' S='+str(s0)+'.jpg',dpi=300)
            # plt.show()
            
            
            
            beta_fitlin_Eq18, mu_fitlin_Eq18 = np.polyfit(omegasEq_threshold, Sratlog_Eq18_threshold, 1,rcond=1e-3)
            
            popt, pcov = curve_fit(linear_model, omegasEq_threshold, Sratlog_Eq18_threshold, sigma=LogRatiosAllStd, absolute_sigma=True)
            
            a_fit, b_fit = popt
            sigma_a = np.diag(pcov)[0]
            sigma_b =  np.diag(pcov)[1]
            
            plt.errorbar(omegasEq_threshold,np.log(S_AB_omegaEQ_av_threshold/S_AB_omegaEQ_av_threshold_inv), yerr=LogRatiosAllStd)
            # plt.plot(omegasEq_threshold,np.log(S_AB_omegaEQ_av_threshold/S_AB_omegaEQ_av_threshold[::-1]))
            plt.plot(omegasEq_threshold,a_fit*omegasEq_threshold , label='$\\beta * \\omega  fit Eq18 (\\beta='+str(round(a_fit,5))+' +/- '+str(round(sigma_a,5))+') N= '+str(nqubits)+' S='+str(s0)+'$')
            plt.title('KMS EQ 18')
            plt.xlabel('$\\omega$')
            plt.ylabel('$log [S_{AA}(\\omega)/S_{AA}(-\\omega)]$')
            plt.legend()
            plt.tight_layout()
            plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'KMSfit_E='+str(E0)+' S='+str(s0)+'EthermbyS.jpg',dpi=300)
            plt.show()
            
            print(a_fit)
            
            fitlins[nqubitind,betaind,sind]=a_fit
            fitlins_std[nqubitind,betaind,sind]=sigma_a
            
            GGavs[nqubitind,betaind,sind]=g_av
            GGstds[nqubitind,betaind,sind]=g_std
            
            deltaGavs[nqubitind,betaind,sind]=delta_g_av
            betaeffs[nqubitind,betaind,sind]=g_av
            
            DeltaGs[nqubitind,betaind,sind]=Delta_g
            
        plt.plot(Svals,DeltaGs[nqubitind,betaind,:],  label='$\\Delta G, \\beta= '+str(beta))
        # plt.plot(omegasEq_threshold,np.log(S_AB_omegaEQ_av_threshold/S_AB_omegaEQ_av_threshold[::-1]))
        # plt.plot(omegasEq_threshold,a_fit*omegasEq_threshold , label='$\\beta * \\omega  fit Eq18 (\\beta='+str(round(a_fit,5))+' +/- '+str(round(sigma_a,5))+') N= '+str(nqubits)+' S='+str(s0)+'$')
        plt.title('KMS EQ 18 Delta G by S')
        plt.xlabel('$S$')
        plt.ylabel('$\\Delta G$')
        plt.legend()
        plt.tight_layout()
        plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'KMS_G_beta='+str(beta)+'EthermbyS.jpg',dpi=300)
        plt.show()
            
if plotall:
    
    for [sind,s0] in enumerate(Svals):
        for [betaind,beta] in enumerate(betas):
            betaarr=[beta,beta,beta]
            plt.plot(nqubitsA,abs(betaarr - fitlins[:,betaind,sind]), label='beta='+str(beta)+' S='+str(s0))
            plt.title('$\\mid \\beta - linear fit \\mid$'+' S='+str(s0))
            plt.xlabel('N')
            plt.ylabel('$\\mid \\beta - linear fit \\mid$')
            plt.legend()
            plt.tight_layout()
            plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'FiniteSizeFit_beta='+str(beta)+' S='+str(s0)+'EthermbyS.jpg',dpi=300)
            plt.show()
        
      
    
    for [sind,s0] in enumerate(Svals):
        for [betaind,beta] in enumerate(betas):
            betaarr=[beta,beta,beta]
            plt.errorbar(nqubitsA,abs(betaarr - GGavs[:,betaind,sind]), yerr = GGstds[:,betaind,sind], label='beta='+str(beta)+' S='+str(s0))
            plt.title('$\\mid \\beta - G \\mid$'+' S='+str(s0))
            plt.xlabel('N')
            plt.ylabel('$\\mid \\beta - G \\mid$')
            plt.legend()
            plt.tight_layout()
            plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'FiniteSizeGav_beta='+str(beta)+' S='+str(s0)+'EthermbyS.jpg',dpi=300)
            plt.show()  
      
        
    for [sind,s0] in enumerate(Svals):
        for [betaind,beta] in enumerate(betas):
            betaarr=[beta,beta,beta]
            plt.plot(nqubitsA,abs(betaarr - fitlins[:,betaind,sind]), label='beta='+str(beta)+' S='+str(s0))
    plt.title('$\\mid \\beta - linear fit \\mid$'+' S='+str(s0))
    plt.xlabel('N')
    plt.ylabel('$\\mid \\beta - linear fit \\mid$')
    plt.legend()
    plt.tight_layout()
    plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'FiniteSizeFitAll_beta='+str(beta)+' S='+str(s0)+'EthermbyS.jpg',dpi=300)
    plt.show()
        
      
    
    for [sind,s0] in enumerate(Svals):
        for [betaind,beta] in enumerate(betas):
            betaarr=[beta,beta,beta]
            plt.errorbar(nqubitsA,abs(betaarr - GGavs[:,betaind,sind]), yerr = GGstds[:,betaind,sind], label='beta='+str(beta)+' S='+str(s0))
    plt.title('$\\mid \\beta - G \\mid$'+' S='+str(s0))
    plt.xlabel('N')
    plt.ylabel('$\\mid \\beta - G \\mid$')
    plt.legend()
    plt.tight_layout()
    plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'FiniteSizeGavAll_beta='+str(beta)+' S='+str(s0)+'EthermbyS.jpg',dpi=300)
    plt.show()  
       
    