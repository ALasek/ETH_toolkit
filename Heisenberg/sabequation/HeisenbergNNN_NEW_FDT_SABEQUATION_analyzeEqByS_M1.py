#%%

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
import matplotlib.style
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

# Call a stylesheet to be used for all plots (but, this can be changed throughout the code too)
matplotlib.style.use('NAETH_graphs.mplstyle')
plt.rcParams['text.usetex'] = True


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

# Obs1_name='ObsT20mid'
Obs1_name='ObsT00midJD'

DeltaS=0

METHOD='Projected'

TITLE=False

plotall=False
plotJD=True

# nqubitsA=[12,14,16]
nqubitsA=[14,16,18]

omega_smallcutoff=0.2

# betas=[-0.2,0.0,0.2]
betas=[0.2]


len_maxS=nqubitsA[-1]//2


fitlins=np.zeros([len(nqubitsA),len(betas),len_maxS,2])

fitlins_std=np.zeros([len(nqubitsA),len(betas),len_maxS])

deltaGavs=np.zeros([len(nqubitsA),len(betas),len_maxS])

DeltaGs=np.zeros([len(nqubitsA),len(betas),len_maxS])

betaeffs=np.zeros([len(nqubitsA),len(betas),len_maxS])

GGavs=np.zeros([len(nqubitsA),len(betas),len_maxS])

GGstds=np.zeros([len(nqubitsA),len(betas),len_maxS])

GGavs3to6=np.zeros([len(nqubitsA),len(betas),len_maxS])


Delta2Gavs3to6=np.zeros([len(nqubitsA),len(betas),len_maxS])

glist=np.zeros([len(nqubitsA),len(betas),len_maxS,74])

deltaOmega=0.1
    
thresholdMult=0.07




for [betaind, beta] in enumerate(betas):
    
    nqubitind=0
    
    for [nqubitind,nqubits] in enumerate(nqubitsA):
        
        Svals=np.arange(0,nqubits//2)
        
        # with open('.//pickles//'+str(nqubits)+'_beta='+str(beta)+'betascanS_betasOutTh.pickle', 'rb') as f:
        #     [thermalsOut,beta_read,targetSs_read] = pickle.load(f)
        if METHOD=='Projected':
            with open('.//pickles//'+str(nqubits)+'EthermalByS_beta='+str(beta)+'.pickle', 'rb') as f:
                [validS_read,plotS]= pickle.load(f)
        
        for [sind,s0] in enumerate(Svals):
            
            try:
    
                if METHOD=='Projected':
                    betadict = plotS[sind]
                
                # pattern = re.compile(rf"^Heis_{re.escape(Obs1_name)}SABEQraw_Q={nqubits}eigindex=(\d+)\.pickle$")  # Matches any filename with digits before the extension
        
                # matching_files = []
                
                # for filename in os.listdir("."):  # Or specify a directory path
                #     if pattern.match(filename):
                #         matching_files.append(filename)
                
                matching_files=glob.glob('FDT//Heis_'+Obs1_name+'SABEQraw_Q='+str(nqubits)+'beta='+str(beta)+'s='+str(s0)+'_'+'DeltaS='+str(DeltaS)+'_'+METHOD+'.pickle')
                # matching_files=glob.glob("FDT//Heis_"+str(Obs1_name)+"SABEQraw_Q="+str(nqubits)+"eigindex=*.pickle")
                
                for mf in matching_files:
                    with open(mf, 'rb') as f:
                        [omegasEq,S_AB_omegaEQ,E0]=pickle.load(f)
                        
                    print([nqubits,beta,E0])
        
                    if abs(E0-betadict)<0.01:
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
                
                
                
                gsAll=np.zeros([len(omegasEq_c),S_AB_omegaEQ.shape[1]])
                
                omegasEq_c=omegasEq_c.ravel()
                
                badrows=[]
                
                for rowind in range(gsAll.shape[1]):
                    try:
                        gsAll[:,rowind]=interpolate_missing(np.log(S_AB_omegaEQ_co[:,rowind]/S_AB_omegaEQ_co_inv[:,rowind]))/omegasEq_c
                    except:
                        print('cannot interpolate row'+str(rowind))
                        badrows.append(rowind)
                        
                
                        
                gsAll=np.delete(gsAll, badrows, axis=0)
               
                
                gsAllStd=np.zeros([len(omegasEq_c),1])
                gsAllStd=gsAllStd.ravel()
                
                for ijk in range(gsAll.shape[0]):
                    gsAllStd[ijk]=np.std(gsAll[ijk,:])
                    
                
                gsAllav=np.zeros([len(omegasEq_c),1])
                gsAllav=gsAllav.ravel()
                for ijk in range(gsAllav.shape[0]):
                    gsAllav[ijk]=np.mean(gsAll[ijk,:])
                # gsAllStd=gsAllStd/np.sqrt(Nsamples) #divide by sqrt samples?
                
                if plotall:
                    plt.scatter(x_values, y_values,    s=15,         facecolors='none',   edgecolors='blue',       linewidths=1)
                    plt.title('KMS EQ Scatter 18' + 'N= '+str(nqubits)+' beta='+str(beta) +' s='+str(s0))
                    plt.xlabel('$\\Omega$')
                    plt.ylabel('$S_{AA}$')
                    plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'_S_AB_EquationScatter_E='+str(E0)+'N= '+str(nqubits)+' beta='+str(beta)+' s='+str(s0)+'_'+METHOD+'.jpg',dpi=300)
                    plt.show()
                    
                    
                    plt.plot(omegasEq_c,S_AB_omegaEQ_av)
                    plt.title('KMS EQ Av 18')
                    plt.xlabel('$\\Omega$')
                    plt.ylabel('$S_{AA}$')
                    # plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'_S_AB_Equation_E='+str(E0)+'.jpg',dpi=300)
                    plt.show()
                    
                    
                    
                    plt.errorbar(omegasEq_c,S_AB_omegaEQ_av, yerr=S_AB_omegaEQ_std)
                    plt.title('KMS EQ Av 18')
                    plt.xlabel('$\\Omega$')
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
                    plt.xlabel('$\\Omega$')
                    plt.ylabel('$S_{AA}$')
                    plt.tight_layout()
                    # plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'_S_AB_EquationThr_E='+str(E0)+'.jpg',dpi=300)
                    plt.show()
                    
                    
                    
                    plt.errorbar(omegasEq_threshold,S_AB_omegaEQ_av_threshold, yerr=S_AB_omegaEQ_std_threshold, label='N= '+str(nqubits)+' beta='+str(beta)+' s='+str(s0))
                    plt.title('KMS EQ 18')
                    plt.xlabel('$\\Omega$')
                    plt.ylabel('$S_{AA}$')
                    plt.legend()
                    plt.tight_layout()
                    plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'_S_AB_EquationErrorsThr_E='+str(E0)+' s='+str(s0)+'_'+METHOD+'.jpg',dpi=300)
                    plt.show()
                    
                    
                    beta_fitlin_Eq18, mu_fitlin_Eq18 = np.polyfit(omegasEq_threshold, Sratlog_Eq18_threshold, 1,rcond=1e-3)
                    
                    popt, pcov = curve_fit(linear_model, omegasEq_threshold, Sratlog_Eq18_threshold, sigma=Sratlog_Eq18_std_threshold, absolute_sigma=True)
                    
                    a_fit, b_fit = popt
                    sigma_a = np.diag(pcov)[0]
                    sigma_b =  np.diag(pcov)[1]
                    
                    
                    
                    plt.errorbar(omegasEq_threshold,np.log(S_AB_omegaEQ_av_threshold/S_AB_omegaEQ_av_threshold_inv), yerr=gsAllStd)
                    # plt.plot(omegasEq_threshold,np.log(S_AB_omegaEQ_av_threshold/S_AB_omegaEQ_av_threshold[::-1]))
                    plt.plot(omegasEq_threshold,a_fit*omegasEq_threshold +b_fit, label='$\\beta * \\Omega  fit Eq18 (\\beta='+str(round(a_fit,5))+' +/- '+str(round(sigma_a,5))+') N= '+str(nqubits)+' s='+str(s0)+'$')
                    plt.title('KMS EQ 18')
                    plt.xlabel('$\\Omega$')
                    plt.ylabel('$log [S_{AA}(\\Omega)/S_{AA}(-\\Omega)]$')
                    plt.legend()
                    plt.tight_layout()
                    plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'KMSfit_E='+str(E0)+' s='+str(s0)+'_'+METHOD+'.jpg',dpi=300)
                    plt.show()
                    
                    print(a_fit)
                    print(b_fit)
                    
                    # G[nqubitind,betaind,sind]=a_fit
                
                
                
                # g=np.log(S_AB_omegaEQ_av_threshold/S_AB_omegaEQ_av_threshold_inv) / omegasEq_threshold
                g=gsAllav
                
                g_alt=np.zeros([len(g),1])
                g_alt=g_alt.ravel()
                for ijk in range(len(g_alt)):
                    g_alt[ijk]=np.mean(gsAll[ijk,:])
               
                g_alt=g_alt/omegasEq_threshold
                
                plt.plot(g-g_alt)
                plt.title('g diff')
                plt.show()
                
                g=interpolate_missing(g)
                
                # plt.plot(omegasEq_threshold,g)
                # plt.show()
                    
      
                
                delta_g = abs( gsAllStd)
                
                Delta_g_lowco= np.argmin(np.abs(omegasEq_threshold - 2))
                
                Delta_g_hico= np.argmin(np.abs(omegasEq_threshold - 6))
                
                
                delta_g_3to6=delta_g[Delta_g_lowco:Delta_g_hico+1]
                
                
                g_3to6=g[Delta_g_lowco:Delta_g_hico+1]
                          
                plt.plot(omegasEq_threshold,delta_g)
                plt.show()
                    
                # Delta_g=delta_g
                
                delta_omega_forG=0.1
                
    
                
                delta_g_av=np.mean(delta_g)
                
                Delta_g= np.mean(delta_g_3to6)
                
                Gav3to6=np.mean(g_3to6)
                
                # plt.plot(omegasEq_threshold,g)
                # # plt.plot(omegasEq_threshold,np.log(S_AB_omegaEQ_av_threshold/S_AB_omegaEQ_av_threshold[::-1]))
                # # plt.plot(omegasEq_threshold,a_fit*omegasEq_threshold , label='$\\beta * \\Omega  fit Eq18 (\\beta='+str(round(a_fit,5))+' +/- '+str(round(sigma_a,5))+') N= '+str(nqubits)+'$')
                # plt.title('KMS EQ 18')
                # plt.xlabel('$\\Omega$')
                # plt.ylabel('$G$')
                # plt.legend()
                # plt.tight_layout()
                # # plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'KMSfit_E='+str(E0)+'.jpg',dpi=300)
                # plt.show()
                
                
               
                
                g_av=np.mean(g)
                g_std=np.std(g)
                print(g_av)
                
                
                plt.errorbar(omegasEq_threshold,g, yerr =delta_g,  label='$G, \\beta= '+str(beta)+' s=$'+str(s0))
                # plt.plot(omegasEq_threshold,np.log(S_AB_omegaEQ_av_threshold/S_AB_omegaEQ_av_threshold[::-1]))
                # plt.plot(omegasEq_threshold,a_fit*omegasEq_threshold , label='$\\beta * \\Omega  fit Eq18 (\\beta='+str(round(a_fit,5))+' +/- '+str(round(sigma_a,5))+') N= '+str(nqubits)+' s='+str(s0)+'$')
                if TITLE:
                    plt.title('KMS EQ 18 G')
                plt.xlabel('$\\Omega$')
                plt.ylabel('$G$')
                plt.legend()
                plt.tight_layout()
                plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'KMS_G_E='+str(E0)+' s='+str(s0)+'_'+METHOD+'.jpg',dpi=300)
                plt.show()
                
                
                
                # plt.plot(omegasEq_threshold,Delta_g,  label='$\\Delta G, \\beta= '+str(beta)+' s=$'+str(s0))
                # # plt.plot(omegasEq_threshold,np.log(S_AB_omegaEQ_av_threshold/S_AB_omegaEQ_av_threshold[::-1]))
                # # plt.plot(omegasEq_threshold,a_fit*omegasEq_threshold , label='$\\beta * \\Omega  fit Eq18 (\\beta='+str(round(a_fit,5))+' +/- '+str(round(sigma_a,5))+') N= '+str(nqubits)+' s='+str(s0)+'$')
                # plt.title('KMS EQ 18 Delta G')
                # plt.xlabel('$\\Omega$')
                # plt.ylabel('$\\Delta G$')
                # plt.legend()
                # plt.tight_layout()
                # plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'KMS_G_E='+str(E0)+' s='+str(s0)+'.jpg',dpi=300)
                # plt.show()
                
                
                
                beta_fitlin_Eq18, mu_fitlin_Eq18 = np.polyfit(omegasEq_threshold, Sratlog_Eq18_threshold, 1,rcond=1e-3)
                
                popt, pcov = curve_fit(linear_model, omegasEq_threshold, Sratlog_Eq18_threshold, sigma=gsAllStd, absolute_sigma=True)
                
                a_fit, b_fit = popt
                sigma_a = np.diag(pcov)[0]
                sigma_b =  np.diag(pcov)[1]
                
                plt.errorbar(omegasEq_threshold,np.log(S_AB_omegaEQ_av_threshold/S_AB_omegaEQ_av_threshold_inv), yerr=gsAllStd)
                # plt.plot(omegasEq_threshold,np.log(S_AB_omegaEQ_av_threshold/S_AB_omegaEQ_av_threshold[::-1]))
                plt.plot(omegasEq_threshold,a_fit*omegasEq_threshold , label='$\\beta * \\Omega  fit Eq18 (\\beta='+str(round(a_fit,5))+' +/- '+str(round(sigma_a,5))+') N= '+str(nqubits)+' s='+str(s0)+'$')
                if TITLE:
                    plt.title('KMS EQ 18')
                plt.xlabel('$\\Omega$')
                plt.ylabel('$log [S_{AA}(\\Omega)/S_{AA}(-\\Omega)]$')
                plt.legend()
                plt.tight_layout()
                plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'KMSfit_E='+str(E0)+' s='+str(s0)+'_'+METHOD+'.jpg',dpi=300)
                plt.show()
                
                print(a_fit)
                
                fitlins[nqubitind,betaind,sind,0]=a_fit
                fitlins[nqubitind,betaind,sind,1]=b_fit
                fitlins_std[nqubitind,betaind,sind]=sigma_a
                
                GGavs[nqubitind,betaind,sind]=g_av
                
                GGavs3to6[nqubitind,betaind,sind]=Gav3to6
                
                Delta2Gavs3to6[nqubitind,betaind,sind]=np.sqrt(np.mean((g_3to6-beta)**2))
                
                GGstds[nqubitind,betaind,sind]=g_std
                
                deltaGavs[nqubitind,betaind,sind]=delta_g_av
                betaeffs[nqubitind,betaind,sind]=g_av
                
                DeltaGs[nqubitind,betaind,sind]=Delta_g
                
                glist[nqubitind,betaind,sind,:]=g
                
            except:
                print('skipping s='+str(s0))
        try:
            
            plt.plot(Svals,DeltaGs[nqubitind,betaind,:],  label='$\\Delta \\overline{\\mathcal{L}}, \\beta= '+str(beta)+'$')
            # plt.plot(omegasEq_threshold,np.log(S_AB_omegaEQ_av_threshold/S_AB_omegaEQ_av_threshold[::-1]))
            # plt.plot(omegasEq_threshold,a_fit*omegasEq_threshold , label='$\\beta * \\Omega  fit Eq18 (\\beta='+str(round(a_fit,5))+' +/- '+str(round(sigma_a,5))+') N= '+str(nqubits)+' s='+str(s0)+'$')
            if TITLE:
                plt.title('$KMS EQ 18 Delta \\overline{\\mathcal{L}} by s$')
            plt.xlabel('$s$')
            plt.ylabel('$\\Delta \\overline{\\mathcal{L}}$')
            plt.legend()
            plt.tight_layout()
            plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'KMS_G_beta='+str(beta)+'_'+'DeltaS='+str(DeltaS)+'_'+METHOD+'.jpg',dpi=300)
            plt.show()
        except:
            pass
            
if plotJD:
    
    #Fig 1a, for all s
   
    for [sind,s0] in enumerate(Svals):
        for [betaind,beta] in enumerate(betas):
            
            plt.plot(omegasEq_threshold, [beta] * len(omegasEq_threshold), linestyle='--', color='black', label='$\\beta='+str(beta)+'$')
            
            for [nqubitsind,nqubits] in enumerate(nqubitsA):
                
                
                betaarr=[beta,beta,beta]
                if nqubits==18:
                    plt.errorbar(omegasEq_threshold,glist[nqubitsind,betaind,sind,:], yerr=deltaGavs[nqubitsind,betaind,sind], label='N='+str(nqubits)+', s='+str(s0),linewidth=1.8)
                else:
                    plt.plot(omegasEq_threshold,glist[nqubitsind,betaind,sind,:], label='$N='+str(nqubits)+', s=$'+str(s0), linewidth=1.8)
                    
            
            if TITLE:
                plt.title('$\\overline{\\mathcal{L}}(\\Omega, \\Delta s=0, s=$'+str(s0)+')')
            plt.xlabel('$\\Omega$')
            plt.ylabel('$\\overline{\\mathcal{L}}(\\Omega, \\Delta s=0, s='+str(s0)+')/ \\Omega$')
            plt.ylim([-0.75,0.75])
            plt.legend()
            plt.tight_layout()
            plt.savefig('FDT_analysis_notes//'+'Q'+str(nqubits)+'_'+Obs1_name+'Fig1a_beta='+str(beta)+' s='+str(s0)+'_'+'DeltaS='+str(DeltaS)+'_'+METHOD+'.jpg',dpi=300)
            if beta==0.2 and s0==2:
               
                
                plt.text(
                    0.02, 0.95, "b)",        # x, y position in axes fraction
                    transform=plt.gca().transAxes,  # use axes coordinates (0–1)
                    fontsize=14,
                    fontweight="bold",
                    va="top", ha="left"      # vertical & horizontal alignment
                )
                
                plt.savefig('FDT_analysis_notes//PAPER//AppEFig2a.jpg',dpi=300)
            elif beta==0 and s0==2:
                plt.text(
                    0.02, 0.95, "a)",        # x, y position in axes fraction
                    transform=plt.gca().transAxes,  # use axes coordinates (0–1)
                    fontsize=14,
                    fontweight="bold",
                    va="top", ha="left"      # vertical & horizontal alignment
                )
                
                plt.savefig('FDT_analysis_notes//PAPER//AppEFig1a.jpg',dpi=300)
            plt.show()
  
    # Fig 1b
    
    for [betaind,beta] in enumerate(betas):
        for [nqubitsind,nqubits] in enumerate(nqubitsA):
            
            stop_index = np.argmax(DeltaGs[nqubitsind,betaind,:] == 0)
            
            if stop_index==0:
                stop_index=len(DeltaGs[nqubitsind,betaind,:])
            
            if nqubits==16 and beta==0 :
                stop_index=stop_index-1
            plt.plot(Svals[:stop_index],DeltaGs[nqubitsind,betaind,:stop_index], label='$N='+str(nqubits)+'$', linewidth=3)
            # plt.yscale('log')
          
        if TITLE:
            plt.title('$\\Delta \\overline{\\mathcal{L}}(\\Omega, \\Delta s=0, s)/ \\Omega$')
        plt.xlabel('$s$')
        plt.ylabel('$\\Delta [\\overline{\\mathcal{L}}(\\Omega, \\Delta s=0, s)]/ \\Omega$')
        plt.ylim(0.05,1)
        plt.yscale('log')
        plt.legend() 
        plt.tight_layout()
        plt.savefig('FDT_analysis_notes//'+'Q'+str(nqubits)+'_'+Obs1_name+'Fig1b_beta='+str(beta)+' N='+str(nqubits)+'_'+'DeltaS='+str(DeltaS)+'_'+METHOD+'.jpg',dpi=300)
        if beta==0.2:
            plt.text(
                    0.02, 0.95, "b)",        # x, y position in axes fraction
                    transform=plt.gca().transAxes,  # use axes coordinates (0–1)
                    fontsize=14,
                    fontweight="bold",
                    va="top", ha="left"      # vertical & horizontal alignment
                )
            plt.savefig('FDT_analysis_notes//PAPER//AppEFig2b.jpg',dpi=300)
        elif beta==0:
            plt.text(
                    0.02, 0.95, "a)",        # x, y position in axes fraction
                    transform=plt.gca().transAxes,  # use axes coordinates (0–1)
                    fontsize=14,
                    fontweight="bold",
                    va="top", ha="left"      # vertical & horizontal alignment
                )
            plt.savefig('FDT_analysis_notes//PAPER//AppEFig1b.jpg',dpi=300)
        plt.show()
        
    #Fig 2a
    for [betaind,beta] in enumerate(betas):
        for [sind,s0] in enumerate(Svals):
            if s0<5:
                plt.plot(omegasEq_threshold,glist[-1,betaind,sind,:], label='s='+str(s0),linewidth=1.6)
            
        plt.plot(omegasEq_threshold, [beta] * len(omegasEq_threshold), linestyle='--', color='black', label='$\\beta='+str(beta)+'$', linewidth=1.8)
        if TITLE:
            plt.title('$\\overline{\\mathcal{L}} (\\Omega, \\Delta s=0, s$'+'),$ N=$'+str(nqubitsA[-1]))
        plt.xlabel('$\\Omega$')
        plt.ylabel('$\\overline{\\mathcal{L}}(\\Omega, \\Delta s=0, s'+') / \\Omega$')
        # plt.yscale('log')
        if beta==0.2:
            plt.ylim(0.15,0.45)
        elif beta==0:
            plt.ylim(-0.25+beta,0.2+beta)
        plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
        # plt.legend()
        plt.tight_layout()
        plt.savefig('FDT_analysis_notes//'+'Q'+str(nqubits)+'_'+Obs1_name+'Fig2a_beta='+str(beta)+' N='+str(nqubits)+'_'+'DeltaS='+str(DeltaS)+'_'+METHOD+'.jpg',dpi=300)
        if beta==0.2:
            plt.text(
                    0.02, 0.95, "a)",        # x, y position in axes fraction
                    transform=plt.gca().transAxes,  # use axes coordinates (0–1)
                    fontsize=14,
                    fontweight="bold",
                    va="top", ha="left"      # vertical & horizontal alignment
                )
            plt.savefig('FDT_analysis_notes//PAPER//AppEFig4a.jpg',dpi=300)
        elif beta==0:
            plt.text(
                    0.02, 0.95, "a)",        # x, y position in axes fraction
                    transform=plt.gca().transAxes,  # use axes coordinates (0–1)
                    fontsize=14,
                    fontweight="bold",
                    va="top", ha="left"      # vertical & horizontal alignment
                )
            plt.savefig('FDT_analysis_notes//PAPER//AppEFig3a.jpg',dpi=300)
        plt.show()
  

    #Fig 2b from linfit, skip this for now
   
    for [betaind,beta] in enumerate(betas):
        for [nqubitsind,nqubits] in enumerate(nqubitsA):
            betaarr=np.zeros([len(Svals),1])
            for [ei,e] in enumerate(betaarr):
                betaarr[ei]=beta
            betaarr=betaarr.ravel()
            plt.scatter(Svals,fitlins[nqubitsind,betaind,:,0], label='N='+str(nqubits))
            
        plt.plot(omegasEq_threshold, [beta] * len(omegasEq_threshold), linestyle='--', color='black', label='$\\beta='+str(beta)+'$')
        if TITLE:
            plt.title('$ \\beta_{eff}^{linfit} $'+' by s')
        plt.xlabel('s')
        plt.ylabel('$ \\beta_{eff}^{linfit} (\\beta='+str(beta)+') $')
        plt.legend()
        plt.tight_layout()
        plt.savefig('FDT_analysis_notes//'+'Q'+str(nqubits)+'_'+Obs1_name+'Fig2bfitlin_beta='+str(beta)+'_'+'DeltaS='+str(DeltaS)+'_'+METHOD+'.jpg',dpi=300)
        plt.show()
    
    
    
    #plot the gamma *beta y offset
    for [betaind,beta] in enumerate(betas):
        for [nqubitsind,nqubits] in enumerate(nqubitsA):
            betaarr=np.zeros([len(Svals),1])
            for [ei,e] in enumerate(betaarr):
                betaarr[ei]=beta
            betaarr=betaarr.ravel()
            plt.scatter(Svals,fitlins[nqubitsind,betaind,:,1], label='N='+str(nqubits))
            
        plt.plot(omegasEq_threshold, [beta] * len(omegasEq_threshold), linestyle='--', color='black', label='$\\beta='+str(beta)+'$')
        if TITLE:
            plt.title('$ \\gamma \\beta $'+' by s')
        plt.xlabel('s')
        plt.ylabel('$ \\gamma \\beta (\\beta='+str(beta)+') $')
        plt.legend()
        plt.tight_layout()
        plt.savefig('FDT_analysis_notes//'+'Q'+str(nqubits)+'_'+Obs1_name+'Fig2bfitlinOFFSET_beta='+str(beta)+'_'+'DeltaS='+str(DeltaS)+'_'+METHOD+'.jpg',dpi=300)
        plt.show()
    
    
    
    #Fig 2b from G
   
    for [betaind,beta] in enumerate(betas):
        for [nqubitsind,nqubits] in enumerate(nqubitsA):
            betaarr=np.zeros([len(Svals),1])
            for [ei,e] in enumerate(betaarr):
                betaarr[ei]=beta
            betaarr=betaarr.ravel()
            plt.scatter(Svals,GGavs3to6[nqubitsind,betaind,:], label='$N=$'+str(nqubits))
            
        plt.plot(omegasEq_threshold, [beta] * len(omegasEq_threshold), linestyle='--', color='black', label='$\\beta='+str(beta)+'$',linewidth=1.8)
        if TITLE:
            plt.title('$ \\beta_{\\textrm{eff}} '+' by s$')
        plt.xlabel('s')
        plt.ylabel('$ \\beta_{\\textrm{eff}} (\\beta='+str(beta)+') $')
        plt.legend()
        plt.tight_layout()
        plt.ylim([-0.15,0.5])
        plt.savefig('FDT_analysis_notes//'+'Q'+str(nqubits)+'_'+Obs1_name+'Fig2bfromG_beta='+str(beta)+'_'+'DeltaS='+str(DeltaS)+'_'+METHOD+'.jpg',dpi=300)
        if beta==0.2:
            plt.text(
                    0.02, 0.95, "b)",        # x, y position in axes fraction
                    transform=plt.gca().transAxes,  # use axes coordinates (0–1)
                    fontsize=14,
                    fontweight="bold",
                    va="top", ha="left"      # vertical & horizontal alignment
                )
            plt.savefig('FDT_analysis_notes//PAPER//AppEFig4b.jpg',dpi=300)
        elif beta==0:
            plt.text(
                    0.02, 0.95, "b)",        # x, y position in axes fraction
                    transform=plt.gca().transAxes,  # use axes coordinates (0–1)
                    fontsize=14,
                    fontweight="bold",
                    va="top", ha="left"      # vertical & horizontal alignment
                )
            plt.savefig('FDT_analysis_notes//PAPER//AppEFig3b.jpg',dpi=300)
        plt.show()
    
  
    #Fig 2b diff from linfit
   
    for [betaind,beta] in enumerate(betas):
        for [nqubitsind,nqubits] in enumerate(nqubitsA):
            betaarr=np.zeros([len(Svals),1])
            for [ei,e] in enumerate(betaarr):
                betaarr[ei]=beta
            betaarr=betaarr.ravel()
            plt.scatter(Svals,abs(betaarr - fitlins[nqubitsind,betaind,:,0]), label='N='+str(nqubits))
        if TITLE:    
            plt.title('$\\Delta \\beta_{eff}^{linfit} $'+' by s')
        plt.xlabel('s')
        plt.ylabel('$\\Delta \\beta_{eff}^{linfit} $')
        plt.legend()
        plt.tight_layout()
        plt.savefig('FDT_analysis_notes//'+'Q'+str(nqubits)+'_'+Obs1_name+'Fig2bDifffitlin_beta='+str(beta)+'_'+'DeltaS='+str(DeltaS)+'_'+METHOD+'.jpg',dpi=300)
        plt.show()
        
    #Fig 2b diff from G
   
    for [betaind,beta] in enumerate(betas):
        for [nqubitsind,nqubits] in enumerate(nqubitsA):
            betaarr=np.zeros([len(Svals),1])
            for [ei,e] in enumerate(betaarr):
                betaarr[ei]=beta
            betaarr=betaarr.ravel()
            plt.scatter(Svals,abs(betaarr - GGavs3to6[nqubitsind,betaind,:]), label='$N=$'+str(nqubits))
        if TITLE:
            plt.title('$\\Delta \\beta_\\textrm{{eff}} '+' by s$')
        plt.xlabel('s')
        plt.ylabel('$\\Delta \\beta_\\textrm{{eff}} $')
        plt.ylim(0,0.21)
        plt.legend()
        plt.tight_layout()
        plt.savefig('FDT_analysis_notes//'+'Q'+str(nqubits)+'_'+Obs1_name+'Fig2bDifffromG_beta='+str(beta)+'_'+'DeltaS='+str(DeltaS)+'_'+METHOD+'.jpg',dpi=300)
        # if beta==0.2:
        #     plt.savefig('FDT_analysis_notes//PAPER//AppEFig6.jpg',dpi=300)
        # elif beta==0:
        #     plt.savefig('FDT_analysis_notes//PAPER//AppEFig5.jpg',dpi=300)
        plt.show()
    
    
    #Fig 2c diff from G
   
    for [betaind,beta] in enumerate(betas):
        for [nqubitsind,nqubits] in enumerate(nqubitsA):
            betaarr=np.zeros([len(Svals),1])
            for [ei,e] in enumerate(betaarr):
                betaarr[ei]=beta
            betaarr=betaarr.ravel()
            plt.scatter([Selem / nqubits for Selem in Svals],abs(betaarr - GGavs3to6[nqubitsind,betaind,:])*nqubits, label='$N=$'+str(nqubits))
        if TITLE:
            plt.title('$\\Delta \\beta_{\\textrm{eff}} N '+' by s$')
        plt.xlabel('$s/N$')
        plt.ylabel('$\\Delta \\beta_{\\textrm{eff}} N $')
        plt.legend()
        plt.tight_layout()
        plt.savefig('FDT_analysis_notes//'+'Q'+str(nqubits)+'_'+Obs1_name+'Fig2cDifffromG_beta='+str(beta)+'_DeltaS='+str(DeltaS)+'_'+METHOD+'.jpg',dpi=300)
        if beta==0.2:
            plt.ylim([0,7.5])
            plt.text(
                    0.02, 0.95, "b)",        # x, y position in axes fraction
                    transform=plt.gca().transAxes,  # use axes coordinates (0–1)
                    fontsize=14,
                    fontweight="bold",
                    va="top", ha="left"      # vertical & horizontal alignment
                )
            plt.savefig('FDT_analysis_notes//PAPER//AppEFig6.jpg',dpi=300)
        elif beta==0:
            plt.ylim([0,4])
            plt.text(
                    0.02, 0.95, "a)",        # x, y position in axes fraction
                    transform=plt.gca().transAxes,  # use axes coordinates (0–1)
                    fontsize=14,
                    fontweight="bold",
                    va="top", ha="left"      # vertical & horizontal alignment
                )
            plt.savefig('FDT_analysis_notes//PAPER//AppEFig5.jpg',dpi=300)
        plt.show()
    
    
    #Fig 2d diff from G
   
    for [betaind,beta] in enumerate(betas):
        for [nqubitsind,nqubits] in enumerate(nqubitsA):
            betaarr=np.zeros([len(Svals),1])
            for [ei,e] in enumerate(betaarr):
                betaarr[ei]=beta
            betaarr=betaarr.ravel()
            plt.scatter([Selem / nqubits for Selem in Svals],Delta2Gavs3to6[nqubitsind,betaind,:]*nqubits, label='N='+str(nqubits))
        if TITLE:
            plt.title('$\\Delta_2 \\beta_{\\textrm{eff}} N $'+' by s')
        plt.xlabel('s/N')
        plt.ylabel('$\\Delta_2 \\beta_{\\textrm{eff}} N $')
        plt.legend()
        plt.tight_layout()
        plt.savefig('FDT_analysis_notes//'+'Q'+str(nqubits)+'_'+Obs1_name+'Fig2dDifffromG_beta='+str(beta)+'_'+'DeltaS='+str(DeltaS)+'_'+METHOD+'.jpg',dpi=300)
        # if beta==0.2:
        #     plt.savefig('FDT_analysis_notes//PAPER//AppEFig6.jpg',dpi=300)
        # elif beta==0:
        #     plt.savefig('FDT_analysis_notes//PAPER//AppEFig5.jpg',dpi=300)
    
        plt.show()
    
    # for [sind,s0] in enumerate(Svals):
    #     for [betaind,beta] in enumerate(betas):
    #         betaarr=[beta,beta,beta]
    #         plt.plot(nqubitsA,abs(betaarr - fitlins[:,betaind,sind]), label='beta='+str(beta)+' s='+str(s0))
    #         plt.title('$\\mid \\beta - linear fit \\mid$'+' s='+str(s0))
    #         plt.xlabel('N')
    #         plt.ylabel('$\\mid \\beta - linear fit \\mid$')
    #         plt.legend()
    #         plt.tight_layout()
    #         plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'FiniteSizeFit_beta='+str(beta)+' s='+str(s0)+'.jpg',dpi=300)
    #         plt.show()
        
      
    
    # for [sind,s0] in enumerate(Svals):
    #     for [betaind,beta] in enumerate(betas):
    #         betaarr=[beta,beta,beta]
    #         plt.errorbar(nqubitsA,abs(betaarr - GGavs[:,betaind,sind]), yerr = GGstds[:,betaind,sind], label='beta='+str(beta)+' s='+str(s0))
    #         plt.title('$\\mid \\beta - G \\mid$'+' s='+str(s0))
    #         plt.xlabel('N')
    #         plt.ylabel('$\\mid \\beta - G \\mid$')
    #         plt.legend()
    #         plt.tight_layout()
    #         plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'FiniteSizeGav_beta='+str(beta)+' s='+str(s0)+'.jpg',dpi=300)
    #         plt.show()  
      
        
    # for [sind,s0] in enumerate(Svals):
    #     for [betaind,beta] in enumerate(betas):
    #         betaarr=[beta,beta,beta]
    #         plt.plot(nqubitsA,abs(betaarr - fitlins[:,betaind,sind]), label='beta='+str(beta)+' s='+str(s0))
    # plt.title('$\\mid \\beta - linear fit \\mid$'+' s='+str(s0))
    # plt.xlabel('N')
    # plt.ylabel('$\\mid \\beta - linear fit \\mid$')
    # plt.legend()
    # plt.tight_layout()
    # plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'FiniteSizeFitAll_beta='+str(beta)+' s='+str(s0)+'.jpg',dpi=300)
    # plt.show()
        
      
    
    # for [sind,s0] in enumerate(Svals):
    #     for [betaind,beta] in enumerate(betas):
    #         betaarr=[beta,beta,beta]
    #         plt.errorbar(nqubitsA,abs(betaarr - GGavs[:,betaind,sind]), yerr = GGstds[:,betaind,sind], label='beta='+str(beta)+' s='+str(s0))
    # plt.title('$\\mid \\beta - G \\mid$'+' s='+str(s0))
    # plt.xlabel('N')
    # plt.ylabel('$\\mid \\beta - G \\mid$')
    # plt.legend()
    # plt.tight_layout()
    # plt.savefig('FDT_analysis//'+'Q'+str(nqubits)+'_'+Obs1_name+'FiniteSizeGavAll_beta='+str(beta)+' s='+str(s0)+'.jpg',dpi=300)
    # plt.show()  
       
    