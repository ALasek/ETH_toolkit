# -*- coding: utf-8 -*-
"""
Created on Wed Jul  2 12:30:29 2025

@author: Olek
"""

import scipy.io
import pickle

import glob

nqubits=18
# Es=[0.0,4.0, 7.3, 8.0, 11.0, 14.0]

beta=0.0


DeltaS=0


Obs1_name='ObsT00midJD'
METHOD='Projected'

# Load the .mat file
matching_files=glob.glob('FDT_MATLAB//Heis_'+Obs1_name+'SABEQraw_Q='+str(nqubits)+'beta='+str(beta)+'s=*_'+'DeltaS='+str(DeltaS)+'_'+METHOD+'_.mat')


for file in matching_files:
    
    index = file.find('s=')
    if index != -1 and index + 2 < len(file):
        s0 = file[index + 2]
        
    

    

    print(s0)
    mat_data = scipy.io.loadmat(file)
    
    # Optionally, remove MATLAB metadata entries
    #mat_data = {k: v for k, v in mat_data.items() if not k.startswith('__')}
    #'omegasEq', 'S_AB_omegaEQ', 'E0'
    # Save as a pickle file
    
    # print('FDT//Heis_'+Obs1_name+'SABEQraw_Q='+str(nqubits)+'beta='+str(beta)+'.0s='+str(s0)+'_'+'DeltaS='+str(ds)+'_'+METHOD+'.pickle')
    # with open('FDT//Heis_'+Obs1_name+'SABEQraw_Q='+str(nqubits)+'beta='+str(beta)+'s='+str(s0)+'_'+'DeltaS='+str(DeltaS)+'_'+METHOD+'.pickle', 'wb') as f:
    #     pickle.dump([mat_data['omegasEq'],mat_data['S_AB_omegaEQ'],mat_data['E0']], f)