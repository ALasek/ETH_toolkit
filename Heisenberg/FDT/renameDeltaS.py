# -*- coding: utf-8 -*-
"""
Created on Sat Jul 12 22:45:22 2025

@author: Olek
"""

import glob
import os

# Pattern to match files
pattern = "Heis_ObsT00midJDSABEQraw_Q=*beta=*s=*_Projected.pickle"

# Find all matching files in the current directory
matching_files = glob.glob(pattern)

for filename in matching_files:
    # Only proceed if filename ends with "_Projected"
    if filename.endswith("_Projected.pickle"):
        # Insert "_DeltaS=0" before "_Projected"
        new_filename = filename.replace("_Projected", "_DeltaS=0_Projected")
        print(f"Renaming: {filename} -> {new_filename}")
        os.rename(filename, new_filename)