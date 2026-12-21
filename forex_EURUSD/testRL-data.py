#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Mar 10 09:30:10 2021

@author: uwe.mueller
"""
import numpy as np
import pandas as pd
from os import listdir, makedirs
from os.path import isfile, join, isdir
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
#plt.figure(figsize=(12, 8)) # Schön groß machen!


path = '/home/uwe/Hope/data/final/EURUSD/RL-data/'
file = 'day-2022-01-24.npy'

y = np.load(path + file, allow_pickle=True)[2].flatten()
print(y.shape, len(y))
#x = range(len(y))

# Startzeit definieren (Datum ist hier egal, wir nutzen nur die Uhrzeit)
startzeit = datetime(2000, 1, 1, 3, 0)

# Mapping für die 252 Schritte (0 bis 251) erzeugen
x = [(startzeit + timedelta(minutes=i * 5)).strftime("%H:%M")
    for i in range(252)]
print(x)
fig, ax = plt.subplots(figsize=(12, 8))
ax.plot(x, y)
# Zeigt nur jeden 12. String als Label an
ax.set_xticks(range(0, len(x), 12))
ax.set_xticklabels(x[::12], rotation=45)

#plt.scatter(x, y, linewidth=0.1)
plt.grid()
plt.show()

