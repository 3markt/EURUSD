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
import datetime
import ta
import pywt



def calcMaxProfitPerDay(df_day):

    df_day['longProfit'] = np.where(df_day['WL'] > 0, df_day['WL'],0)
    df_day['longProfit'] = df_day['longProfit'].cumsum()
    df_day['shortProfit'] = np.where(df_day['WL'] < 0, -1*df_day['WL'], 0)
    df_day['shortProfit'] = df_day['shortProfit'].cumsum()

    return df_day




def createMaxProfit(df):

    df['WL'] = 10000 * (df['Close'] - df['Close'].shift(1)) / df['Close']

    days = df.groupby(df.index.date).count().index.tolist()
    #days = [d.strftime("%Y-%m-%d") for d in days]
    df_new = pd.DataFrame()
    print(days[0])
    print(df.index.date)
    for day in days:
        df_day = df[df.index.date == day]
        if (len(df_new) > 0):
            df_new = pd.concat([df_new, calcMaxProfitPerDay(df_day)], ignore_index=False)
        else:
            df_new = calcMaxProfitPerDay(df_day)

    return df_new




def createTechInd(df):

#    df['scaledClose'] = df['Close']

    df['WL'] = 10000 * (df['Close'] - df['Close'].shift(1)) / df['Close']

    """
    df['zeitIndex'] = df.index.hour + df.index.minute / 60

    df['round_lot'] = 10000 * (df['Close'] - df['Close'].round(decimals=2))

    BB = ta.volatility.BollingerBands(df['Close'],
                                      window=10,
                                      window_dev=2)
    df['bb_h'] = (BB.bollinger_hband() - df['Close']) / df['Close']
    df['bb_l'] = (BB.bollinger_lband() - df['Close']) / df['Close']

    MACD = ta.trend.MACD(df['Close'],
                         window_slow=26,
                         window_fast=12,
                         window_sign=9)
    df['macd'] = MACD.macd()/df['Close']
    df['macd_d'] = MACD.macd_diff()/df['Close']

    df['rsi'] = ta.momentum.RSIIndicator(df['Close'], 14).rsi()
    """

    df = df.dropna()

    return df



cpath = '/home/uwe/Hope/data/raw/EURUSD/'
ppath = '/home/uwe/Hope/data/processed/EURUSD/'

cfiles = [f for f in listdir(cpath) if isfile(join(cpath, f))]
cfiles.sort()
print(cfiles[-1])
df = pd.DataFrame()
for c in cfiles[-1:]:
    print(c)
    if (c == 'EURUSD_M5_20230219_20260731.csv'):
        dfirst = False
    else:
        dfirst = True
    dfi = pd.read_csv(cpath + c, parse_dates=[0], dayfirst=dfirst)
    dfi.rename({'Gmt time': 'ttime'}, inplace=True, axis=1)
    dfi = dfi[['ttime', 'Open', 'High', 'Low', 'Close', 'Volume']]
    df = pd.concat([df, dfi])
#
# re-initialisieren
df.reset_index(drop=True, inplace=True)
#
# Sicherstellen, dass das Datetime-Format aktiv ist
df['ttime'] = pd.to_datetime(df['ttime'], utc=True,  format='mixed', dayfirst=True)
#
# und vorsichtshalber nochmals sortieren
df = df.sort_values(by='ttime').reset_index(drop=True)
#
# Addiere 5 Minuten zur Zeit, um das Label auf die rechte Seite zu bekommen
df['ttime'] = df['ttime'] + pd.Timedelta(minutes=5)
#
# und jetzt der Index auf datetime
df.set_index(pd.DatetimeIndex(df.ttime, name='time'), inplace=True)
df.drop('ttime', inplace=True, axis=1)

print('Anzahl Rohdaten', len(df))
#
# Löschen der Daten für Freitag ab 22:00 Uhr, Samstag komplett und Sonntage bis 21:00 Uhr
df = df[~((df.index.weekday == 4) & (df.index.hour > 21))]
#
# ... und Sonntag bis 21:00 Uhr
df = df[~((df.index.weekday == 6) & (df.index.hour < 21))]
#
# Korrektur der Winterzeiten (Sonntage ab 22 Uhr - ein kleiner Fehler bleibt)
df = df[~(df.index.month.isin([1, 2, 3, 11, 12]) & (df.index.weekday == 6) & (df.index.hour < 22))]
#
# Korrektur der Sommerzeiten (Freitage bis 21 Uhr - ein kleiner Fehler bleibt)
df = df[~(df.index.month.isin([4, 5, 6, 7, 8, 9, 10]) & (df.index.weekday == 4) & (df.index.hour > 20))]
#
# ... und jetzt verschieben wir die Daten vom Sonntag auf den Freitag
df.index = df.index.where(df.index.weekday != 6, df.index - pd.DateOffset(days=2))

print('Anzahl Daten nach Löschen von Samstag und Transferieren von Sonntag auf Freitag', len(df))
#
# Löschen aller Duplikate, insbesondere beim Übergang von Sommerzeit auf Winterzeit
df = df[~df.index.duplicated(keep='first')]
#
# Auffüllen von fehlenden Werte: aufgrund vom Wechsel von Winter-
# auf Sommerzeit (es fehlt dann 1 Stunde), oder aufgrund von System-
# ausfällen
df = df.sort_index()
df = df.asfreq('5min', method='ffill')
#
# Löschen der Samstage und Sonntage komplett, falls noch etwas übrig ist
print('vor Löschen Samstag & Sonntag', len(df))
df = df[~(df.index.weekday == 5)]
df = df[(df.index.weekday != 6)]
print('nach Löschen Samstag & Sonntag', len(df))
# Weihnachten, Sylvester und Neujahr müssen komplett weg, da die Daten i.d.R. nicht vollständig sind
df = df[(df.index.month != 12) | (df.index.day != 24)]
df = df[(df.index.month != 12) | (df.index.day != 25)]
df = df[(df.index.month != 12) | (df.index.day != 31)]
df = df[(df.index.month != 1) | (df.index.day != 1)]
print('Anzahl Daten nach Löschen von Feiertagen', len(df))

df = createTechInd(df)
df = createMaxProfit(df)
df.to_csv(ppath + 'test_ta.csv')

"""
#
# Prüfen der Anzahl Tage != 288
df_tag = df.resample("D").size().to_frame(name="anzahl")
df_tag["wochentag"] = df_tag.index.day_name(locale="de_DE.utf8")
print('Anzahl Tage insgesamt:', len(df_tag))
df_tag = df_tag[df_tag['anzahl'] < 288]
print('Anzahl Tage mit weniger als 288 5-min Intervalle', len(df_tag))

df_tag.to_csv(ppath + 'df_tage.csv')

# Prüfen wie viele gleiche Werte pro Tag
df_gleich = pd.DataFrame(index=df.index, columns=["wert", 'IstGleich'])
df_gleich['wert'] = df['Close'] - df['Close'].shift(1)
df_gleich['IstGleich'] = np.where(df_gleich['wert'] == 0, 1, 0)
df_gleich = df_gleich[['IstGleich']].resample('D').sum()
df_gleich["wochentag"] = df_gleich.index.day_name(locale="de_DE.utf8")
print(df_gleich.head())
df_gleich.to_csv(ppath + 'df_gleich.csv')
"""

