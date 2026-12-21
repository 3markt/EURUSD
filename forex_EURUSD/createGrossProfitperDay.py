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



def calcGrossProfitPerDay(df_day):

    df_day['longProfit'] = np.where(df_day['WL'] > 0, df_day['WL'],0)
    df_day['longProfit'] = df_day['longProfit'].cumsum()
    df_day['shortProfit'] = np.where(df_day['WL'] < 0, -1*df_day['WL'], 0)
    df_day['shortProfit'] = df_day['shortProfit'].cumsum()
    df_day['longTrade'] = np.where(df_day['WL'] > 0, 1,0)
    df_day['shortTrade'] = np.where(df_day['WL'] < 0, 1, 0)
    df_day['longTrade'] = df_day['longTrade'].cumsum()
    df_day['shortTrade'] = df_day['shortTrade'].cumsum()

    return df_day




def createGrossProfit(df):

    df['WL'] = 10000 * (df['Close'] - df['Close'].shift(1)) / df['Close']

    days = df.groupby(df.index.date).count().index.tolist()
    #days = [d.strftime("%Y-%m-%d") for d in days]
    df_new = pd.DataFrame()
    list_df = []
    df_gpMeanStd = pd.DataFrame(0,
                                index=range(288),
                                columns=['sumLongProfit',
                                         'sum2LongProfit',
                                         'sumShortProfit',
                                         'sum2ShortProfit',
                                         'sumLongTrade',
                                         'sum2LongTrade',
                                         'sumShortTrade',
                                         'sum2ShortTrade'])
    n = 0
    for day in days:
        df_day = df[df.index.date == day]
        if (len(df_day) == 288):
            n += 1
            df_gp = calcGrossProfitPerDay(df_day)
            list_df.append(df_gp)
            """
            if (len(df_new) > 0):
                df_new = pd.concat([df_new, df_gp], ignore_index=False)
            else:
                df_new = df_gp.copy()
            """
            df_item = df_gp.copy()
            df_item.reset_index(drop=True, inplace=True)
            df_gpMeanStd['sumLongProfit'] += df_item['longProfit']
            df_gpMeanStd['sum2LongProfit'] += df_item['longProfit']**2
            df_gpMeanStd['sumShortProfit'] += df_item['shortProfit']
            df_gpMeanStd['sum2ShortProfit'] += df_item['shortProfit']**2
            df_gpMeanStd['sumLongTrade'] += df_item['longTrade']
            df_gpMeanStd['sum2LongTrade'] += df_item['longTrade']**2
            df_gpMeanStd['sumShortTrade'] += df_item['shortTrade']
            df_gpMeanStd['sum2ShortTrade'] += df_item['shortTrade']**2

    df_new = pd.concat(list_df, ignore_index=False)
    df_gpMeanStd['meanLongProfit'] = df_gpMeanStd['sumLongProfit'] / n
    df_gpMeanStd['stdLongProfit'] = np.sqrt((df_gpMeanStd['sum2LongProfit'] \
                                             - df_gpMeanStd['sumLongProfit']**2 / n) / n)
    df_gpMeanStd['meanShortProfit'] = df_gpMeanStd['sumShortProfit'] / n
    df_gpMeanStd['stdShortProfit'] = np.sqrt((df_gpMeanStd['sum2ShortProfit'] \
                                              - df_gpMeanStd['sumShortProfit']**2 / n) / n)
    df_gpMeanStd['meanLongTrade'] = df_gpMeanStd['sumLongTrade'] / n
    df_gpMeanStd['stdLongTrade'] = np.sqrt((df_gpMeanStd['sum2LongTrade'] \
                                             - df_gpMeanStd['sumLongTrade']**2 / n) / n)
    df_gpMeanStd['meanShortTrade'] = df_gpMeanStd['sumShortTrade'] / n
    df_gpMeanStd['stdShortTrade'] = np.sqrt((df_gpMeanStd['sum2ShortTrade'] \
                                             - df_gpMeanStd['sumShortTrade']**2 / n) / n)

    df_gpMeanStd['n'] = n

    return df_new, df_gpMeanStd



cpath = '/home/uwe/Hope/data/raw/EURUSD/'
ppath = '/home/uwe/Hope/data/processed/EURUSD/'

cfiles = [f for f in listdir(cpath) if isfile(join(cpath, f))]
cfiles.sort()
print(cfiles[-1])
df = pd.DataFrame()
for c in cfiles:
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

df, df_gpMeanStd = createGrossProfit(df)
df.to_csv(ppath + 'grossProfitPerDay.csv')
df_gpMeanStd.to_csv(ppath + 'gpMeanStd.csv')


