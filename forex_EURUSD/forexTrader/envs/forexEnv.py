import gym
#import gymnasium as gym
from gym import spaces
#from gymnasium import spaces
import gc
import sys
import pandas as pd
import numpy as np
from enum import Enum
import random
from os import listdir
from os.path import isfile, join



class Actions(Enum):
    Hold = 0
    Buy = 1
    Sell = -1



class Positions(Enum):
    Nothing = 0
    Long = 1
    Short = -1



class ForexEnv(gym.Env):

    metadata = {'render.modes': ['human']}

    def __init__(self, data_path, window_size, batch_size,):

        self.data_path = data_path  + 'RL-data/'
        self.current_path = data_path + 'current/'
        self.ts = window_size
        self.bs = batch_size
        self.n_batch = 1000
        self.batch_duration = 1000
        self.pip = 10000
        self.position = Positions.Nothing
        self.start_tick = 0
        self.end_tick = self.bs - 1
        self.trade_fee = 1.0
        self.no_trade_fee = -0.075
        self.iteration = 0

        # episode
        self.done = False
        self.current_tick = self.start_tick
        self.last_trade_tick = None
        self.total_reward = 0.
        self.total_reward_long = 0.
        self.total_reward_short = 0.
        self.n_long = 0
        self.n_short = 0
        self.n_hold = 0
        #
        # Auswahl der training files
        self.dfiles = [f for f in listdir(self.data_path) if isfile(join(self.data_path, f)) \
                       and f[:3] == 'day']
        self.dfiles.sort()
        self.validDays = [f[4:14] for f in self.dfiles]
        self.n_days = len(self.dfiles)
        self.days = np.random.choice(range(self.n_days),
                                     size=min(self.n_batch, len(self.dfiles)),
                                     replace=False)
        self.all_data = np.array((), dtype=object)
        #
        # Initiales laden der Daten eines Tages
        self.all_data = np.append(self.all_data,
                                  np.load(self.data_path + self.dfiles[-1], allow_pickle=True)).reshape(1,5)
        print('Anzahl Features = ', self.all_data[0][3].shape[2])
        #
        # current_profit variables
        self.mean_cp = 0.0
        self.std_cp = 1.0
        self.cnt_calculate_current_vars = 0
        self.sum_current_profit = 0.0
        self.sum2_current_profit = 0.0

        # current_trade_length variables
        self.mean_ctl = 0
        self.std_ctl = 1
        self.sum_current_trade_length = 0
        self.sum2_current_trade_length = 0
        
        # spaces
        self.ff = self.all_data[0][3].shape[2]
        self.action_space = spaces.Discrete(len(Actions))
        self.observation_space = spaces.Box(low=-np.inf, 
                                            high=np.inf, 
                                            shape=(self.ts*self.ff,), 
                                            dtype=np.float32)



    def reset(self, seed=None, options=None):
        #
        # Initialisierung der R-L-Umgebung für einen neuen Tages-Durchlauf
        #
        super().reset(seed=seed)
        # Standard-Fallbacks definieren, falls keine Datumsangaben übergeben werden
        iteration = None
        start_dt = None
        end_dt = None
        new_data = None
        #
        # Werte aus dem options-Dictionary auslesen, falls vorhanden
        if options is not None:
            iteration = options.get("iteration")
            start_dt = options.get("start_dt")
            end_dt = options.get("end_dt")
            new_data = options.get("new_data")

        self.iteration = iteration
        if (new_data > 0 or iteration%self.batch_duration == 0):
            #
            # lade neue Batches aus dem Zeitfenster [start_dt - end_dt]
            #
            dfiles = [f for f in self.dfiles if f[4:14] >= start_dt and f[4:14] <= end_dt]
            dfiles.sort()
            #
            # prüfen ob mehr daten als n_batch gewünscht
            if (len(dfiles) < self.n_batch):
                # alle ausgewählten daten kommen ins batch
                sfiles = dfiles
            else:
                # wähle daten zufällig ins batch
                p = np.ones_like(dfiles, dtype=float)
                #
                # neuere Daten bekommen eine höhere Wahrscheinlichkeiten ausgewählt zu werden, so dass das Modell
                # immer für die aktuellste Datensituation trainiert wird
                nn = len(p)
                n1 = int(nn/3)
                n2 = int(2*nn/3)
                p[n1:n2] += 0.5
                p[n2:] += 1
                if (new_data > 0):
                    # neue Daten, die das Modell noch nie gesehen hat, bekommen die höchste Wahrscheinlichkeit
                    # ausgewählt zu werden
                    p[nn-new_data:] += 2
                #
                # Normierung des p-Vektors und zufällige Auswahl der Daten, die in den Replay-Buffer gezogen werden
                # können
                p = p/sum(p)
                sfiles = np.random.choice(dfiles, size=self.n_batch, replace=False, p=p)
            #
            # Laden der Daten
            self.all_data = np.array((), dtype=object)
            for s in sfiles:
                self.all_data = np.append(self.all_data,
                                          np.load(self.data_path + s, allow_pickle=True))
            self.all_data = self.all_data.reshape(len(sfiles), 5)
            print('ForexEnv: neue Daten geladen bei Iteration', iteration)
        #
        # wähle zufällig eine batch_id in den Repla-Buffer
        self.batch_id = random.randint(0, self.all_data.shape[0] - 1)

        self.position = Positions.Nothing
        self.prices, self.rewards, self.transcost, self.dttimes, self.feature_values = self.prepare_data()
        self.done = False
        self.end_tick = self.bs - 1
        self.current_tick = self.start_tick
        self.last_trade_tick = None
        self.total_reward = 0.
        self.total_reward_long = 0.
        self.total_reward_short = 0.
        self.n_long = 0
        self.n_short = 0
        self.n_hold = 0
        self.state = self.feature_values[self.start_tick]
        self.state = self.get_state()
        
        info = dict(
            datetime = self.dttimes[self.current_tick][0][:16],
            batch_id = self.all_data[self.batch_id][0],
            i = self.current_tick,
            last_trade = self.last_trade_tick,
            profit = 0.0,
            total_reward = self.total_reward,
            total_reward_long = self.total_reward_long,
            total_reward_short = self.total_reward_short,
            n_long_trades = self.n_long,
            n_short_trades = self.n_short,
            n_hold_trades = self.n_hold,
            position = self.position,
            action = Actions.Hold
        )

        return (self.state, info)


    def step(self, action): 
        assert action in [-1, 0, 1]

        if (self.current_tick == self.end_tick):
            self.done = True
            action = Actions.Hold.value
            
        reward = self.calculate_reward(action)
        
        profit, p_long, p_short, long, short, hold = self.calculate_profit(action)
        self.total_reward += profit
        self.total_reward_long += p_long
        self.total_reward_short += p_short
        self.n_long += long
        self.n_short += short
        self.n_hold += hold
        info = dict(
            datetime = self.dttimes[self.current_tick][0][:16],
            batch_id = self.all_data[self.batch_id][0],
            i = self.current_tick,
            last_trade = self.last_trade_tick,
            profit = profit,
            total_reward = self.total_reward,
            total_reward_long = self.total_reward_long,
            total_reward_short = self.total_reward_short,
            n_long_trades = self.n_long,
            n_short_trades = self.n_short,
            n_hold_trades = self.n_hold,
            position = self.position,
            action = action
        )

        if (action == Actions.Buy.value and self.position in [Positions.Nothing, Positions.Short]):
            self.position = Positions.Long
            self.last_trade_tick = self.current_tick
        elif (action == Actions.Sell.value and self.position in [Positions.Nothing, Positions.Long]):
            self.position = Positions.Short
            self.last_trade_tick = self.current_tick
        elif (action == Actions.Hold.value and self.position in [Positions.Long, Positions.Short]):
            self.position = Positions.Nothing
            self.last_trade_tick = None
            
        if not self.done:
            self.current_tick += 1
            
        new_state = self.get_state()
        
        return new_state, reward, self.done, False, info



    def get_state(self):
        #
        # zwischenspeichern von simulierter Position und Current Profit
        self.state = self.state.reshape(self.ts, self.ff)
        position_currVars = self.state[1:, :3]
        self.state = self.feature_values[self.current_tick]
        #
        # überschreiben der simulierten Position und Current Profit
        currProfit, currTradeLength = self.calculate_current_vars()
        self.state[:-1, :3] = position_currVars
        self.state[-1, 0] = self.position.value
        self.state[-1, 1] = currProfit
        self.state[-1, 2] = currTradeLength

        return np.float32(self.state).reshape(self.ts*self.ff)



    def render(self, mode='human'):

        pass


    def prepare_data(self):      
        
        dttimes = self.all_data[self.batch_id][1]
        prices = self.all_data[self.batch_id][2].reshape(self.bs)
        rewards = np.zeros_like(prices, dtype=float)
        rewards[:-1] = (self.pip * np.log(prices[1:] / prices[:-1]))
        rewards = np.clip(rewards, -5, 5)
        transcost = self.pip*np.log(1 + ((self.trade_fee/self.pip)/prices))
        feature_values = self.all_data[self.batch_id][3]

        return prices, rewards, transcost, dttimes, feature_values



    def calculate_reward(self, action):
        #
        # Methode berechnet den RL-reward basierend auf den Werten von Log Profit, Position und Action
        #
        assert action in [-1, 0, 1]

        r = 0.0
        if (self.position == Positions.Nothing and action == Actions.Buy.value):
        # reward for opening a Long position
            r = action*self.rewards[self.current_tick] - self.transcost[self.current_tick]
        elif (self.position == Positions.Nothing and action == Actions.Sell.value):
        # reward for opening a short position
            r = action*self.rewards[self.current_tick] - self.transcost[self.current_tick]
        elif (self.position == Positions.Nothing and action == Actions.Hold.value):
        # reward for doing nothing
            r = self.no_trade_fee
        elif (self.position == Positions.Long and action == Actions.Hold.value):
        # reward for closing a long position
            r = 0.0
        elif (self.position == Positions.Long and action == Actions.Buy.value):
        # reward for holding a long position - no trading fees
            r = action*self.rewards[self.current_tick]
        elif (self.position == Positions.Long and action == Actions.Sell.value):
        # reward for closing a long position and opening a short one
            r = action*self.rewards[self.current_tick] - self.transcost[self.current_tick]
        elif (self.position == Positions.Short and action == Actions.Hold.value):
        # reward for closing a short position
            r = 0.0
        elif (self.position == Positions.Short and action == Actions.Sell.value):
       # reward for holding a short position - no trading fees
            r = action*self.rewards[self.current_tick]
        elif (self.position == Positions.Short and action == Actions.Buy.value):
        # reward for closing a short position and opening a long one
            r = action*self.rewards[self.current_tick] - self.transcost[self.current_tick]

        return r
    
    
    
    def calculate_current_vars(self):
        #
        # calculates the profit until the current state
        #
        if (self.position == Positions.Long):
            currProfit = self.pip * np.log(self.prices[self.current_tick] \
                                     / self.prices[self.last_trade_tick]) - self.transcost[self.last_trade_tick]
            currTradeLength = self.current_tick - self.last_trade_tick
        elif (self.position == Positions.Short):
            currProfit = -self.pip * np.log(self.prices[self.current_tick] \
                                    / self.prices[self.last_trade_tick]) - self.transcost[self.last_trade_tick]
            currTradeLength = self.current_tick - self.last_trade_tick
        else:
            currProfit = 0.0
            currTradeLength = 1

        if (self.iteration < 1000000):
            # calculate current profit mean & std
            self.cnt_calculate_current_vars += 1
            self.sum_current_profit += currProfit
            self.sum2_current_profit += currProfit ** 2
            self.mean_cp = self.sum_current_profit / self.cnt_calculate_current_vars
            self.std_cp = np.sqrt(self.sum2_current_profit / self.cnt_calculate_current_vars \
                                    - self.mean_cp ** 2)
            # calculate current trade length mean & std
            self.sum_current_trade_length += currTradeLength
            self.sum2_current_trade_length += currTradeLength ** 2
            self.mean_ctl = self.sum_current_trade_length / self.cnt_calculate_current_vars
            self.std_ctl = np.sqrt(self.sum2_current_trade_length / self.cnt_calculate_current_vars \
                                   - self.mean_ctl ** 2)

            if (self.cnt_calculate_current_vars % 500000 == 0):
                pd.DataFrame({'mean_cp': [self.mean_cp],
                              'std_cp': [self.std_cp],
                              'mean_ctl': [self.mean_ctl],
                              'std_ctl': [self.std_ctl]}).to_csv(self.current_path + 'current_vars.csv',
                                                                 index=False)

        if (self.std_cp == 0.0):
            self.std_cp = 1.0
        if (self.std_ctl == 0.0):
            self.std_ctl = 1.0

        currProfit = (currProfit - self.mean_cp) / self.std_cp
        currTradeLength = (currTradeLength - self.mean_ctl)/self.std_ctl

        if (currProfit > 5):
            currProfit = 5
        elif (currProfit < -5):
            currProfit = -5

        if (currTradeLength > 5):
            currTradeLength = 5
        elif (currTradeLength < -5):
            currTradeLength = -5

        return currProfit, currTradeLength
        
        
    
    def calculate_profit(self, action):
        assert action in [-1, 0, 1]

        r = 0.
        r_long = 0.
        r_short = 0.
        long = 0
        short = 0
        hold = 0
        if (self.position == Positions.Long and action in (Actions.Hold.value, Actions.Sell.value)):
            r = action*self.pip * (self.prices[self.current_tick] - self.prices[self.last_trade_tick]) - self.trade_fee
            r_long = r
            long = 1
        elif (self.position == Positions.Short and action in (Actions.Hold.value, Actions.Buy.value)):
            r = action*self.pip * (self.prices[self.current_tick] - self.prices[self.last_trade_tick]) - self.trade_fee
            r_short = r
            short = 1
        elif (self.position == Positions.Nothing and action in (Actions.Buy.value, Actions.Sell.value)):
            r = 0.
            hold = 1
        return r, r_long, r_short, long, short, hold



    def isValidDay(self, day):
        #
        # Methode prüft, ob ein Tag in RL-Data enthalten ist
        #
        return day in self.validDays



    def getRL_Data(self, day):
        #
        # gibt die RL-Daten für einen bestimmten Tag zurück
        #
        if (self.isValidDay(day)):
            return np.load(self.data_path + 'day-' + day + '.npy', allow_pickle=True)
        else:
            sys.exit('env.getRL_Data: kein valider Tag: ' + day)