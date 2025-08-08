

import numpy as np
from numpy import ndarray
from typing import List, Any, Tuple
import random
from collections import deque

import torch

from usefulParam.Param import ScalarParam
### use
# from ReplayBuffer.SamplingTree_pywapper import SamplingTree_pywapper
### develop
from SamplingTree_pywapper import SamplingTree_pywapper

class NstepSampleMaker:
    '''
    N stepのSampleを作成する
    '''
    def __init__(self, n_step: int, gamma: ScalarParam, 
                 state_size: int, action_size: int, reward_size: int=1, done_size: int=1, 
                 state_type: torch.dtype=torch.float32, action_type: torch.dtype=torch.float32, reward_type: torch.dtype=torch.float32, done_type: torch.dtype=torch.int8, 
                 device: torch.device=torch.device('cpu')):
        self._device = device

        self._n_step = n_step
        self._gamma = gamma

        self._state_size = state_size
        self._action_size = action_size
        self._reward_size = reward_size
        self._done_size = done_size

        self._state_type = state_type
        self._action_type = action_type
        self._reward_type = reward_type
        self._done_type = done_type

        self._status = deque(maxlen=self._n_step)
        self._actions = deque(maxlen=self._n_step)
        self._rewards = deque(maxlen=self._n_step)
        self._next_state = torch.empty(0, device=self._device)
        self._done = torch.tensor(0, dtype=self._done_type, device=self._device)
    
    def add(self, state: torch.Tensor, action: torch.Tensor, reward: torch.Tensor, next_state: torch.Tensor, done: torch.Tensor) -> None:
        '''
        経験を追加する

        Args: 
            state, action, reward, next_state, done:
                入力する経験．deviceは変えないため，事前に適切なデバイスに入れておく必要がある
        '''
        if self._done == 1:
            self._status.clear()
            self._actions.clear()
            self._rewards.clear()
            self._next_state = torch.empty(0, device=self._device)
            self._done = torch.tensor(0, dtype=torch.int8, device=self._device)

        # 経験の連続性を確認
        if not torch.equal(self._next_state, state) and len(self._status) != 0:
            raise RuntimeError("経験が連続的ではありません")

        self._status.append(state)
        self._actions.append(action)
        self._rewards.append(reward)
        self._next_state = next_state
        self._done = done
    
    def get_sample(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        '''
        サンプルを作成する
        '''
        if not self.can_makeSample():
            raise RuntimeError("経験がサンプルのサイズ分たまっていません")

        # サンプル構成
        cnt_gamma = 1.0
        # sample_state = torch.tensor(self._status[0], dtype=self._state_type, device=self._device)
        # sample_action = torch.tensor(self._actions[0], dtype=self._action_type, device=self._device)
        # sample_reward = torch.zeros(self._reward_size, dtype=self._reward_type, device=self._device)
        # sample_next_state = torch.tensor(self._next_state, dtype=self._state_type, device=self._device)
        # sample_done = torch.tensor(self._done, dtype=self._done_type, device=self._device)

        sample_state = self._status[0]
        sample_action = self._actions[0]
        sample_reward = torch.zeros(self._reward_size, dtype=self._reward_type, device=self._device)
        sample_next_state = self._next_state
        sample_done = self._done

        for reward in self._rewards:
            sample_reward += cnt_gamma * reward
            cnt_gamma *= self._gamma.tensor_value

        return sample_state, sample_action, sample_reward, sample_next_state, sample_done
        

    def can_makeSample(self):
        '''
        サンプルが作成可能か．
        すなわち，N個の経験がたまっているか
        '''
        return len(self._status) == self._n_step