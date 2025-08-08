import numpy as np
from numpy import ndarray
from numpy.typing import NDArray
from typing import List, Any, Tuple
import random
from collections import deque
import inspect
import multiprocessing as mp
from multiprocessing.synchronize import Lock as mpLock
import time

import torch

from usefulParam.Param import ScalarParam
### use
# from ReplayBuffer.SamplingTree_pywapper import SamplingTree_pywapper
### develop
from SamplingTree_pywapper import SamplingTree_pywapper, MultiAccessSamplingTree

class BaseDistributedReplayBuffer:
    '''
    リプレイバッファクラスのルート仮想クラス
    '''

    def __init__(self, capacity: int, 
                 state_size: Tuple, action_size: int, reward_size: int=1, done_size: int=1, 
                 state_type: torch.dtype=torch.float32, action_type: torch.dtype=torch.float32, reward_type: torch.dtype=torch.float32, done_type: torch.dtype=torch.int8, 
                 device: torch.device=torch.device('cpu')):
        # インスタンス変数
        self._capacity = capacity
        self._device = device

        self._state_size = state_size
        self._action_size = action_size
        self._reward_size = reward_size
        self._done_size = done_size

        self._real_size = mp.Value('i', 0)
        self._real_size_lock = mp.Lock()
        
        # バッファ本体
        self._status = torch.empty(capacity, *self._state_size, dtype=state_type, device=self._device)
        self._actions = torch.empty(capacity, self._action_size, dtype=action_type, device=self._device)
        self._rewards = torch.empty(capacity, self._reward_size, dtype=reward_type, device=self._device)
        self._next_status = torch.empty(capacity, *self._state_size, dtype=state_type, device=self._device)
        self._dones = torch.zeros(capacity, self._done_size, dtype=done_type, device=self._device)
    
    def add(self, state: ndarray, action: ndarray, reward: ndarray, next_state: ndarray, done: ndarray):
        '''
        バッファへ経験を追加する

        Args:
            [state, action, reward, next_state, done]
        '''
        raise NotImplementedError(f"{type(self).__name__}.{inspect.currentframe().f_code.co_name} は仮想関数です")

    def add_many(self, status: ndarray, actions: ndarray, rewards: ndarray, next_status: ndarray, dones: ndarray):
        '''
        バッファへ救数の経験を追加する

        Args:
            [status, actions, rewards, next_state, dones]
            status: ndarray of shape [N, status_size]
            actions: ndarray of shape [N, action_size]
            rewards: ndarray of shape [N, reward_size]
            next_status: same status
            dones: ndarray of shape [N, done_size]
        '''
        raise NotImplementedError(f"{type(self).__name__}.{inspect.currentframe().f_code.co_name} は仮想関数です")

    def _add_onestep(self, state: torch.Tensor, action: torch.Tensor, reward: torch.Tensor, next_state: torch.Tensor, done: torch.Tensor, widx: int):
        '''
        バッファへの追加の1ステップ
        '''
        raise NotImplementedError(f"{type(self).__name__}.{inspect.currentframe().f_code.co_name} は仮想関数です")
    
    def get_sample(self, sample_size: int) -> Any:
        '''
        サンプルの取り出し
        
        Args:
            sample_size: int, 取り出すバッチサイズ
        '''
        raise NotImplementedError(f"{type(self).__name__}.{inspect.currentframe().f_code.co_name} は仮想関数です")
    
    def get_sample_onestep(self, ridx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        '''
        バッファへの追加の1ステップ
        '''
        raise NotImplementedError(f"{type(self).__name__}.{inspect.currentframe().f_code.co_name} は仮想関数です")

class UniformDistributedReplayBuffer(BaseDistributedReplayBuffer):
    def __init__(self, capacity: int, 
                 state_size: Tuple, action_size: int, reward_size: int=1, done_size: int=1, 
                 state_type: torch.dtype=torch.float32, action_type: torch.dtype=torch.float32, reward_type: torch.dtype=torch.float32, done_type: torch.dtype=torch.int8, 
                 device: torch.device=torch.device('cpu'), 
                 stripe_num: int = 100):
        super().__init__(capacity, 
                         state_size, action_size, reward_size, done_size, 
                         state_type, action_type, reward_type, done_type, 
                         device)
        self._write_idx = mp.Value('i', 0)

        # ロック機構
        self._stripe_num = stripe_num
        self._write_semaphore = [mp.Semaphore(1) for _ in range(self._stripe_num)]
        self._room_empty_semaphore = [mp.Semaphore(1) for _ in range(self._stripe_num)]
        self._get_write_idx_lock = mp.Lock()
        self._reading_reader_count = mp.Array('i', self._stripe_num)        # 読んでいるReader数
        self._reading_reader_count_locks = [mp.Lock() for _ in range(self._stripe_num)]

        self._waiting_writer_count = mp.Array('i', self._stripe_num)        # 待っているwriter数
        self._waiting_writer_count_locks = [mp.Lock() for _ in range(self._stripe_num)]
    
    def add(self, state: ndarray, action: ndarray, reward: ndarray, next_state: ndarray, done: ndarray):
        '''
        バッファへ経験を追加する

        Args:
            [state, action, reward, next_state, done]
        '''
        self.add_many(np.expand_dims(state, axis=0), 
                      np.expand_dims(action, axis=0), 
                      np.expand_dims(reward, axis=0), 
                      np.expand_dims(next_state, axis=0), 
                      np.expand_dims(done, axis=0))

    def add_many(self, status: ndarray, actions: ndarray, rewards: ndarray, next_status: ndarray, dones: ndarray):
        '''
        バッファへ救数の経験を追加する

        Args:
            [status, actions, rewards, next_state, dones]
            status: ndarray of shape [N, status_size]
            actions: ndarray of shape [N, action_size]
            rewards: ndarray of shape [N, reward_size]
            next_status: same status
            dones: ndarray of shape [N, done_size]
        '''
        write_indices = self._get_write_indices(len(status))

        # observationをtensorに変換
        status_tensor = torch.tensor(status, dtype=self._status.dtype, device=self._device)
        actions_tensor = torch.tensor(actions, dtype=self._actions.dtype, device=self._device)
        rewards_tensor = torch.tensor(rewards, dtype=self._rewards.dtype, device=self._device)
        next_status_tensor = torch.tensor(next_status, dtype=self._next_status.dtype, device=self._device)
        dones_tensor = torch.tensor(dones, dtype=self._dones.dtype, device=self._device)

        # バッファへ追加
        for write_idx, state, action, reward, next_state, done in zip(write_indices, status_tensor, actions_tensor, rewards_tensor, next_status_tensor, dones_tensor):
            self._add_onestep(state, action, reward, next_state, done, write_idx)
        
    def _add_onestep(self, state: torch.Tensor, action: torch.Tensor, reward: torch.Tensor, next_state: torch.Tensor, done: torch.Tensor, widx: int):
        '''
        バッファへの追加の1ステップ
        '''

        self.w_acquire(widx)

        try:
            # 書き込み
            self._status[widx] = state
            self._actions[widx] = action
            self._rewards[widx] = reward
            self._next_status[widx] = next_state
            self._dones[widx] = done

            with self._real_size_lock:
                self._real_size.value = min(self._real_size.value + 1, self._capacity)
        finally:
            self.w_release(widx)
    
    def get_sample(self, sample_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        '''
        サンプルの取り出し
        
        Args:
            sample_size: int, 取り出すバッチサイズ
        '''

        indices = np.random.choice(range(self._real_size.value), sample_size)

        status = torch.empty(sample_size, *self._state_size, dtype=self._status.dtype, device=self._device)
        actions = torch.empty(sample_size, self._action_size, dtype=self._actions.dtype, device=self._device)
        rewards = torch.empty(sample_size, self._reward_size, dtype=self._rewards.dtype, device=self._device)
        next_status = torch.empty(sample_size, *self._state_size, dtype=self._status.dtype, device=self._device)
        dones = torch.empty(sample_size, self._done_size, dtype=self._dones.dtype, device=self._device)

        for batch_idx, ridx in enumerate(indices):
            state, action, reward, next_state, done = self.get_sample_onestep(ridx)
            status[batch_idx] = state
            actions[batch_idx] = action
            rewards[batch_idx] = reward
            next_status[batch_idx] = next_state
            dones[batch_idx] = done
        
        return status, actions, rewards, next_status, dones
    
    def get_sample_onestep(self, ridx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        '''
        サンプルの取り出しの1ステップ

        Args:
            ridx: int. 読み取り位置
        
        Ret:
            state, action, reward, next_state, done: torch.Tensor
        '''
        self.r_acquire(ridx)

        try:
            # 読み取り
            state = self._status[ridx].clone()
            action = self._actions[ridx].clone()
            reward = self._rewards[ridx].clone()
            next_state = self._next_status[ridx].clone()
            done = self._dones[ridx].clone()
            return state, action, reward, next_state, done
        finally:
            self.r_release(ridx)
    
    def w_acquire(self, widx: int):
        stripe_idx = self._get_stripe_idx(widx)
        with self._waiting_writer_count_locks[stripe_idx]:
            self._waiting_writer_count[stripe_idx] += 1
        self._write_semaphore[stripe_idx].acquire()
        self._room_empty_semaphore[stripe_idx].acquire()
        with self._waiting_writer_count_locks[stripe_idx]:
            self._waiting_writer_count[stripe_idx] -= 1

    def w_release(self, widx: int):
        stripe_idx = self._get_stripe_idx(widx)
        self._room_empty_semaphore[stripe_idx].release()
        self._write_semaphore[stripe_idx].release()

    def r_acquire(self, ridx: int):
        stripe_idx = self._get_stripe_idx(ridx)
        
        # write中でないか確認
        with self._waiting_writer_count_locks[stripe_idx]:
            waiting_count = self._waiting_writer_count[stripe_idx]
        if waiting_count > 0:
            self._write_semaphore[stripe_idx].acquire()
            self._write_semaphore[stripe_idx].release()

        # readerのカウンタを増やす
        with self._reading_reader_count_locks[stripe_idx]:
            self._reading_reader_count[stripe_idx] += 1
            if self._reading_reader_count[stripe_idx] == 1:
                self._room_empty_semaphore[stripe_idx].acquire()

    def r_release(self, ridx: int):
        stripe_idx = self._get_stripe_idx(ridx)

        # readerのカウンタを減らす
        with self._reading_reader_count_locks[stripe_idx]:
            self._reading_reader_count[stripe_idx] -= 1
            if self._reading_reader_count[stripe_idx] == 0:
                self._room_empty_semaphore[stripe_idx].release()

    def _get_write_indices(self, size: int):
        '''
        書き込み位置(write_idx)を決定する
        '''
        write_indices = list()
        with self._get_write_idx_lock:
            for _ in range(size):
                write_idx = self._write_idx.value
                write_indices.append(write_idx)
                self._step_write_idx()
        return write_indices

    def _step_write_idx(self) -> None:
        self._write_idx.value = (self._write_idx.value + 1) % self._capacity
    
    def _get_stripe_idx(self, idx):
        '''
        write_locksのロック位置を取得
        '''
        return idx % self._stripe_num

class DistributedPERBuffer(BaseDistributedReplayBuffer):
    def __init__(self, capacity: int, 
                 alpha: ScalarParam, beta: ScalarParam, 
                 state_size: Tuple, action_size: int, reward_size: int=1, done_size: int=1, 
                 state_type: torch.dtype=torch.float32, action_type: torch.dtype=torch.float32, reward_type: torch.dtype=torch.float32, done_type: torch.dtype=torch.int8, 
                 device: torch.device=torch.device('cpu'), 
                 write_stripe_num: int = 100, tree_stripe_num: int=10, tree_write_batch_size: int=50):
        super().__init__(capacity, 
                         state_size, action_size, reward_size, done_size, 
                         state_type, action_type, reward_type, done_type, 
                         device)
        
        self._alpha = alpha
        self._beta = beta

        self._write_idx = mp.Value('i', 0)

        # 優先度木
        self._tree_stripe_num = tree_stripe_num
        self._tree_write_batch_size = tree_write_batch_size
        self._priorities = MultiAccessSamplingTree(self._capacity, self._tree_write_batch_size)

        # ロック機構
        self._write_stripe_num = write_stripe_num
        self._write_semaphore = [mp.Semaphore(1) for _ in range(self._write_stripe_num)]
        self._room_empty_semaphore = [mp.Semaphore(1) for _ in range(self._write_stripe_num)]
        self._get_write_idx_lock = mp.Lock()
        self._reading_reader_count = [mp.Value('i', 0) for _ in range(self._write_stripe_num)]        # 読んでいるReader数

        self._waiting_writer_count = [mp.Value('i', 0) for _ in range(self._write_stripe_num)]    # 待っているwriter数