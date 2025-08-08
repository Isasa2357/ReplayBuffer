

### use
# from ReplayBuffer.SamplingTree import SamplingTree
### develop
from SamplingTree import SamplingTree

import numpy as np
from numpy import ndarray
from nptyping import NDArray, Float
from typing import Any, List, Tuple
from numpy.typing import NDArray
from functools import singledispatchmethod
import multiprocessing as mp
import time

class SamplingTree_pywapper:
    def __init__(self, capacity: int):
        # SamplingTree(cpp)
        self._tree_cpp = SamplingTree(capacity)    
    
    @singledispatchmethod
    def add(self, value) -> Any:
        '''
        SamplingTreeに値を追加する．
        TODO: cppからaddは加えた位置を返すように変更する
        '''
        raise NotImplementedError(f"Unsupported type: {type(value)}")

    @add.register
    def _(self, value: float) -> int:
        idx = self._tree_cpp.add(value)
        return idx

    @add.register
    def _(self, value: ndarray) -> List[int]:
        value_lst = value.tolist()
        indics = self._tree_cpp.add_multiple(value_lst)

        return indics

    def get_sample(self, sample_size: int) -> Tuple[ndarray, ndarray]:
        '''
        treeからsample_size個のサンプリングを行う．
        重複は許可
        '''
        samples, indics = self._tree_cpp.get_smaples(sample_size)

        return np.array(samples), np.array(indics)
    
    def update(self, new_value: ndarray, indics: ndarray) -> None:
        '''
        葉の値を更新する．
        '''
        self._tree_cpp.update(new_value.tolist(), indics.tolist())
    
    @property
    def total(self) -> float:
        '''
        葉の合計
        '''
        return self._tree_cpp.total()
    
    @property
    def max_leaf(self) -> float:
        '''
        葉の中で最大値であるものの値
        '''
        return self._tree_cpp.max_leaf()

class MultiAccessSamplingTree_RWLock:
    def __init__(self):
        self._write_semaphore = mp.Semaphore(1)
        self._room_empty_semaphore = mp.Semaphore(1)
        self._reading_reader_count = mp.Value('i', 0)
        self._waiting_writer_count = mp.Value('i', 0)
    
    def r_acquire(self):
        with self._waiting_writer_count.get_lock():
            waiting_writer = self._waiting_writer_count.value
        if waiting_writer > 0:
            self._write_semaphore.acquire()
            self._write_semaphore.release()
        
        with self._reading_reader_count.get_lock():
            self._reading_reader_count.value += 1
            if self._reading_reader_count.value == 1:
                self._room_empty_semaphore.acquire()

    def r_release(self):
        with self._reading_reader_count.get_lock():
            self._reading_reader_count.value -= 1
            if self._reading_reader_count.value == 0:
                self._room_empty_semaphore.release()
    
    def w_acquire(self):
        with self._waiting_writer_count.get_lock():
            self._waiting_writer_count.value += 1
        
        # readerの入場を閉鎖
        self._write_semaphore.acquire()

        # readerが全部抜けるまで待機
        self._room_empty_semaphore.acquire()

        with self._waiting_writer_count.get_lock():
            self._waiting_writer_count.value -= 1
    
    def w_release(self):
        self._room_empty_semaphore.release()
        self._write_semaphore.release()

class MultiAccessSamplingTree:
    def __init__(self, capacity: int, write_batch_size: int):
        self._tree = SamplingTree_pywapper(capacity)
        self._tree_rwl = MultiAccessSamplingTree_RWLock()
        self._write_que = mp.Queue(maxsize=65536)
        self._stop_evt = mp.Event()          # ← プロセスセーフ
        self._write_batch_size = write_batch_size
        self._proc: mp.Process | None = None

    # ユーザーが呼ぶ “予約” API（非同期）
    def add(self, values: NDArray[np.float32], indices: NDArray[np.int32]):
        for v, i in zip(values.tolist(), indices.tolist()):
            self._write_que.put((float(v), int(i)))

    def get_sample(self, sample_size: int) -> Tuple[NDArray[np.float32], NDArray[np.int32]]:
        self._tree_rwl.r_acquire()
        try:
            samples, indices = self._tree.get_sample(sample_size)  # py-wrapperの戻りに合わせる
            return np.asarray(samples, dtype=np.float32), np.asarray(indices, dtype=np.int32)
        finally:
            self._tree_rwl.r_release()

    # 常駐ループを別プロセスで起動/停止
    def start_worker(self):
        if self._proc is None or not self._proc.is_alive():
            self._stop_evt.clear()
            self._proc = mp.Process(target=self._write_loop, daemon=True)
            self._proc.start()

    def stop_worker(self, timeout: float = 2.0):
        if self._proc is not None:
            self._stop_evt.set()
            self._proc.join(timeout=timeout)
            self._proc = None

    # ---- 裏方：常駐の書き込みループ ----
    def _write_loop(self):
        items: list[tuple[float, int]] = []
        while not self._stop_evt.is_set():
            # なるべく溜める
            try:
                item = self._write_que.get(timeout=0.05)
                items.append(item)
            except Exception:
                pass

            # 追加で一気に読み切る（バースト）
            while len(items) < self._write_batch_size:
                try:
                    items.append(self._write_que.get_nowait())
                except Exception:
                    break

            if not items:
                continue  # 何も無い

            # 分解
            vals = [v for (v, _) in items]
            idxs = [i for (_, i) in items]
            items.clear()

            # 書き込み
            self._tree_rwl.w_acquire()
            try:
                self._tree.update(np.array(vals), np.array(idxs))
            finally:
                self._tree_rwl.w_release()