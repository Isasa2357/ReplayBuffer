import gymnasium as gym
from Buffer_v3 import UniformDistributedReplayBuffer
import numpy as np
import multiprocessing as mp
from multiprocessing.sharedctypes import Value as mpValue
from typing import List
from tqdm import tqdm
import time

def worker(worker_id: int, episodes: int, buffer: UniformDistributedReplayBuffer):
    env = gym.make("LunarLander-v3")

    for episode in tqdm(range(episodes), position=worker_id):
        state, _ = env.reset()
        done = False

        status = list()
        actions = list()
        rewards = list()
        next_status = list()
        dones = list()

        step_count = 0
        while not done:
            action = np.random.choice(range(4), 1)

            next_state, reward, terminated, truncated, _ = env.step(action.item())
            done = terminated or truncated

            status.append(state)
            actions.append(action)
            rewards.append(reward)
            next_status.append(next_state)
            dones.append(done)

            if len(status) >= 1:
                buffer.add_many(np.array(status), 
                                np.array(actions), 
                                np.array(rewards), 
                                np.array(next_status), 
                                np.array(dones))

                status.clear()
                actions.clear()
                rewards.clear()
                next_status.clear()
                dones.clear()

            state = next_state
            step_count += 1

def reader_worker(buffer: UniformDistributedReplayBuffer, stop_signal):
    while not stop_signal.value:
        batch_size = 50

        batch = buffer.get_sample(batch_size)

        time.sleep(10)



def make_shared(buf: UniformDistributedReplayBuffer):
    # 共有化（CPUテンソルのみ）
    buf._status.share_memory_()
    buf._actions.share_memory_()
    buf._rewards.share_memory_()
    buf._next_status.share_memory_()
    buf._dones.share_memory_()
    return buf

if __name__ == '__main__':
    mp.set_start_method("spawn")
    buffer = UniformDistributedReplayBuffer(20000, tuple([8]), 1)

    episodes = 500
    workers_num = 50

    make_shared(buffer)

    processes: List[mp.Process] = list()
    for worker_id in range(workers_num):
        process = mp.Process(target=worker, args=(worker_id, episodes, buffer))
        processes.append(process)
    for process in processes:
        process.start()
    
    stop_signal = mp.Value('b', False)
    readprocess = mp.Process(target=reader_worker, args=(buffer, stop_signal))
    readprocess.start()
    
    for process in processes:
        process.join()
    
    stop_signal.value = True
    readprocess.join()