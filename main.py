from time import perf_counter
import csv
from pathlib import Path
import numpy as np
from numba import njit


DATA_FILES = [
    "data/data80.txt",
    "data/data90.txt",
    "data/data100.txt",
    "data/data110.txt",
    "data/data120.txt",
]


def get_tasks(path):
    tasks = []
    with open(path, "r", encoding="utf-8") as file:
        header = file.readline().split()
        if len(header) != 2:
            raise Exception("Invalid input file format")

        n, machines = map(int, header)

        for _ in range(n):
            timeList = file.readline().split()
            if len(timeList) != machines:
                raise Exception("Invalid input file format")
            tasks.append([int(x) for x in timeList])

    return tasks


def get_cmax(tasks, order):
    if not order:
        return 0

    machines = len(tasks[0])
    currentEnd = [0] * machines

    first_task = tasks[order[0]]
    currentEnd[0] = first_task[0]
    for m in range(1, machines):
        currentEnd[m] = currentEnd[m - 1] + first_task[m]

    for i in range(1, len(order)):
        task = tasks[order[i]]
        currentEnd[0] += task[0]
        for m in range(1, machines):
            currentEnd[m] = max(currentEnd[m], currentEnd[m - 1]) + task[m]

    return int(currentEnd[-1])


@njit(cache=True)
def _get_cmax_numba(tasks, order, order_len):
    if order_len == 0:
        return 0

    machines = tasks.shape[1]
    currentEnd = np.zeros(machines, dtype=np.int64)

    first_task = order[0]
    currentEnd[0] = tasks[first_task, 0]
    for m in range(1, machines):
        currentEnd[m] = currentEnd[m - 1] + tasks[first_task, m]

    for i in range(1, order_len):
        task_idx = order[i]
        currentEnd[0] += tasks[task_idx, 0]
        for m in range(1, machines):
            prev = currentEnd[m]
            left = currentEnd[m - 1]
            if prev > left:
                currentEnd[m] = prev + tasks[task_idx, m]
            else:
                currentEnd[m] = left + tasks[task_idx, m]

    return int(currentEnd[-1])

@njit(cache=True)
def _qneh_numba_core(tasks):
  n, m = tasks.shape
  if n == 0:
    return np.empty(0, dtype=np.int64)

  priorities = np.empty(n, dtype=np.int64)
  for i in range(n):
    row_sum = 0
    for machine in range(m):
      row_sum += tasks[i, machine]
    priorities[i] = row_sum

  order = np.arange(n, dtype=np.int64)
  for i in range(1, n):
    key_idx = order[i]
    key_priority = priorities[key_idx]
    j = i - 1
    while j >= 0 and priorities[order[j]] < key_priority:
      order[j + 1] = order[j]
      j -= 1
    order[j + 1] = key_idx
  pi = np.empty(n, dtype=np.int64)
  pi_len = 1
  pi[0] = order[0]

  forward = np.zeros((n + 1, m), dtype=np.int64)
  backwards = np.zeros((n + 1, m), dtype=np.int64)

  for idx in range(1, n):
    job = order[idx]
    job_t_0 = tasks[job, 0]

    for i in range(1, pi_len + 1):
      task_idx = pi[i - 1]
      forward[i, 0] = forward[i - 1, 0] + tasks[task_idx, 0]

      for machine in range(1, m):
        prev = forward[i - 1, machine]
        left = forward[i, machine - 1]
        if prev > left:
          forward[i, machine] = prev + tasks[task_idx, machine]
        else:
          forward[i, machine] = left + tasks[task_idx, machine]

    for i in range(pi_len - 1, -1, -1):
      task_idx = pi[i]
      backwards[i, m - 1] = backwards[i + 1, m - 1] + tasks[task_idx, m - 1]

      for machine in range(m - 2, -1, -1):
        nxt = backwards[i + 1, machine]
        right = backwards[i, machine + 1]
        if nxt > right:
          backwards[i, machine] = nxt + tasks[task_idx, machine]
        else:
          backwards[i, machine] = right + tasks[task_idx, machine]

    best_pos = 0
    best_cmax = 9223372036854775807

    for pos in range(pi_len + 1):
      time_val = forward[pos, 0] + job_t_0
      cmax_val = time_val + backwards[pos, 0]

      for machine in range(1, m):
        if time_val < forward[pos, machine]:
          time_val = forward[pos, machine] + tasks[job, machine]
        else:
          time_val = time_val + tasks[job, machine]

        cmax_candidate = time_val + backwards[pos, machine]
        if cmax_candidate > cmax_val:
          cmax_val = cmax_candidate

      if cmax_val < best_cmax:
        best_cmax = cmax_val
        best_pos = pos

    for p in range(pi_len, best_pos, -1):
      pi[p] = pi[p - 1]

    pi[best_pos] = job
    pi_len += 1

  return pi[:pi_len]


def qneh(tasks):
  if len(tasks) == 0:
    return []

  tasks_np = np.asarray(tasks, dtype=np.int64)
  if tasks_np.ndim != 2:
    raise ValueError("tasks must be a 2D array-like structure")
  return _qneh_numba_core(tasks_np).tolist()

@njit(cache=True)
def _sa_numba_core(tasks, initial_order, track_temperature=False):
    n = tasks.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    current_order = initial_order.copy()
    current_cmax = _get_cmax_numba(tasks, current_order, n)

    best_order = current_order.copy()
    best_cmax = current_cmax

    temp = 5000.0
    temp_mod = 0.9999

    history = np.empty(100000, dtype=np.int64)
    temp_history = np.empty(100000, dtype=np.float64)

    for i in range(100001):
        rand1 = np.random.randint(0, n)
        rand2 = np.random.randint(0, n)

        new_order = current_order.copy()
        val = new_order[rand1]

        if rand1 < rand2:
            new_order[rand1:rand2] = new_order[rand1 + 1:rand2 + 1]
        elif rand1 > rand2:
            new_order[rand2 + 1:rand1 + 1] = new_order[rand2:rand1]

        new_order[rand2] = val

        new_cmax = _get_cmax_numba(tasks, new_order, n)

        delta = new_cmax - current_cmax

        if delta < 0 or np.random.random() < np.exp(-delta / temp):
            current_order = new_order
            current_cmax = new_cmax

            if current_cmax < best_cmax:
                best_cmax = current_cmax
                best_order = current_order.copy()

        temp *= temp_mod
        history[i] = current_cmax
        temp_history[i] = temp

    return best_order, history, temp_history


def simulated(tasks, initial_order=None):
    if len(tasks) == 0:
        return [], [], []

    tasks_np = np.asarray(tasks, dtype=np.int64)
    n = tasks_np.shape[0]

    if initial_order is None:
        initial_order_np = np.arange(n, dtype=np.int64)
    else:
        initial_order_np = np.asarray(initial_order, dtype=np.int64)

    best_order, history, temp_history = _sa_numba_core(tasks_np, initial_order_np)
    return best_order.tolist(), history.tolist(), temp_history.tolist()


if __name__ == "__main__":
    total_sa_time = 0.0
    total_qneh_time = 0.0

    for input_file in DATA_FILES:
        tasksInput = get_tasks(input_file)
        n = len(tasksInput)

        stem = Path(input_file).stem
        comparison_path = f"comparison_{stem}.csv"
        temp_path = f"temperature_{stem}.csv"

        print("=" * 20)
        print("Calculating data for " + input_file)

        # Run QNEH
        start = perf_counter()
        qneh_order = qneh(tasksInput)
        qneh_elapsed = perf_counter() - start
        total_qneh_time += qneh_elapsed
        qneh_cmax = get_cmax(tasksInput, qneh_order)

        print(f"QNEH order: {qneh_order}")
        print(f"QNEH cmax: {qneh_cmax}")
        print(f"QNEH time: {qneh_elapsed:.6f} s")

        # Run SA
        start = perf_counter()
        sa_order, sa_history, sa_temp_history = simulated(tasksInput, list(range(n)))
        sa_elapsed = perf_counter() - start
        total_sa_time += sa_elapsed
        sa_cmax = get_cmax(tasksInput, sa_order)

        print(f"SA order: {sa_order}")
        print(f"SA cmax: {sa_cmax}")
        print(f"SA time: {sa_elapsed:.6f} s")

        # Save comparison CSV
        with open(comparison_path, "w", newline="", encoding="utf-8") as comp_file:
            comp_writer = csv.writer(comp_file)
            comp_writer.writerow(["iteration", "sa_cmax", "qneh_cmax"])
            
            # Use QNEH cmax as constant for all iterations
            for i, sa_cmax_val in enumerate(sa_history):
                if i % 200 == 0:
                    comp_writer.writerow([i, sa_cmax_val, qneh_cmax])

        print(f"Comparison CSV saved to: {comparison_path}")

        # For data80, save temperature over time
        if stem == "data80":
            with open(temp_path, "w", newline="", encoding="utf-8") as temp_file:
                temp_writer = csv.writer(temp_file)
                temp_writer.writerow(["iteration", "temperature", "cmax"])
                
                for i, (temp, cmax) in enumerate(zip(sa_temp_history, sa_history)):
                    if i % 200 == 0:
                        temp_writer.writerow([i, temp, cmax])
            
            print(f"Temperature CSV saved to: {temp_path}")

    print("=" * 20)
    print(f"Total QNEH time: {total_qneh_time:.6f} s")
    print(f"Total SA time: {total_sa_time:.6f} s")
