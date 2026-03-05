import numpy as np
import heapq
import re
from collections import defaultdict, deque
import itertools
import csv
from enum import Enum, auto

# --- 常量 ---
MAX_INSTANCES = 250
MAX_RETRIES = 30
BASE_RETRY_DELAY = 10
# [OPTIMIZATION] Floating point tolerance for resource checks
EPSILON = 1e-5


class TaskStatus(Enum):
    PENDING = auto()
    SCHEDULING = auto()
    RUNNING = auto()
    COMPLETED = auto()
    FAILED = auto()


class Task:
    def __init__(self, task_id, task_name, job_name, instances, start_time, end_time, plan_cpu, plan_mem):
        self.task_id, self.task_name, self.job_name = task_id, task_name, job_name
        self.total_instances = min(instances, MAX_INSTANCES)
        self.start_time, self.end_time = start_time, end_time
        self.duration = max(1.0, self.end_time - self.start_time)
        self.plan_cpu = plan_cpu / 100.0 if plan_cpu > 0 else 0.0
        self.plan_mem = plan_mem * 2.56 if plan_mem > 0 else 0.0
        self.dependencies, self.dependents = [], []
        self.task_number = self._extract_task_number()
        self.status = TaskStatus.PENDING
        self.pending_instances = self.total_instances
        self.scheduled_instances, self.running_instances, self.completed_instances = 0, 0, 0
        self.retry_count = 0
        self.rank_u = 0.0
        self.earliest_start_time = self.start_time

    def _extract_task_number(self):
        match = re.match(r'^[A-Za-z]+(\d+)', self.task_name)
        if match: return int(match.group(1))
        return abs(hash(self.task_name)) % (10 ** 8)

    def is_ready(self, completed_tasks):
        return all(dep_id in completed_tasks for dep_id in self.dependencies)


class Job:
    def __init__(self, job_name):
        self.job_name = job_name
        self.tasks = {}
        self.completed_tasks = set()

    def add_task(self, task):
        self.tasks[task.task_id] = task

    def build_dependencies(self):
        task_map = {t.task_number: t.task_id for t in self.tasks.values() if t.task_number is not None}
        for task in self.tasks.values():
            for num_str in re.findall(r'_(\d+)', task.task_name):
                dep_num = int(num_str)
                if dep_num in task_map:
                    dep_id = task_map[dep_num]
                    if dep_id not in task.dependencies: task.dependencies.append(dep_id)
                    if task.task_id not in self.tasks[dep_id].dependents: self.tasks[dep_id].dependents.append(
                        task.task_id)


class RichDAGSchedulingEnv:
    def __init__(self, csv_file_path, vm_configs, reward_config=None, env_config=None):
        self.csv_file_path = csv_file_path
        self.vm_configs = vm_configs
        if reward_config is None:
            self.reward_config = {
                'alpha_time': 1e-4,
                'w_eft': 2.0,
                'fail_penalty': -10.0
            }
        else:
            self.reward_config = reward_config

        self.env_config = env_config if env_config is not None else {}

        self.event_counter = itertools.count()

        # [OPTIMIZATION] Safe Static Graph Cache
        self.job_graph_cache = {}

        # [OPTIMIZATION] Vectorized State Arrays placeholders
        self.task_features_array = None
        self.vm_features_array = None
        self.global_edge_index = None
        self.batch_mask = None
        self.arrival_times_array = None  # To quickly check arrival

        self.reset()

    def _set_task_status(self, task, new_status):
        if new_status == TaskStatus.FAILED:
            if task.status != TaskStatus.FAILED:
                task.status = new_status
                self._update_task_vector_status(task.task_id, new_status)
            return

        valid_transitions = {
            TaskStatus.PENDING: [TaskStatus.SCHEDULING, TaskStatus.FAILED],
            TaskStatus.SCHEDULING: [TaskStatus.RUNNING, TaskStatus.FAILED, TaskStatus.SCHEDULING],
            TaskStatus.RUNNING: [TaskStatus.COMPLETED],
            TaskStatus.COMPLETED: [],
            TaskStatus.FAILED: [],
        }

        current_status = task.status
        if new_status in valid_transitions.get(current_status, []):
            task.status = new_status
            self._update_task_vector_status(task.task_id, new_status)
        else:
            print(
                f"Warning: illegal task state transition attempted！Task ID: {task.task_id}, From {current_status.name} to {new_status.name}")

    def _update_task_vector_status(self, task_id, status):
        # Task Feature Indices:
        # 0: Is_Task(1), 1: Is_VM(0), 2: CPU, 3: RAM, 4: Duration, 5: Rank, 6: Progress
        # 7: Pending, 8: Scheduling, 9: Running, 10: Completed, 11: Failed
        if self.task_features_array is not None:
            self.task_features_array[task_id, 7:] = 0.0
            status_idx = 7 + (status.value - 1)
            self.task_features_array[task_id, status_idx] = 1.0

            # Update Status portion of the mask
            # 0 for Completed/Failed, 1 for others
            # NOTE: Arrival check is done dynamically in _build_active_global_graph
            if status in [TaskStatus.COMPLETED, TaskStatus.FAILED]:
                self.batch_mask[task_id] = 0.0
            else:
                self.batch_mask[task_id] = 1.0

    def _update_task_vector_progress(self, task):
        if self.task_features_array is not None:
            progress = task.scheduled_instances / task.total_instances if task.total_instances > 0 else 0
            self.task_features_array[task.task_id, 6] = progress

    def _update_vm_vector(self, vm_id):
        # VM Feature Indices:
        # 0: Is_Task(0), 1: Is_VM(1), 2: CPU_Cap, 3: RAM_Cap
        # 4: CPU_Load, 5: RAM_Load, 6: Speed, 7-11: Padding(0)
        if self.vm_features_array is not None:
            vm = self.vms[vm_id]
            cpu_load = (vm['cpu'] - vm['available_cpu']) / vm['cpu'] if vm['cpu'] > 0 else 0
            ram_load = (vm['ram'] - vm['available_ram']) / vm['ram'] if vm['ram'] > 0 else 0
            self.vm_features_array[vm_id, 4] = cpu_load
            self.vm_features_array[vm_id, 5] = ram_load

    def _parse_jobs(self):
        jobs = defaultdict(Job)
        self.tasks = {}
        task_id_counter = 0
        with open(self.csv_file_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row in reader:
                try:
                    task_name, instances_str, job_name, _, _, start_time_str, end_time_str, plan_cpu_str, plan_mem_str = row[
                                                                                                                         :9]
                    if task_name.startswith('task_') or not instances_str.strip(): continue
                    instances = int(instances_str.strip())
                    instances = min(instances, MAX_INSTANCES)
                    plan_cpu = float(plan_cpu_str) if plan_cpu_str and plan_cpu_str.strip() not in ['-1',
                                                                                                    '101'] else 0.0
                    plan_mem = float(plan_mem_str) if plan_mem_str and plan_mem_str.strip() not in ['-1',
                                                                                                    '101'] else 0.0
                    task = Task(task_id_counter, task_name, job_name, instances, float(start_time_str),
                                float(end_time_str), plan_cpu, plan_mem)
                    if job_name not in jobs: jobs[job_name] = Job(job_name)
                    jobs[job_name].add_task(task)
                    self.tasks[task_id_counter] = task
                    task_id_counter += 1
                except (ValueError, IndexError):
                    continue
        for job in jobs.values(): job.build_dependencies()
        return jobs

    def _detect_and_raise_on_cycle(self):
        for job_name, job in self.jobs.items():
            in_degree = {task_id: 0 for task_id in job.tasks}
            for task in job.tasks.values():
                for dependent_id in self.tasks[task.task_id].dependents:
                    in_degree[dependent_id] += 1

            queue = deque([task_id for task_id, degree in in_degree.items() if degree == 0])

            processed_tasks_count = 0
            while queue:
                task_id = queue.popleft()
                processed_tasks_count += 1
                for dependent_id in self.tasks[task_id].dependents:
                    in_degree[dependent_id] -= 1
                    if in_degree[dependent_id] == 0:
                        queue.append(dependent_id)

            if processed_tasks_count < len(job.tasks):
                raise ValueError(
                    f"In Job '{job_name}', circular dependency detected, simulation cannot continue。"
                )

    def _init_vms(self):
        return [{'id': i, **config, 'available_cpu': config['cpu'], 'available_ram': config['ram']} for i, config in
                enumerate(self.vm_configs)]

    def _init_event_queue(self):
        queue = []
        for task in self.tasks.values():
            count = next(self.event_counter)
            heapq.heappush(queue, (task.start_time, count, 'TASK_SCHEDULE_ATTEMPT', {'task_id': task.task_id}))
        return queue

    def _init_global_graph_structure(self):
        # [OPTIMIZATION] Pre-build fixed topology and feature arrays
        num_tasks = len(self.tasks)
        num_vms = len(self.vms)
        feature_dim = 12

        # 1. Feature Arrays
        self.task_features_array = np.zeros((num_tasks, feature_dim), dtype=np.float32)
        self.vm_features_array = np.zeros((num_vms, feature_dim), dtype=np.float32)
        self.batch_mask = np.zeros(num_tasks + num_vms, dtype=np.float32)
        self.arrival_times_array = np.zeros(num_tasks, dtype=np.float32)

        # Initialize Task Static Features
        for t_id, task in self.tasks.items():
            self.task_features_array[t_id, 0] = 1.0  # Is_Task
            self.task_features_array[t_id, 2] = task.plan_cpu / self.max_vm_cpu if self.max_vm_cpu > 0 else 0
            self.task_features_array[t_id, 3] = task.plan_mem / self.max_vm_ram if self.max_vm_ram > 0 else 0
            self.task_features_array[
                t_id, 4] = task.duration / self.max_task_duration if self.max_task_duration > 0 else 0
            self.task_features_array[t_id, 5] = task.rank_u / self.max_rank_u if self.max_rank_u > 0 else 0
            self.task_features_array[t_id, 7] = 1.0  # Status: Pending
            self.arrival_times_array[t_id] = task.start_time

            # Initialize batch_mask for tasks as 1 (Active)
            # Arrival check will filter this later
            self.batch_mask[t_id] = 1.0

        # Initialize VM Static Features
        for i, vm in enumerate(self.vms):
            self.vm_features_array[i, 1] = 1.0  # Is_VM
            self.vm_features_array[i, 2] = vm['cpu'] / self.max_vm_cpu if self.max_vm_cpu > 0 else 0
            self.vm_features_array[i, 3] = vm['ram'] / self.max_vm_ram if self.max_vm_ram > 0 else 0
            self.vm_features_array[i, 6] = vm.get('speed_coeff',
                                                  1.0) / self.max_vm_speed if self.max_vm_speed > 0 else 0

            # VMs are always available (Mask = 1)
            # Their global index starts at num_tasks
            self.batch_mask[num_tasks + i] = 1.0

        # 2. Edge Index (Fixed Topology)
        edge_list = []
        for t_id, task in self.tasks.items():
            for dep_id in task.dependencies:
                edge_list.append([dep_id, t_id])

        if edge_list:
            self.global_edge_index = np.array(edge_list, dtype=np.int64).T
        else:
            self.global_edge_index = np.empty((2, 0), dtype=np.int64)

    def reset(self):
        self.event_counter = itertools.count()
        self.jobs = self._parse_jobs()
        self._detect_and_raise_on_cycle()
        self.vms = self._init_vms()
        self.total_tasks = len(self.tasks)
        self.event_queue = self._init_event_queue()
        self.current_time = self.event_queue[0][0] if self.event_queue else 0.0
        self.completed_tasks, self.failed_tasks = set(), set()
        self.task_to_schedule, self.instance_to_schedule_count = None, 0
        self.running_instances_map = defaultdict(list)
        self.task_completion_times = {}
        self.total_retries = 0
        self._calculate_all_ranks()

        self.job_graph_cache = {}

        if self.tasks:
            self.max_task_duration = max((t.duration for t in self.tasks.values()), default=1.0)
            self.max_rank_u = max((t.rank_u for t in self.tasks.values()), default=1.0)
            min_vm_speed = min((vm.get('speed_coeff', 1.0) for vm in self.vm_configs if vm.get('speed_coeff', 1.0) > 0),
                               default=1.0)
            self.max_possible_duration = self.max_task_duration / min_vm_speed if min_vm_speed > 0 else self.max_task_duration
        else:
            self.max_task_duration, self.max_rank_u, self.max_possible_duration = 1.0, 1.0, 1.0

        self.max_vm_cpu = max((vm['cpu'] for vm in self.vm_configs), default=1.0)
        self.max_vm_ram = max((vm['ram'] for vm in self.vm_configs), default=1.0)
        self.max_vm_speed = max((vm.get('speed_coeff', 1.0) for vm in self.vm_configs), default=1.0)
        self.total_cluster_cpu = sum(c['cpu'] for c in self.vm_configs)
        self.total_cluster_ram = sum(c['ram'] for c in self.vm_configs)

        self._init_global_graph_structure()

        self._process_events_until_action_required()
        return self._get_state()

    def _get_vm_available_time(self, vm_id):
        latest_finish_time = self.current_time
        for event in self.event_queue:
            time, _, event_type, data = event
            if event_type == 'INSTANCE_COMPLETE' and data.get('vm_id') == vm_id:
                latest_finish_time = max(latest_finish_time, time)
        return latest_finish_time

    def _estimate_eft_for_reward(self, task, vm_id):
        vm = self.vms[vm_id]
        if vm['available_cpu'] < task.plan_cpu or vm['available_ram'] < task.plan_mem:
            return float('inf')

        vm_available_time = self._get_vm_available_time(vm_id)
        speed_coefficient = vm.get('speed_coeff', 1.0)
        actual_duration = task.duration / speed_coefficient
        start_time = max(task.earliest_start_time, vm_available_time)

        return start_time + actual_duration

    def get_valid_action_mask(self):
        if not self.task_to_schedule:
            return np.ones(len(self.vms))

        task = self.task_to_schedule
        mask = np.zeros(len(self.vms), dtype=np.float32)
        for i, vm in enumerate(self.vms):
            if (vm['available_cpu'] >= task.plan_cpu - EPSILON) and \
                    (vm['available_ram'] >= task.plan_mem - EPSILON):
                mask[i] = 1.0
        return mask

    def _get_state(self):
        # [OPTIMIZATION] "Hollow out" this function.
        # We determined that no agent uses the expensive vector state.
        # Returning a dummy vector saves significant CPU time.
        return np.zeros(1, dtype=np.float32)

    def _is_done(self):
        return len(self.completed_tasks) + len(self.failed_tasks) == self.total_tasks

    def _process_events_until_action_required(self):
        while self.event_queue and not self.action_required:
            time, _, event_type, data = heapq.heappop(self.event_queue)
            self.current_time = max(self.current_time, time)
            task_id = data['task_id']
            task = self.tasks.get(task_id)

            if not task: continue

            if event_type == 'INSTANCE_COMPLETE':
                if task.status == TaskStatus.FAILED: continue
                vm_id = data['vm_id']
                vm = self.vms[vm_id]
                vm['available_cpu'] = min(vm['cpu'], vm['available_cpu'] + task.plan_cpu)
                vm['available_ram'] = min(vm['ram'], vm['available_ram'] + task.plan_mem)
                self._update_vm_vector(vm_id)

                task.running_instances -= 1
                task.completed_instances += 1
                if vm_id in self.running_instances_map[task_id]: self.running_instances_map[task_id].remove(vm_id)

                self._update_task_vector_progress(task)

                if task.completed_instances == task.total_instances:
                    self._set_task_status(task, TaskStatus.COMPLETED)
                    self.completed_tasks.add(task_id)
                    self.task_completion_times[task_id] = self.current_time
                    if task.job_name in self.jobs: self.jobs[task.job_name].completed_tasks.add(task.task_id)
                    for dep_task_id in task.dependents:
                        self.tasks[dep_task_id].earliest_start_time = max(self.tasks[dep_task_id].earliest_start_time,
                                                                          self.current_time)
                        heapq.heappush(self.event_queue, (
                            self.current_time, next(self.event_counter), 'TASK_SCHEDULE_ATTEMPT',
                            {'task_id': dep_task_id}))

            elif event_type == 'TASK_SCHEDULE_ATTEMPT':
                if task.status not in [TaskStatus.PENDING, TaskStatus.SCHEDULING]:
                    continue

                if not task.is_ready(self.completed_tasks):
                    if any(dep_id in self.failed_tasks for dep_id in task.dependencies):
                        self._fail_task_and_dependents(task)
                    else:
                        uncompleted_deps = [dep for dep in task.dependencies if dep not in self.completed_tasks]
                        for dep_id in uncompleted_deps:
                            dep_task = self.tasks[dep_id]
                        reschedule_time = self.current_time + 1
                        heapq.heappush(self.event_queue, (
                            reschedule_time, next(self.event_counter), 'TASK_SCHEDULE_ATTEMPT',
                            {'task_id': task.task_id}))
                    continue

                valid_vms_exist = False
                for vm in self.vms:
                    if (vm['available_cpu'] >= task.plan_cpu - EPSILON) and \
                            (vm['available_ram'] >= task.plan_mem - EPSILON):
                        valid_vms_exist = True
                        break

                if not valid_vms_exist:
                    max_cpu = max(v['cpu'] for v in self.vm_configs)
                    max_ram = max(v['ram'] for v in self.vm_configs)

                    if task.plan_cpu > max_cpu + EPSILON or task.plan_mem > max_ram + EPSILON:
                        print(
                            f"FATAL: Task {task.task_name} too large (CPU:{task.plan_cpu}, RAM:{task.plan_mem}). Max VM: (CPU:{max_cpu}, RAM:{max_ram}). Failing.")
                        self._fail_task_and_dependents(task)
                        continue

                    heapq.heappush(self.event_queue, (
                        self.current_time + 1.0, next(self.event_counter), 'TASK_SCHEDULE_ATTEMPT',
                        {'task_id': task.task_id}))
                    continue

                self._set_task_status(task, TaskStatus.SCHEDULING)
                self.task_to_schedule = task
                self.instance_to_schedule_count = task.pending_instances

    def process_events(self):
        info = {"msg": "Processed internal events.", "schedule_success": True}
        if not self.action_required: self._process_events_until_action_required()
        return self._get_state(), 0, self._is_done(), info

    def _fail_task_and_dependents(self, task):
        q = deque([task.task_id])
        visited = {task.task_id}
        while q:
            t_id = q.popleft()
            current_task = self.tasks.get(t_id)
            if not current_task or current_task.status in [TaskStatus.COMPLETED, TaskStatus.FAILED]: continue
            self._set_task_status(current_task, TaskStatus.FAILED)
            self.failed_tasks.add(t_id)
            if t_id in self.running_instances_map:
                for vm_id in self.running_instances_map[t_id]:
                    vm = self.vms[vm_id]
                    vm['available_cpu'] = min(vm['cpu'], vm['available_cpu'] + current_task.plan_cpu)
                    vm['available_ram'] = min(vm['ram'], vm['available_ram'] + current_task.plan_mem)
                    self._update_vm_vector(vm_id)

                    current_task.running_instances -= 1
                del self.running_instances_map[t_id]
            self._update_task_vector_progress(current_task)

            for dep_id in current_task.dependents:
                if dep_id not in visited: q.append(dep_id); visited.add(dep_id)

    def _calculate_weighted_imbalance(self):
        weighted_cpu_loads = []
        weighted_ram_loads = []
        for vm in self.vms:
            speed_coeff = vm.get('speed_coeff', 1.0)
            cpu_load_rate = (vm['cpu'] - vm['available_cpu']) / vm['cpu'] if vm['cpu'] > 0 else 0
            ram_load_rate = (vm['ram'] - vm['available_ram']) / vm['ram'] if vm['ram'] > 0 else 0
            weighted_cpu_loads.append(speed_coeff * cpu_load_rate)
            weighted_ram_loads.append(speed_coeff * ram_load_rate)
        return np.var(weighted_cpu_loads), np.var(weighted_ram_loads)

    def step(self, action):
        if not self.action_required: return self._get_state(), 0, self._is_done(), {"msg": "No action was required.",
                                                                                    "schedule_success": True}

        task, vm_id, vm = self.task_to_schedule, action, self.vms[action]
        info = {}

        if (vm['available_cpu'] >= task.plan_cpu - EPSILON) and (vm['available_ram'] >= task.plan_mem - EPSILON):
            info['schedule_success'] = True

            reward = 0.0
            speed_coefficient = vm.get('speed_coeff', 1.0)
            actual_duration = task.duration / speed_coefficient
            alpha_time = self.reward_config.get('alpha_time', 1e-4)
            time_penalty = -alpha_time * actual_duration
            reward += time_penalty

            possible_efts = [self._estimate_eft_for_reward(task, i) for i, _ in enumerate(self.vms)]
            chosen_eft = self._estimate_eft_for_reward(task, vm_id)
            finite_efts = [eft for eft in possible_efts if eft != float('inf')]
            if finite_efts:
                best_possible_eft = min(finite_efts)
                eft_bonus = (best_possible_eft / chosen_eft) if chosen_eft > 0 else 0
                w_eft = self.reward_config.get('w_eft', 2.0)
                reward += w_eft * eft_bonus

            if self.reward_config.get('use_rank_bonus', False):
                if self.max_rank_u > 0:
                    rank_bonus = (task.rank_u / self.max_rank_u) * 1.0
                    reward += rank_bonus

            vm['available_cpu'] -= task.plan_cpu
            vm['available_ram'] -= task.plan_mem
            self._update_vm_vector(vm_id)

            task.pending_instances -= 1
            task.scheduled_instances += 1
            task.running_instances += 1
            self._update_task_vector_progress(task)

            self.running_instances_map[task.task_id].append(vm_id)

            completion_time = self.current_time + actual_duration
            heapq.heappush(self.event_queue, (
                completion_time, next(self.event_counter), 'INSTANCE_COMPLETE',
                {'task_id': task.task_id, 'vm_id': vm_id}))
            info['msg'] = f"Time {self.current_time:.1f}: Instance of {task.task_name} scheduled on VM {vm_id}"
        else:
            info['schedule_success'] = False
            reward = self.reward_config.get('fail_penalty', -10.0)
            info[
                'msg'] = f"Time {self.current_time:.1f}: Failed to schedule instance of {task.task_name} on VM {vm_id}: Insufficient resources."

        self.instance_to_schedule_count -= 1

        if self.instance_to_schedule_count > 0:
            valid_vms_exist = False
            for vm in self.vms:
                if (vm['available_cpu'] >= task.plan_cpu - EPSILON) and \
                        (vm['available_ram'] >= task.plan_mem - EPSILON):
                    valid_vms_exist = True
                    break
            if not valid_vms_exist:
                self.instance_to_schedule_count = 0

        if self.instance_to_schedule_count == 0:
            if task.pending_instances > 0:
                task.retry_count += 1
                self.total_retries += 1
                if task.retry_count >= MAX_RETRIES:
                    self._fail_task_and_dependents(task)
                    info['msg'] += ". Max retries reached. Task failed."
                else:
                    retry_delay = BASE_RETRY_DELAY * (2 ** (task.retry_count - 1))
                    heapq.heappush(self.event_queue, (
                        self.current_time + retry_delay, next(self.event_counter), 'TASK_SCHEDULE_ATTEMPT',
                        {'task_id': task.task_id}))
                    info['msg'] += f". Will retry in {retry_delay:.1f}s."
            else:
                self._set_task_status(task, TaskStatus.RUNNING)
            self.task_to_schedule = None

        self._process_events_until_action_required()
        return self._get_state(), reward, self._is_done(), info

    @property
    def action_required(self):
        return self.task_to_schedule is not None and self.instance_to_schedule_count > 0 and not self._is_done()

    def _calculate_all_ranks(self):
        for job in self.jobs.values():
            memo = {}
            for task_id in job.tasks: self._get_rank(task_id, memo)

    def _get_rank(self, task_id, memo):
        if task_id in memo: return memo[task_id]
        task = self.tasks[task_id]
        if not task.dependents:
            rank = task.duration
        else:
            rank = task.duration + max(self._get_rank(succ_id, memo) for succ_id in task.dependents)
        memo[task_id], task.rank_u = rank, rank
        return rank

    def _get_graph_state(self):
        if not self.action_required: return None
        task_to_schedule = self.task_to_schedule
        job_name = task_to_schedule.job_name

        if job_name in self.job_graph_cache:
            static_hypergraph_data = self.job_graph_cache[job_name]
        else:
            job = self.jobs[job_name]
            static_hypergraph_data = self._build_static_hypergraph_for_job(job)
            self.job_graph_cache[job_name] = static_hypergraph_data

        # [OPTIMIZATION] Use vectorized construction
        active_global_graph_data = self._build_active_global_graph()
        local_bipartite_graph_data = self._build_local_bipartite_graph(task_to_schedule)
        return {
            "static_hypergraph": static_hypergraph_data,
            "active_global_graph": active_global_graph_data,
            "local_bipartite_graph": local_bipartite_graph_data,
        }

    def _build_static_hypergraph_for_job(self, job):
        job_tasks = sorted(list(job.tasks.values()), key=lambda t: t.task_id)
        task_id_to_local_idx = {task.task_id: i for i, task in enumerate(job_tasks)}
        node_features = []
        for task in job_tasks:
            features = [
                task.plan_cpu / self.max_vm_cpu if self.max_vm_cpu > 0 else 0,
                task.plan_mem / self.max_vm_ram if self.max_vm_ram > 0 else 0,
                task.duration / self.max_task_duration if self.max_task_duration > 0 else 0,
                task.rank_u / self.max_rank_u if self.max_rank_u > 0 else 0,
            ]
            node_features.append(features)
        hyperedge_index, hyperedge_counter = [], 0
        for task_idx in range(len(job_tasks)): hyperedge_index.append([task_idx, hyperedge_counter])
        hyperedge_counter += 1
        for i, task in enumerate(job_tasks):
            if task.dependencies:
                current_hyperedge_nodes = [i] + [task_id_to_local_idx[dep_id] for dep_id in task.dependencies if
                                                 dep_id in task_id_to_local_idx]
                for node_idx in current_hyperedge_nodes: hyperedge_index.append([node_idx, hyperedge_counter])
                hyperedge_counter += 1
        return {
            "node_features": np.array(node_features, dtype=np.float32),
            "hyperedge_index": np.array(hyperedge_index, dtype=np.int64).T if hyperedge_index else np.empty((2, 0),
                                                                                                            dtype=np.int64),
            "num_nodes": len(job_tasks), "task_id_map": task_id_to_local_idx
        }

    def _build_active_global_graph(self):
        # [OPTIMIZATION] Zero-copy graph construction
        combined_features = np.concatenate([self.task_features_array, self.vm_features_array], axis=0)

        # [CRITICAL FIX] Data Leakage Prevention
        # Calculate 'arrival_mask': 1 if arrival_time <= current_time, else 0
        # Using vectorized comparison for speed
        arrival_mask = (self.arrival_times_array <= self.current_time).astype(np.float32)

        # Also apply 'status_mask': Completed/Failed tasks are effectively removed from attention
        # self.batch_mask currently holds status info (1 for Active, 0 for Done/Failed)
        # We combine them: A task is visible ONLY IF (Arrived AND Active)
        # VMs (indices >= num_tasks) are always 1

        num_tasks = len(self.tasks)

        # Create the final mask
        final_mask = np.copy(self.batch_mask)

        # Apply arrival check only to task portion of the mask
        final_mask[:num_tasks] *= arrival_mask

        task_id_map = {i: i for i in range(len(self.tasks))}

        return {
            "node_features": combined_features,
            "edge_index": self.global_edge_index,
            "batch_mask": final_mask,  # [NEW] Strictly filtered mask
            "num_nodes": len(combined_features),
            "num_tasks": len(self.tasks),
            "num_vms": len(self.vms),
            "task_id_map": task_id_map
        }

    def _build_local_bipartite_graph(self, task_to_schedule):
        num_vms, task_node_idx, vm_node_start_idx = len(self.vms), 0, 1
        node_features, task_status_vector = [], np.zeros(len(TaskStatus), dtype=np.float32)
        task_status_vector[task_to_schedule.status.value - 1] = 1.0
        task_base_features = [1, 0, task_to_schedule.plan_cpu / self.max_vm_cpu if self.max_vm_cpu > 0 else 0,
                              task_to_schedule.plan_mem / self.max_vm_ram if self.max_vm_ram > 0 else 0,
                              task_to_schedule.duration / self.max_task_duration if self.max_task_duration > 0 else 0,
                              task_to_schedule.rank_u / self.max_rank_u if self.max_rank_u > 0 else 0,
                              task_to_schedule.scheduled_instances / task_to_schedule.total_instances if task_to_schedule.total_instances > 0 else 0] + task_status_vector.tolist()

        vm_base_features_list = []
        all_efts = []
        for i, vm in enumerate(self.vms):
            eft = self._estimate_eft_for_reward(task_to_schedule, i)
            all_efts.append(eft)

        finite_efts = [e for e in all_efts if e != float('inf')]
        min_eft = min(finite_efts) if finite_efts else self.current_time
        max_eft = max(finite_efts) if finite_efts else self.current_time + self.max_possible_duration

        for i, vm in enumerate(self.vms):
            speed_feature = vm.get('speed_coeff', 1.0) / self.max_vm_speed if self.max_vm_speed > 0 else 0
            vm_features = [0, 1, vm['cpu'] / self.max_vm_cpu if self.max_vm_cpu > 0 else 0,
                           vm['ram'] / self.max_vm_ram if self.max_vm_ram > 0 else 0,
                           (vm['cpu'] - vm['available_cpu']) / vm['cpu'] if vm['cpu'] > 0 else 0,
                           (vm['ram'] - vm['available_ram']) / vm['ram'] if vm['ram'] > 0 else 0,
                           speed_feature]

            current_eft = all_efts[i]
            if current_eft == float('inf'):
                normalized_time_cost = 1.0
            elif max_eft > min_eft:
                normalized_time_cost = (current_eft - min_eft) / (max_eft - min_eft)
            else:
                normalized_time_cost = 0.0
            vm_features.append(normalized_time_cost)

            if self.env_config.get('enhanced_state', False):
                estimated_run_time = task_to_schedule.duration / vm.get('speed_coeff', 1.0)
                norm_run_time = estimated_run_time / self.max_task_duration
                vm_features.append(norm_run_time)

            vm_base_features_list.append(vm_features)

        task_feature_len = len(task_base_features)
        vm_feature_len = len(vm_base_features_list[0]) if vm_base_features_list else 0
        final_feature_len = max(task_feature_len, vm_feature_len)
        task_base_features.extend([0.0] * (final_feature_len - len(task_base_features)))
        node_features.append(task_base_features)
        for features in vm_base_features_list:
            features.extend([0.0] * (final_feature_len - len(features)))
            node_features.append(features)

        edge_index = []
        for i in range(num_vms):
            vm_node_idx = vm_node_start_idx + i
            edge_index.append([task_node_idx, vm_node_idx])
            edge_index.append([vm_node_idx, task_node_idx])

        return {
            "node_features": np.array(node_features, dtype=np.float32),
            "edge_index": np.array(edge_index, dtype=np.int64).T, "num_nodes": 1 + num_vms,
            "task_node_idx": task_node_idx
        }