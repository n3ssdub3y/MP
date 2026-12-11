# File where the rewards are defined
import numpy as np
from collections import deque

energy_history = deque(maxlen=10000)

def update_energy_history(value: float):
    """
    Update the global energy history deque with a new value.

    Args:
        value (float): The new energy value to add.
    """
    energy_history.append(value)

def normalize_energy(value: float):
    """
    Normalize the energy value based on the energy history, clipping outliers.

    Args:
        value (float): The energy value to normalize.

    Returns:
        float: The normalized energy value.
    """
    if len(energy_history) < 2:  # Avoid division by zero with too few samples
        return 0.0  # Default normalized value when history is insufficient

    # Convert history to a numpy array for processing
    history_array = np.array(energy_history)

    # Clip outliers (e.g., values beyond 1.5 times the interquartile range)
    q1 = np.percentile(history_array, 25)
    q3 = np.percentile(history_array, 75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    # Apply clipping
    clipped_history = np.clip(history_array, lower_bound, upper_bound)

    # Calculate mean and std from clipped values
    mean = np.mean(clipped_history)
    std = np.std(clipped_history)
    return (value - mean) / (std if std > 0 else 1)  # Prevent division by zero


def default_ls_reward(params: dict) -> float:
    """
    Calculates a reward value based on normalized load shifting.

    Args:
        params (dict): Dictionary containing parameters:
            norm_load_left (float): Normalized load left.
            out_of_time (bool): Indicator (alarm) whether the agent is in the last hour of the day.
            penalty (float): Penalty value.

    Returns:
        float: Reward value.
    """
    # Energy part of the reward
    total_energy = params['bat_total_energy_with_battery_KWh']
    update_energy_history(total_energy)  # Update the energy history deque
    norm_total_energy = normalize_energy(total_energy)  # Normalize using the deque
    norm_ci = params['norm_CI']
    
    footprint_reward = -1.0 * (norm_ci * norm_total_energy / 0.50)  # Mean and std reward. Negate to maximize reward and minimize energy consumption
    
    # Overdue Tasks Penalty (scaled)
    overdue_penalty_scale = 0.3  # Adjust this scaling factor as needed
    overdue_penalty_bias = 0.3
    # tasks_overdue_penalty = -overdue_penalty_scale * np.log(params['ls_overdue_penalty'] + 1) # +1 to avoid log(0) and be always negative
    tasks_overdue_penalty = -overdue_penalty_scale * np.sqrt(params['ls_overdue_penalty']) + overdue_penalty_bias # To have a +1 if the number of overdue tasks is 0, and a negative value otherwise
    # Oldest Task Age Penalty
    age_penalty_scale = 0.1  # Adjust this scaling factor as needed
    tasks_age_penalty = -age_penalty_scale * params['ls_oldest_task_age']  # Assume normalized between 0 and 1

    # Total Reward
    total_reward = footprint_reward + tasks_overdue_penalty + tasks_age_penalty
    clipped_reward = np.clip(total_reward, -10, 10)

    return clipped_reward


def default_dc_reward(params: dict) -> float:
    """
    Calculates a reward value based on the data center's total ITE Load and CT Cooling load.

    Args:
        params (dict): Dictionary containing parameters:
            data_center_total_ITE_Load (float): Total ITE Load of the data center.
            CT_Cooling_load (float): CT Cooling load of the data center.
            energy_lb (float): Lower bound of the energy.
            energy_ub (float): Upper bound of the energy.

    Returns:
        float: Reward value.
    """
    # Energy part of the reward
    total_energy = params['bat_total_energy_with_battery_KWh']
    norm_total_energy = normalize_energy(total_energy)  # Normalize using the deque
    norm_ci = params['norm_CI']
    
    footprint_reward = -1.0 * (norm_ci * norm_total_energy / 0.50)  # Mean and std reward. Negate to maximize reward and minimize energy consumption
    
    return footprint_reward


def default_bat_reward(params: dict) -> float:
    """
    Calculates a reward value based on the battery usage.

    Args:
        params (dict): Dictionary containing parameters:
            total_energy_with_battery (float): Total energy with battery.
            norm_CI (float): Normalized Carbon Intensity.
            dcload_min (float): Minimum DC load.
            dcload_max (float): Maximum DC load.

    Returns:
        float: Reward value.
    """
    # Energy part of the reward
    total_energy = params['bat_total_energy_with_battery_KWh']
    norm_total_energy = normalize_energy(total_energy)  # Normalize using the deque
    norm_ci = params['norm_CI']
    
    footprint_reward = -1.0 * (norm_ci * norm_total_energy / 0.50)  # Mean and std reward. Negate to maximize reward and minimize energy consumption
    
    return footprint_reward


def custom_agent_reward(params: dict) -> float:
    """
    A template for creating a custom agent reward function.

    Args:
        params (dict): Dictionary containing custom parameters for reward calculation.

    Returns:
        float: Custom reward value. Currently returns 0.0 as a placeholder.
    """
    # read reward input parameters from dict object
    # custom reward calculations 
    custom_reward = 0.0 # update with custom reward shaping 
    return custom_reward

# Example of ToU reward based on energy usage and price of electricity
# ToU reward is based on the ToU (Time of Use) of the agent, which is the amount of the energy time
# the agent spends on the grid times the price of the electricity.
# This example suppose that inside the params there are the following keys:
#   - 'energy_usage': the energy usage of the agent
#   - 'hour': the hour of the day
def tou_reward(params: dict) -> float:
    """
    Calculates a reward value based on the Time of Use (ToU) of energy.

    Args:
        params (dict): Dictionary containing parameters:
            energy_usage (float): The energy usage of the agent.
            hour (int): The current hour of the day (24-hour format).

    Returns:
        float: Reward value.
    """
    
    # ToU dict: {Hour, price}
    tou = {0: 0.25,
           1: 0.25,
           2: 0.25,
           3: 0.25,
           4: 0.25,
           5: 0.25,
           6: 0.41,
           7: 0.41,
           8: 0.41,
           9: 0.41,
           10: 0.41,
           11: 0.30,
           12: 0.30,
           13: 0.30,
           14: 0.30,
           15: 0.30,
           16: 0.27,
           17: 0.27,
           18: 0.27,
           19: 0.27,
           20: 0.27,
           21: 0.27,
           22: 0.25,
           23: 0.25,
           }
    
    # Obtain the price of electricity at the current hour
    current_price = tou[params['hour']]
    # Obtain the energy usage
    energy_usage = params['bat_total_energy_with_battery_KWh']
    
    # The reward is negative as the agent's objective is to minimize energy cost
    tou_reward = -1.0 * energy_usage * current_price

    return tou_reward


def renewable_energy_reward(params: dict) -> float:
    """
    Calculates a reward value based on the usage of renewable energy sources.

    Args:
        params (dict): Dictionary containing parameters:
            renewable_energy_ratio (float): Ratio of energy coming from renewable sources.
            total_energy_consumption (float): Total energy consumption of the data center.

    Returns:
        float: Reward value.
    """
    assert params.get('renewable_energy_ratio') is not None, 'renewable_energy_ratio is not defined. This parameter should be included using some external dataset and added to the reward_info dictionary'
    renewable_energy_ratio = params['renewable_energy_ratio'] # This parameter should be included using some external dataset
    total_energy_consumption = params['bat_total_energy_with_battery_KWh']
    factor = 1.0 # factor to scale the weight of the renewable energy usage

    # Reward = maximize renewable energy usage - minimize total energy consumption
    reward = factor * renewable_energy_ratio  -1.0 * total_energy_consumption
    return reward


def energy_efficiency_reward(params: dict) -> float:
    """
    Calculates a reward value based on energy efficiency.

    Args:
        params (dict): Dictionary containing parameters:
            ITE_load (float): The amount of energy spent on computation (useful work).
            total_energy_consumption (float): Total energy consumption of the data center.

    Returns:
        float: Reward value.
    """
    it_equipment_power = params['dc_ITE_total_power_kW']  
    total_power_consumption = params['dc_total_power_kW']  
    
    reward = it_equipment_power / total_power_consumption
    return reward


def energy_PUE_reward(params: dict) -> float:
    """
    Calculates a reward value based on Power Usage Effectiveness (PUE).

    Args:
        params (dict): Dictionary containing parameters:
            total_energy_consumption (float): Total energy consumption of the data center.
            it_equipment_energy (float): Energy consumed by the IT equipment.

    Returns:
        float: Reward value.
    """
    total_power_consumption = params['dc_total_power_kW']  
    it_equipment_power = params['dc_ITE_total_power_kW']  
    
    # Calculate PUE
    pue = total_power_consumption / it_equipment_power if it_equipment_power != 0 else float('inf')
    
    # We aim to get PUE as close to 1 as possible, hence we take the absolute difference between PUE and 1
    # We use a negative sign since RL seeks to maximize reward, but we want to minimize PUE
    reward = -abs(pue - 1)
    
    return reward


def temperature_efficiency_reward(params: dict) -> float:
    """
    Calculates a reward value based on the efficiency of cooling in the data center.

    Args:
        params (dict): Dictionary containing parameters:
            current_temperature (float): Current temperature in the data center.
            optimal_temperature_range (tuple): Tuple containing the minimum and maximum optimal temperatures for the data center.

    Returns:
        float: Reward value.
    """
    assert params.get('optimal_temperature_range') is not None, 'optimal_temperature_range is not defined. This parameter should be added to the reward_info dictionary'
    current_temperature = params['dc_int_temperature'] 
    optimal_temperature_range = params['optimal_temperature_range']
    min_temp, max_temp = optimal_temperature_range
    
    if min_temp <= current_temperature <= max_temp:
        reward = 1.0
    else:
        if current_temperature < min_temp:
            reward = -abs(current_temperature - min_temp)
        else:
            reward = -abs(current_temperature - max_temp)
    return reward

def water_usage_efficiency_reward(params: dict) -> float:
    """
    Calculates a reward value based on the efficiency of water usage in the data center.
    
    A lower value of water usage results in a higher reward, promoting sustainability
    and efficiency in water consumption.

    Args:
        params (dict): Dictionary containing parameters:
            dc_water_usage (float): The amount of water used by the data center in a given period.

    Returns:
        float: Reward value. The reward is higher for lower values of water usage, 
        promoting reduced water consumption.
    """
    dc_water_usage = params['dc_water_usage']
    
    # Calculate the reward. This is a simple inverse relationship; many other functions could be applied.
    # Adjust the scalar as needed to fit the scale of your rewards or to emphasize the importance of water savings.
    reward = -0.01 * dc_water_usage
    
    return reward

# ---------------------------------------------------------------------------
# CO2-based rewards (absolute footprint against a FIXED per-location reference).
# The default rewards z-score energy against its own recent history, so a steady
# reduction (or a shift of energy into low-carbon hours) is largely invisible to
# them. These score the CO2 actually emitted this step instead.
#   co2_term = -scale * (CO2_step / co2_ref - 1)
# co2_ref = mean do-nothing CO2 per step for the location, so the term is ~0 for
# doing nothing and positive when emitting less.
# ---------------------------------------------------------------------------
def _co2_term(params: dict) -> float:
    return -params['co2_reward_scale'] * (params['bat_CO2_footprint'] / params['co2_ref'] - 1.0)


def co2_ls_reward(params: dict) -> float:
    """CO2 term plus the default overdue / task-age penalties, so the load-shifting
    agent can't cut CO2 by simply never running deferred work."""
    tasks_overdue_penalty = -0.3 * np.sqrt(params['ls_overdue_penalty']) + 0.3
    tasks_age_penalty = -0.1 * params['ls_oldest_task_age']
    return float(np.clip(_co2_term(params) + tasks_overdue_penalty + tasks_age_penalty, -10, 10))


def co2_dc_reward(params: dict) -> float:
    """CO2 term for the cooling (HVAC setpoint) agent."""
    return float(np.clip(_co2_term(params), -10, 10))


def co2_bat_reward(params: dict) -> float:
    """CO2 term for the battery agent."""
    return float(np.clip(_co2_term(params), -10, 10))


# ---------------------------------------------------------------------------
# Shaped "arbitrage" rewards for the battery and load-shifting agents.
# The CO2 of moving energy E from hour a to hour b is  E*(CI_b - CI_a)
#   = E*(CI_b - CI_mean) - E*(CI_a - CI_mean).
# So each step can be credited immediately with  -(CI_now - CI_mean)/CI_mean * dE,
# where CI_mean is the mean over the surrounding +/-12 h ('ci_dev' in params). This
# pays the battery the moment it charges in a low-carbon hour (instead of hours
# later when it discharges), which the plain CO2 reward could not teach.
# ---------------------------------------------------------------------------
def shaped_bat_reward(params: dict) -> float:
    """Arbitrage credit for battery energy moved, plus the team CO2 signal with the
    battery's own immediate charge/discharge effect removed (so charging at a good
    time is not punished on the spot)."""
    e_with = params['bat_total_energy_with_battery_KWh']
    e_without = params['bat_total_energy_without_battery_KWh']
    d_e = (e_with - e_without) / max(e_without, 1e-6)          # + charging, - discharging
    arb = -params['ci_dev'] * d_e
    co2_no_bat = params['bat_CO2_footprint'] * e_without / max(e_with, 1e-6)
    team = -params['co2_reward_scale'] * (co2_no_bat / params['co2_ref'] - 1.0)
    return float(np.clip(team + params['arb_reward_scale'] * arb, -10, 10))


def shaped_ls_reward(params: dict) -> float:
    """Arbitrage credit for workload shifted (defer in high-carbon hours, run the queue
    in low-carbon hours) plus the default overdue / task-age penalties. No raw CO2
    term, so deferring is not rewarded just for lowering CO2 right now."""
    shift = params['ls_shifted_workload'] - params['ls_original_workload']  # + running queue, - deferring
    arb = -params['ci_dev'] * shift
    tasks_overdue_penalty = -0.3 * np.sqrt(params['ls_overdue_penalty']) + 0.3
    tasks_age_penalty = -0.1 * params['ls_oldest_task_age']
    return float(np.clip(params['arb_reward_scale'] * arb + tasks_overdue_penalty + tasks_age_penalty, -10, 10))


# ---------------------------------------------------------------------------
# v2 shaped rewards. Fixes found in the first shaped run (training_progress_log_shaped.md):
#  * cooling agent lost the efficient setpoint because its CO2 signal also carried
#    the battery's charge/discharge -> score it on CO2 WITHOUT the battery;
#  * load shifter hoarded because it was paid the moment it deferred -> pay only
#    when queued work is RUN (in a low-carbon hour), and charge for queue size;
#  * battery cycling was free -> charge a round-trip-loss cost per unit moved.
# Use with individual_reward_weight 1.0 so each agent's credit stays its own.
# ---------------------------------------------------------------------------
def _co2_no_battery(params: dict) -> float:
    e_with = params['bat_total_energy_with_battery_KWh']
    e_without = params['bat_total_energy_without_battery_KWh']
    return params['bat_CO2_footprint'] * e_without / max(e_with, 1e-6)


def shaped2_dc_reward(params: dict) -> float:
    """CO2 of the data centre's own consumption (battery effect removed)."""
    return float(np.clip(-params['co2_reward_scale'] * (_co2_no_battery(params) / params['co2_ref'] - 1.0), -10, 10))


def shaped2_bat_reward(params: dict) -> float:
    """Arbitrage credit for battery energy moved minus a round-trip-loss cost."""
    e_with = params['bat_total_energy_with_battery_KWh']
    e_without = params['bat_total_energy_without_battery_KWh']
    d_e = (e_with - e_without) / max(e_without, 1e-6)          # + charging, - discharging
    arb = -params['ci_dev'] * d_e - params.get('bat_loss_coef', 0.05) * abs(d_e)
    return float(np.clip(params['arb_reward_scale'] * arb, -10, 10))


def shaped2_ls_reward(params: dict) -> float:
    """Credit only when deferred work is run (shift > 0): positive in low-carbon hours,
    negative in high-carbon hours. Deferring earns nothing by itself and the queue
    size is penalised, plus the default overdue / task-age penalties."""
    shift = params['ls_shifted_workload'] - params['ls_original_workload']
    # Weight 3x the battery's: the per-step workload moved is small (~5%), and with
    # 1x the age/overdue penalties outweighed the gain so shifting never paid
    # (measured: rule +0.016/step arb vs -0.082 penalties; with 3x the rule nets +0.077).
    arb = 3.0 * -params['ci_dev'] * max(shift, 0.0)
    queue_penalty = -0.05 * params['ls_norm_tasks_in_queue']
    tasks_overdue_penalty = -0.3 * np.sqrt(params['ls_overdue_penalty']) + 0.3
    tasks_age_penalty = -0.1 * params['ls_oldest_task_age']
    return float(np.clip(params['arb_reward_scale'] * arb + queue_penalty + tasks_overdue_penalty + tasks_age_penalty, -10, 10))


# Other reward methods can be added here.

REWARD_METHOD_MAP = {
    'shaped2_dc_reward': shaped2_dc_reward,
    'shaped2_bat_reward': shaped2_bat_reward,
    'shaped2_ls_reward': shaped2_ls_reward,
    'shaped_bat_reward': shaped_bat_reward,
    'shaped_ls_reward': shaped_ls_reward,
    'co2_ls_reward': co2_ls_reward,
    'co2_dc_reward': co2_dc_reward,
    'co2_bat_reward': co2_bat_reward,
    'default_dc_reward' : default_dc_reward,
    'default_bat_reward': default_bat_reward,
    'default_ls_reward' : default_ls_reward,
    # Add custom reward methods here
    'custom_agent_reward' : custom_agent_reward,
    'tou_reward' : tou_reward,
    'renewable_energy_reward' : renewable_energy_reward,
    'energy_efficiency_reward' : energy_efficiency_reward,
    'energy_PUE_reward' : energy_PUE_reward,
    'temperature_efficiency_reward' : temperature_efficiency_reward,
    'water_usage_efficiency_reward' : water_usage_efficiency_reward,
}

def get_reward_method(reward_method : str = 'default_dc_reward'):
    """
    Maps the string identifier to the reward function

    Args:
        reward_method (string): Identifier for the reward function.

    Returns:
        function: Reward function.
    """
    assert reward_method in REWARD_METHOD_MAP.keys(), f"Specified Reward Method {reward_method} not in REWARD_METHOD_MAP"
    
    return REWARD_METHOD_MAP[reward_method]

