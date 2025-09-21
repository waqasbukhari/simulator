import math
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from collections import Counter


from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
# from pykalman import KalmanFilter  # Uncomment if pykalman is installed


def plot_colored_trajectory(trajectory, speed, model=None, file_to_save=None):
    """
    Plot a trajectory with colors representing speed.
    
    Parameters:
    - trajectory: list of (x, y) tuples representing the robot's path
    - speed: list of speed values corresponding to each point in the trajectory
    """
    plt.figure(figsize=(10, 10))
    if model:
        grid_data = np.zeros((model.width, model.height))
        for (x, y) in model.obstacles:
            grid_data[y, x] = 1  # Mark obstacles

        plt.imshow(grid_data, cmap='gray', origin='lower')
        for start_point in model.start_points:
            plt.scatter(*start_point, color='yellow', s=1)  # Highlight end points
        for line_point in model.starting_line:
            plt.scatter(*line_point, color='blue', s=1)  # Highlight end points
        for end_point in model.end_points:
            plt.scatter(*end_point, color='red', s=1)  # Highlight end points

    # Separate the trajectory into x and y coordinates
    x = [point[0] for point in trajectory]
    y = [point[1] for point in trajectory]
    
    scatter = plt.scatter(x, y, c=speed, cmap='viridis', s=5)
    
    # Add a color bar to indicate the speed
    cbar = plt.colorbar(scatter)
    cbar.set_label('Speed')
    
    # Plot formatting
    plt.xlabel('X Position')
    plt.ylabel('Y Position')
    plt.title('Robot Trajectory with Speed Coloring')
    if file_to_save:
        plt.savefig(file_to_save)
    plt.show()

def cap_data(data, cap_at=95):
    # Find the 90th percentile
    percentile_90 = np.percentile(data, cap_at)
    # print(np.percentile(data, 75), np.percentile(data, 90), np.percentile(data, 95), np.percentile(data, 100))
    # Cap values above the 90th percentile
    capped_data = [min(value, percentile_90) for value in data]
    # capped_data = [value if value < percentile_90 else None for value in data]
    # capped_data = [5*min(value, percentile_90) for value in data]
    return capped_data


def angular_distance(center, point_a, point_b):
    # Unpack the coordinates for readability
    x_c, y_c = center
    x1, y1 = point_a
    x2, y2 = point_b
    
    # Calculate vectors CA and CB
    ca_x, ca_y = x1 - x_c, y1 - y_c
    cb_x, cb_y = x2 - x_c, y2 - y_c
    
    # Compute the dot product of CA and CB
    dot_product = ca_x * cb_x + ca_y * cb_y
    
    # Calculate magnitudes of CA and CB
    magnitude_ca = math.sqrt(ca_x**2 + ca_y**2)
    magnitude_cb = math.sqrt(cb_x**2 + cb_y**2)
    
    # Calculate the cosine of the angle
    cos_theta = dot_product / (magnitude_ca * magnitude_cb)
    
    # Ensure the cosine value is within the valid range [-1, 1] to avoid domain errors
    cos_theta = max(-1, min(1, cos_theta))
    
    # Calculate the angle in radians
    theta = math.acos(cos_theta)
    
    # Return the angle in radians
    return theta


# Function to smooth trajectory with moving average
def smooth_trajectory_moving_average(trajectory, window_size=5):
    x = [x_ for x_,_ in trajectory]
    y = [y_ for _,y_ in trajectory]
    _x = np.convolve(x, np.ones(window_size) / window_size, mode='same')
    _y = np.convolve(y, np.ones(window_size) / window_size, mode='same')
    return [(a,b) for a,b in zip(_x,_y)]

# Function to smooth trajectory with spline interpolation
def smooth_trajectory_with_spline(trajectory):
    x = [x_ for x_,_ in trajectory]
    y = [y_ for _,y_ in trajectory]
    t = np.linspace(0, 2 * np.pi, len(x))  # Define t inside the function
    _x = CubicSpline(t, x)
    _y = CubicSpline(t, y)
    return [(a,b) for a,b in zip(_x,_y)]

# Function to smooth trajectory with Kalman filter
def kalman_smooth(trajectory):
    x = [x_ for x_,_ in trajectory]
    y = [y_ for _,y_ in trajectory]
    kf = KalmanFilter(initial_state_mean=0, n_dim_obs=1)
    _x, _ = kf.smooth(x)
    _y, _ = kf.smooth(y)
    return [(a,b) for a,b in zip(_x,_y)]

# Apply Gaussian smoothing
def gaussian_smooth(trajectory, sigma=2):
    x = [x_ for x_,_ in trajectory]
    y = [y_ for _,y_ in trajectory]
    _x = gaussian_filter1d(x, sigma=sigma)
    _y = gaussian_filter1d(y, sigma=sigma)
    return [(a,b) for a,b in zip(_x,_y)]


def save_data(agents, filename):
    # Saving an object to a file
    with open(filename, 'wb') as f:
        pickle.dump(agents, f)

def load_data(filename):
    # Loading an object from a file
    with open(filename, 'rb') as f:
        loaded_object = pickle.load(f)
    return loaded_object
    
def generate_round_steps_data(all_agents):
    # returns a dictionary where key is the round number and value is the list of steps taken by different pilgrims. 
    time_in_round = {k:[] for k in range(-1,8)}
    for agent_numb, agent in enumerate(all_agents):
        rounds_steps = dict(Counter(agent.trajectory_rounds))
        if not agent.completed_tawaaf:
            del rounds_steps[max(rounds_steps.keys())]
        if not agent.proper_started and rounds_steps:
            del rounds_steps[min(rounds_steps.keys())]
        if not agent.proper_started and rounds_steps: # do it twice because we launch an agent in a certain round and it switches to next in quick succession owing to the round update logic. 
            del rounds_steps[min(rounds_steps.keys())]
            
        for k,v in rounds_steps.items():
            time_in_round[k].append(v)

    return time_in_round

def generate_rounds_step_stats(all_agents, write_file = None):
    time_in_round = generate_round_steps_data(all_agents)
    time_in_round_s = {k:pd.Series(v).describe() for k,v in time_in_round.items()}
    if write_file:
        pd.DataFrame(time_in_round_s).to_csv(write_file)
        
    return time_in_round_s, time_in_round


def collapse_rounds(rounds_dict):
    c_dict = dict()
    c_dict[-1] = rounds_dict[-1]
    c_dict[7] = rounds_dict[7]
    c_dict[0] = []
    for i in range(7):
        c_dict[0] += rounds_dict[i]
        
    return c_dict

def get_mean_95_ci(sample_means):
    sample_size = len(sample_means) # int(0.8*)
    iterations = 100
    
    
    sample_mean_realizations = [sample_means.sample(n=sample_size, replace=True).mean() for _ in range(iterations)]
    sample_mean_series = pd.Series(sample_mean_realizations)
    mean = sample_mean_series.mean()
    std = sample_mean_series.std()
    
    # mean with 95% confidence interval. 
    return (mean-2*std, mean+2*std)

def estimate_tawaaf_time(t_agents):
    # get start times.
    start_times = calculate_times_to_start(t_agents)
    # get round times
    round_times = calculate_circle_times(t_agents)
    # end times. 
    end_times = calculate_times_to_end(t_agents)
    # 
    # we define multiplier that takes care of randomness. 
    multiplier = 0.5
    st_l, st_u = get_mean_95_ci(pd.Series(start_times))
    st_l, st_u = multiplier*st_l, multiplier*st_u
    print("st round estimate", st_l, st_u)
    r_l, r_u = get_mean_95_ci(pd.Series(round_times))
    r_l, r_u = multiplier*r_l, multiplier*r_u
    print("round estimate", r_l, r_u)
    en_l, en_u = get_mean_95_ci(pd.Series(end_times))
    en_l, en_u = multiplier*en_l, multiplier*en_u
    print("end round estimate", en_l, en_u)
    # tawaaf time
    l_t = st_l + 7*r_l + en_l
    u_t = st_u + 7*r_u + en_u
    return l_t/60, u_t/60

def estimate_tawaaf_time_old(all_agents):
    time_in_round = generate_round_steps_data(all_agents)
    rounds_steps = collapse_rounds(time_in_round)
    # we define multiplier that takes care of randomness. 
    multiplier = 0.6    
    data = pd.Series(rounds_steps[-1])
    st_l, st_u = get_mean_95_ci(data)
    st_l, st_u = multiplier*st_l, multiplier*st_u
    print("st round estimate", st_l, st_u)
    data = pd.Series(rounds_steps[0])
    r_l, r_u = get_mean_95_ci(data)
    r_l, r_u = multiplier*r_l, multiplier*r_u
    print("round estimate", r_l, r_u)
    data = pd.Series(rounds_steps[7])
    en_l, en_u = get_mean_95_ci(data)
    en_l, en_u = multiplier*en_l, multiplier*en_u
    print("end round estimate", en_l, en_u)
    # tawaaf time
    l_t = st_l + 7*r_l + en_l
    u_t = st_u + 7*r_u + en_u
    return l_t/60, u_t/60

    
def generate_movement_stats(agents):
    pp = []
    for i,agent in enumerate(agents):
        tr = agent.trajectory
        tt = 0.5*sum([euclidean_distance(tr[i], tr[i+1]) for i in range(len(tr)-1)]) / len(tr)
        pp.append(tt)

    return pd.Series(pp).describe()

def bresenham_line(x1, y1, x2, y2):
    """Returns a list of all points on a line between (x1, y1) and (x2, y2)."""
    points = []
    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    sx = 1 if x1 < x2 else -1
    sy = 1 if y1 < y2 else -1
    err = dx - dy

    while True:
        points.append((x1, y1))
        if x1 == x2 and y1 == y2:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x1 += sx
        if e2 < dx:
            err += dx
            y1 += sy
    return points


def get_angle(pos):
    """
    Angle of a point from the center at 0,0
    """
    return np.arctan2(pos[1]-720, pos[0] - 720)
    


def euclidean_distance(index1, index2):
    x1, y1 = index1
    x2, y2 = index2
    return np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
    
def nearest_neighbor(points, ref_point):
    points = list(points)
    best_pt, best_dist = points[0], float("inf")
    for pt in points:
        pt_dist = euclidean_distance(ref_point, pt)
        if pt_dist < best_dist:
            best_pt, best_dist = pt, pt_dist
    return best_pt

import math

def calculate_total_angular_displacement(agent_positions, center=(0, 0)):
    """
    Calculate the total angular displacement in radians and degrees for an agent moving around a center point.

    Parameters:
    - agent_positions: List of tuples (x, y) representing the agent's position at each time step.
    - center: Tuple (x, y) representing the coordinates of the center point.

    Returns:
    - total_angular_displacement (radians): Total angular displacement in radians.
    - total_angular_displacement_degrees: Total angular displacement in degrees.
    """
    def calculate_angle(x, y, center_x, center_y):
        # Helper function to calculate angle in radians relative to the center
        return math.atan2(y - center_y, x - center_x)

    angular_displacements = []
    interval = 1

    # Calculate angular displacement for each consecutive position
    for i in range(interval, len(agent_positions)):
        prev_x, prev_y = agent_positions[i - interval]
        curr_x, curr_y = agent_positions[i]

        # Calculate angles relative to the center
        angle_prev = calculate_angle(prev_x, prev_y, center[0], center[1])
        angle_curr = calculate_angle(curr_x, curr_y, center[0], center[1])

        # Calculate angular displacement and normalize to [-π, π]
        angular_displacement = angle_curr - angle_prev
        if angular_displacement > math.pi:
            angular_displacement -= 2 * math.pi
        elif angular_displacement < -math.pi:
            angular_displacement += 2 * math.pi

        angular_displacements.append(angular_displacement)

    # Total angular displacement
    total_angular_displacement = sum(angular_displacements)
    total_angular_displacement_degrees = math.degrees(total_angular_displacement)
    # print(angular_displacements)
    # print(total_angular_displacement_degrees)
    

    return total_angular_displacement_degrees


def steps_for_full_circle(angular_distance, time_taken):
    """
    Calculate the number of steps needed to cover 360 degrees.

    Parameters:
    - angular_distance: The degrees covered in y_steps.
    - time_taken: The number of steps taken to cover x_degrees.

    Returns:
    - steps_needed: The calculated steps needed to cover 360 degrees.
    """
    # Calculate steps per degree
    steps_per_degree = time_taken / angular_distance
    
    # Calculate total steps for 360 degrees
    steps_needed = steps_per_degree * 360
    return steps_needed

def calculate_times_to_end(t_agents):
    """
    Calculate the time taken for the last round (round 7) for each agent who completed the Tawaaf.

    Parameters:
    - t_agents: List of agent objects, each having 'trajectory', 'trajectory_rounds', 
                and 'completed_tawaaf' attributes.

    Returns:
    - last_round_times: List of times taken for the last round for each agent who completed the Tawaaf.
    """
    times_to_end = []

    for agent in t_agents:
        if agent.completed_tawaaf:
            # Filter trajectory points for the last round (round 7)
            traj, rounds = agent.trajectory, agent.trajectory_rounds
            traj_last_round = [p for p, r in zip(traj, rounds) if r == 7]
            
            # Append the time taken for the last round
            times_to_end.append(len(traj_last_round))

    return times_to_end

def calculate_circle_times(t_agents, center=(144, 144), min_time=60):
    """
    Calculate the time each agent needs to complete a full 360-degree circle and return the results.

    Parameters:
    - t_agents: List of agent objects, each having 'trajectory' and 'trajectory_rounds' attributes.
    - center: Tuple indicating the center point around which agents are moving.
    - min_time: Minimum time threshold to consider an agent's trajectory for calculation.

    Returns:
    - circle_times: List of calculated times for each agent to complete a full circle.
    """
    circle_times = []

    for agent in t_agents:
        # Retrieve trajectory and rounds
        traj, rounds = agent.trajectory, agent.trajectory_rounds

        # Filter points within the Tawaaf (excluding -1 and 7)
        traj = [p for p, r in zip(traj, rounds) if r not in [-1, 7]]
        
        # Calculate the time taken
        time_taken = len(traj)
        if time_taken < min_time:
            continue  # Skip if the agent's time is below the threshold
        
        # Calculate angular distance using the provided trajectory and center
        angular_distance = calculate_total_angular_displacement(traj, center)
        if angular_distance == 0:
            continue;
        
        # Calculate time required to complete a full 360-degree circle
        time_to_circle = steps_for_full_circle(angular_distance, time_taken)
        circle_times.append(time_to_circle)

    return circle_times

def calculate_times_to_start(t_agents):
    """
    Calculate the time taken for each agent to reach the start of Tawaaf.

    Parameters:
    - t_agents: List of agent objects, each having 'trajectory', 'trajectory_rounds', 
                and 'proper_started' attributes.

    Returns:
    - times_to_start: List of times taken for each agent to reach the start of Tawaaf.
    """
    times_to_start = []

    for agent in t_agents:
        if agent.proper_started and (0 in agent.trajectory_rounds):
            # Filter trajectory points for pre-start rounds (indicated by -1)
            traj, rounds = agent.trajectory, agent.trajectory_rounds
            traj_before_start = [p for p, r in zip(traj, rounds) if r == -1]
            
            # Calculate time taken to reach the start
            time_to_start = len(traj_before_start)
            times_to_start.append(time_to_start)

    return times_to_start