import numpy as np
import warnings
import os
import matplotlib.pyplot as plt
from mesa.space import MultiGrid
from tools import euclidean_distance, bresenham_line, save_data, load_data
from copy import deepcopy
warnings.filterwarnings('ignore')

from tools import nearest_neighbor
from grid import ObstacleGrid, get_neighbor_positions, assign_resistance

from tools import bresenham_line
from scipy.optimize import linear_sum_assignment
from scipy.optimize import linear_sum_assignment

import numpy as np
from scipy.cluster.vq import kmeans2

from scipy.spatial import distance

def bfs_neighbors(pos):
    numb_neighbor = 0    
    neighbors = get_neighbor_positions(pos)
    while True:
        current_neighbor = neighbors[numb_neighbor]
        yield current_neighbor
        neighbors = neighbors + get_neighbor_positions(current_neighbor)
        numb_neighbor += 1
        


def construct_neighbors_dict(list_of_lists):
    "computes nearest neighbors."
    neighbors_dict = {}

    # Iterate over each list and the corresponding indices
    for i, current_list in enumerate(list_of_lists):
        print(i)
        if i == 0:
            # For the first list, neighbors should only be from the second list
            neighbor_list = set(list_of_lists[i + 1])
            for point in current_list:
                while pt in bfs_neighbors(point): # iterating over the points in bfs_ne
                    if pt in neighbor_list:
                        neighbors_dict[point] = [pt]
                        break;

        elif i == len(list_of_lists) - 1:
            # For the last list, neighbors should only be from the second last list
            neighbor_list = set(list_of_lists[i - 1])
            for point in current_list:
                while pt in bfs_neighbors(point): # iterating over the points in bfs_ne
                    if pt in neighbor_list:
                        neighbors_dict[point] = [pt]
                        break;

        else:
            # For all other lists, neighbors should be one from the lower and one from the higher list
            lower_list = set(list_of_lists[i - 1])
            upper_list = set(list_of_lists[i + 1])
            nearest_lower = None
            nearest_upper = None
            
            for point in current_list:
                while pt in bfs_neighbors(point): # iterating over the points in bfs_ne
                    
                    if pt in lower_list:
                        nearest_lower = pt
                        
                    if pt in upper_list:
                        nearest_upper = pt

                    if nearest_upper and nearest_lower:
                        neighbors_dict[point] = [nearest_lower, nearest_upper]
                        break;

    return neighbors_dict


def bresenhaasm_line(x1, y1, x2, y2):
    """Returns a list of all points on a line between (x1, y1) and (x2, y2)."""
    points = []
    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    sx = 1 if x1 < x2 else -1
    sy = 1 if y1 < y2 else -1
    err = dx - dy

    while True:
        points.append([x1, y1])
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

def generate_lines(set_i, set_ii):
    # Calculate the cost matrix (distance between each pair of points from set_i to set_ii)
    cost_matrix = np.linalg.norm(set_i[:, np.newaxis, :] - set_ii[np.newaxis, :, :], axis=2)
    # Solve the assignment problem to minimize total distance
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    # Select the first 10 assignments
    selected_matches = list(zip(row_ind[:10], col_ind[:10]))
    # Generate the list of lines with all points
    lines = []
    for i, j in selected_matches:
        start = set_i[i]
        end = set_ii[j]
        line_points = bresenham_line(start[0], start[1], end[0], end[1])
        lines.append(line_points)
    return lines



def generate_spiral(start_radius, end_radius, num_loops, num_points=1000000):
    """
    Generate points for a spiral that wraps around 7 times, starting at the
    specified radius and progressively decreasing until reaching the inner boundary.
    
    Args:
        start_radius (float): Radius from which the spiral starts.
        end_radius (float): Radius where the spiral ends.
        num_loops (int): Number of loops in the spiral.
        num_points (int): Total number of points in the spiral.

    Returns:
        np.array: Array of (x, y) points for the spiral.
    """
    # Angle range for one loop is 2*pi; multiply by number of loops for full spiral
    angles = np.linspace(0, 2 * np.pi * num_loops, num_points)
    
    # Radius decreases from start_radius to end_radius
    radius = np.linspace(start_radius, end_radius, num_points)
    
    # Convert polar to Cartesian coordinates
    x_points = 144+radius * np.cos(angles)
    y_points = 144+radius * np.sin(angles)
    
    # Stack points into (x, y) format and normalize path to the range [0, 1]
    spiral_points = np.column_stack((x_points.astype(int), y_points.astype(int)))
    # convert data in appropriate form. 
    spiral_points_grid_form = [(pt[0],pt[1]) for pt in spiral_points.tolist()]
    # remove all redudant pointsspiral_points_grid_form
    included_spiral_points = set()
    unique_spiral_points = []
    for point in spiral_points_grid_form:
        if point not in included_spiral_points:
            unique_spiral_points.append(point)
            included_spiral_points.add(point)

    # spiral should start from a certain point. 
    start_point = nearest_neighbor(unique_spiral_points, (175,0))
    for pt_numb, pt in enumerate(unique_spiral_points):
        if pt == start_point:
            break;

    unique_spiral_points = unique_spiral_points[pt_numb:]

    # spiral should start from a certain point. 
    end_point = nearest_neighbor(unique_spiral_points, (125,150))
    for pt_numb, pt in enumerate(unique_spiral_points):
        if pt == end_point:
            break;

    unique_spiral_points = unique_spiral_points[:pt_numb]
    
    return unique_spiral_points

def generate_multiple_lanes(spiral, max_lanes=10, max_offset=50, tolerance=1e-2):
    """
    Generates as many lanes as possible inside the spiral without overlapping.

    Args:
        spiral (list of tuples): List of (x, y) points representing the spiral.
        max_lanes (int): Maximum number of lanes to generate.
        max_offset (float): Maximum offset distance to consider for lanes.
        tolerance (float): Precision for offset adjustments.

    Returns:
        list of lists: Each sublist contains points representing a lane.
    """
    def does_lane_overlap(spiral_set, lane_set):
        """
        Checks if a lane overlaps with the spiral or existing lanes.
        """
        return not lane_set.isdisjoint(spiral_set)

    def generate_lane_with_offset(spiral, offset_distance):
        """
        Generates a single lane with a given offset distance.
        """
        spiral_np = np.array(spiral)
        center = np.array([144, 144])
        lane_points = []

        for point in spiral_np:
            direction_vector = point - center
            if np.linalg.norm(direction_vector) > 0:
                unit_vector = direction_vector / np.linalg.norm(direction_vector)
                lane_point = point - unit_vector * offset_distance
                lane_points.append(tuple(np.round(lane_point).astype(int)))

        return lane_points

    spiral_set = set(spiral)
    lanes = []
    lane_offset = tolerance

    while len(lanes) < max_lanes and lane_offset < max_offset:
        new_lane = generate_lane_with_offset(spiral, lane_offset)
        new_lane_set = set(new_lane)

        if not does_lane_overlap(spiral_set, new_lane_set):
            lanes.append(new_lane)
            spiral_set.update(new_lane_set)  # Mark points in the new lane as occupied
            lane_offset += tolerance  # Increment offset for the next lane
        else:
            lane_offset += tolerance  # Increment offset if overlap detected

    return lanes



class SpiralGrid(ObstacleGrid):
    def __init__(self):
        # Call the parent class constructor
        super().__init__()
        # add spiral.
        self.add_spiral()
        self.get_lanes()
        # copying this here so that the resistance includes the spiral.                 
        self.resistance_template = np.zeros((289, 289)) # contains obstacles. 
        for pos in self.obstacles:
            resistance = assign_resistance(pos)
            for p_pos, resistance in resistance.items():
                x,y = p_pos
                self.resistance_template[x,y] += resistance
        # We iniialize resistance_scores as the resistance_template. 
        self.resistance_scores = self.resistance_template

        self.get_bridge_lanes()

        file_name = "Data/lane_neighbors.pkl"
        # first lane is the set of spiral points. 
        if os.path.exists(file_name):
            self.lane_neighbros = load_data(file_name)
        else:
            self.lane_neighbros = construct_neighbors_dict(self.lanes)
            save_data(self.lane_neighbros, file_name)

        file_name = "Data/bridge_neighbors.pkl"
        # first lane is the set of spiral points. 
        if os.path.exists(file_name):
            self.bridge_neighbros = load_data(file_name)
        else:
            self.bridge_neighbros = construct_neighbors_dict(self.bridge_lanes)
            save_data(self.bridge_neighbros, file_name)


    def add_spiral(self):
        # Parameters for the spiral
        start_radius = 144                   # Initial radius
        end_radius = 30                      # Ending radius
        num_loops = 8                       # Number of loops
        
        # Generate spiral points
        spiral_points = generate_spiral(start_radius, end_radius, num_loops)
        self.spiral = spiral_points
        # spiral_points = spiral_points[:-260]
        # add spiral points to the obstacles. 
        [self.obstacles.add(pt) for pt in self.spiral]

    def get_lanes(self):
        file_name = "Data/lanes.pkl"
        # first lane is the set of spiral points. 
        if os.path.exists(file_name):
            lanes = load_data(file_name)
        else:
            # 4188 is the point on the spiral in the inner circle. 
            lane = self.spiral[:4188]
            # remaining lanes. 
            lanes = generate_multiple_lanes(lane, max_lanes=12, max_offset=50)
            lanes = [lane] + lanes
            save_data(lanes, file_name)
        #lanes = [lane[:-10] for lane in lanes]
        self.lanes = lanes
        self.start_points = set([lane[0] for lane in lanes])
        self.lane_end_points = set([lane[-1] for lane in lanes])
        
        # get a map that maps position to the lane number and lane index. 
        position_to_lane_info = {}
        for lane_numb, lane in enumerate(self.lanes):
            for lane_index, position in enumerate(lane):
                position_to_lane_info[position] = (lane_numb, lane_index)
        self.position_to_lane_info = position_to_lane_info
    
        
    def get_bridge_lanes(self):
        # horizontal line from spiral to the Kaaba is our bridge_start_points. 
        # create tawaf end points. 
        self.bridge_start_points = []
        last_point_on_spiral = self.spiral[-5]
        for x in range(last_point_on_spiral[0]+1 , 150):
            pt = (x, last_point_on_spiral[1])
            if pt not in self.obstacles:
                self.bridge_start_points.append(pt)

        lanes = []
        for pt in self.bridge_start_points:
            x,y = pt
            lane = [(x,y1) for y1 in range(y,128,-1)]
            lanes.append(lane)
            
        for i, lane in enumerate(lanes[::-1]):
            x,y = lane[-1]
            for j in range(i):
                lane.append((x,y-j))
            
        for lane in lanes:
            x,y = lane[-1]
            for i in range(x+1, 289):
                if i>208 and (i,y) in self.obstacles:
                    continue;
                    
                lane.append((i,y))                

        
        self.bridge_lanes = lanes
        self.end_points = set([line[-1] for line in self.bridge_lanes])
        self.bridge_start_points = set(self.bridge_start_points)

        # get a map that maps position to the lane number and lane index. 
        position_to_bridge_lane_info = {}
        agents_on_bridge = {}
        for lane_numb, lane in enumerate(self.bridge_lanes):
            for lane_index, position in enumerate(lane):
                position_to_bridge_lane_info[position] = (lane_numb, lane_index)
                agents_on_bridge[position] = None
        self.position_to_bridge_lane_info = position_to_bridge_lane_info
        self.agents_on_bridge = agents_on_bridge

    def visualize(self, agents=[], file_to_save=None):
        """
        We visualize the grid; see the arrangement of objects. 
        It helps us ensure the grid layout is correct. 
        Area for Tawaaf appears in black. 
        """
        grid_data = np.zeros((self.width, self.height))
        for (x, y) in self.obstacles:
            grid_data[y, x] = 1  # Mark obstacles

        plt.figure(figsize=(10, 10))
        plt.imshow(grid_data, cmap='gray', origin='lower')
        num_required_colors = 8
        colors = plt.cm.rainbow(np.linspace(0, 1, num_required_colors))
        
        # plt.scatter(*self.start_point, color='red', s=100, label='Start Point')  # Highlight start point
        for start_point in self.start_points:
            plt.scatter(*start_point, color=colors[2], s=1)  # Highlight end points
        for lane_end_point in self.lane_end_points:
            plt.scatter(*lane_end_point, color=colors[1], s=1)  # Highlight end points
            
        for line_point in self.starting_line:
            plt.scatter(*line_point, color=colors[0], s=1)  # Highlight end points
            
        for tawaaf_end_point in self.bridge_start_points:
            plt.scatter(*tawaaf_end_point, color=colors[3], s=1)  # Highlight end points

        for end_point in self.end_points:
            plt.scatter(*end_point, color=colors[4], s=50)  # Highlight end points

        for agent in agents:
            traj_x, traj_y = zip(*agent.trajectory)
            plt.plot(traj_x, traj_y, color=colors[5], linewidth=1)  # Trajectory in green
            plt.scatter(*agent.trajectory[-1], color=colors[6], s=50)  # Agent's current position in orange

        bridge_points = set()
        for line in self.bridge_lanes:
            [bridge_points.add(pt) for pt in line]

        for bridge_point in bridge_points:
            plt.scatter(*bridge_point, color=colors[7], s=1)  # Highlight end points

        
        plt.title("Grid with Obstacles, Start Point, and End Points")
        plt.title("Grid with Obstacles and Start Point")
        plt.xlabel("X")
        plt.ylabel("Y")
        # plt.colorbar(label="Obstacle Presence")
        if file_to_save:
            plt.savefig(file_to_save)
        plt.show()

    def update_resistance(self, agents):
        self.resistance_scores = deepcopy(self.resistance_template)
        for agent in agents:
            if agent.is_on_bridge:
                continue;
            resistance = assign_resistance(agent.pos)
            for p_pos, resistance in resistance.items():
                x,y = p_pos
                self.resistance_scores[x,y] += resistance
            
    def special_move_agent(self, agent, pos): # old
        """ Move a 2x2 agent to pos """
        self.remove_agent(agent)
        self.special_place_agent(agent, pos)

    def special_place_agent(self, agent, pos): # old
        """ Place a 2x2 agent at pos """
        super().place_agent(agent, pos)
        return True
    

    def OLD_can_place_agent(self, agent, pos):
        # returns resistance
        """ Check if an agent can be placed at pos without overlapping obstacles or other agents """
        if not self.is_cell_empty(pos):
            for item in self.iter_cell_list_contents(pos):
                if not item.is_on_bridge:
                    return float("inf")
        if self.out_of_bounds(pos) or self.is_obstacle(pos): 
            return float("inf") # infinity resistance, i.e., cannot be placed here. 
        else:
            return self.resistance_scores[pos[0],pos[1]] # returns resistance at this cell. 

