import numpy as np
import warnings
import matplotlib.pyplot as plt
from mesa.space import MultiGrid
from tools import euclidean_distance, bresenham_line
from copy import deepcopy
warnings.filterwarnings('ignore')

def get_neighbor_positions(pos):
    neighbors = []
    x,y = pos
    for del_x in range(-1,2):
        for del_y in range(-1,2):
            if not ((del_x==0) and (del_y == 0)):
                neighbors.append((x+del_x, y+del_y))
    return neighbors
    

def assign_resistance(pos):
    resistance = {}
    resistance[pos] = 1
    for p_1 in get_neighbor_positions(pos):
        resistance[p_1] = 1
        for p_2 in get_neighbor_positions(p_1):
            if p_2 not in resistance:
                resistance[p_2] = 1
    resistance = {k:v for k,v in resistance.items() if 0<=k[0]<289 and 0<=k[1]<289}
    return resistance


class ObstacleGrid(MultiGrid):
    def __init__(self):
        # 288 points till 1440 and 1 point for index. 
        # now each cell is half meter by half meter. 
        # an agent occupies a single cell.
        super().__init__(289, 289, False)
        # There Kaaba, Hatim, Maqam e Ibrahim that the agent cannot enter into. 
        self.obstacles = set()
        self.remove_maqam_Ibrahim()
        self.remove_Kaaba()
        self.remove_hatim()
        # We also have to exclude area outside Mataf. 
        self.remove_outside_mataf()
        
        self.resistance_template = np.zeros((289, 289)) # contains obstacles. 
        for pos in self.obstacles:
            resistance = assign_resistance(pos)
            for p_pos, resistance in resistance.items():
                x,y = p_pos
                self.resistance_template[x,y] += resistance
        # We iniialize resistance_scores as the resistance_template. 
        self.resistance_scores = self.resistance_template
        
        # The Tawaaf starts, and rounds of a pilgrims gets updated when s/he crosses a particular line. 
        # We calculate the arc tangent to this line and then compare 2 consecutive movements to determine
        # if the pilgrim has crossed this line. 

        # calculating the angle. 

        cx, cy = 720//5-720//5, 720//5-720//5
        x0,y0 = 776//5 - 720//5, 656//5-720//5
        self.angle_at_starting_line = np.arctan2(y0 - cy, x0 - cx) # np.arctan2(y0 - cy, x0 - cx)
        # print(self.angle_at_starting_line)

        # starting at black stong in a corner of Kaaba, there is a straight line, demarcating the point 
        # at which to start Tawaf and update rounds. 
        self.starting_line = set(bresenham_line(1440//5, 0, 776//5, 656//5))

        # There are certain doors and each pilgrim enters from there. We instantiate a pilgrim at these start points. 
        self.start_points = set() # (210,210)
        # function to get the entry points. 
        self.get_entry_points()

        # Likewise, there are passageways where the pilgrims head to after the Tawaaf; we call them end pooints. 
        self.end_points = set() #  {(1440,a) for a in range(660,1441)}
        self.get_end_points()
        
        # dictionary to pre-compute possible positions. 
        self.move_cache = {}
    
    def remove_outside_mataf(self):
        """
        Identify and remove points outside the bigger circle. 
        Center of the grid is (720,720) and radius of Mataf is 720, i.e., 72 m.
        Identify indices outside this cirle and place them in the obstacles. 
        """
        # Define the size of the array
        size = 289
        center = (144,144)
        radius = 144
        # Generate indices
        x_indices, y_indices = np.meshgrid(np.arange(size), np.arange(size))
        # Combine indices into tuples and convert to a set
        indices = set(zip(x_indices.ravel(), y_indices.ravel()))
        [self.obstacles.add(a) for a in list(indices) if euclidean_distance(a, center) > radius]

    def remove_hatim(self):
        """
        Identify and remove points outside the bigger circle. 
        Center of the grid is (720,720) and radius of Mataf is 720, i.e., 72 m.
        Identify indices outside this cirle and place them in the obstacles. 
        """
        # Define the size of the array
        size = 289
        center = (720 //5,785 // 5)
        radius = 12 # 56 , assuming 60
        # Generate indices
        x_indices, y_indices = np.meshgrid(np.arange(size), np.arange(size))
        # Combine indices into tuples and convert to a set
        indices = set(zip(x_indices.ravel(), y_indices.ravel()))
        [self.obstacles.add(a) for a in list(indices) if euclidean_distance(a, center) < radius]
    
    def remove_maqam_Ibrahim(self):
        """
        Identify and remove points in Maqam e Ibrahim. Its size is 1 m by 1m, i.e., 10 cells. 
        (876,715) is lower left and (886,725) is upper right. 
        """
        # Define the size of the array
        size = 2 # meter by meter. 
        x_indices, y_indices = np.meshgrid(np.arange(size), np.arange(size))
        # Combine indices into tuples and convert to a set
        proxy_indices = list(zip(x_indices.ravel(), y_indices.ravel()))
        # indices = [(a+876,b+715) for a,b in proxy_indices]
        indices = [(a+876//5,b+715//5) for a,b in proxy_indices]
        
        [self.obstacles.add(a) for a in indices ]

    def remove_Kaaba(self):
        """
        Identify and remove points in Maqam e Ibrahim. Its size is 1 m by 1m, i.e., 10 cells. 
        (876,715) is lower left and (886,725) is upper right. 
        """
        # Define the size of the array
        # size_x, size_y = 113, 128
        size_x, size_y = 115 // 5, 130 // 5
        x_indices, y_indices = np.meshgrid(np.arange(size_x), np.arange(size_y))
        # Combine indices into tuples and convert to a set
        proxy_indices = list(zip(x_indices.ravel(), y_indices.ravel()))
        # indices = [(a+664,b+656) for a,b in proxy_indices]
        indices = [(a+665//5,b+655//5) for a,b in proxy_indices]
        
        [self.obstacles.add(a) for a in indices ]
        # self.kaaba_points = [a for a in indices]

    
    def get_entry_points(self):
        """
        THis function gets the entry points. 
        from x=200 to 450 is the entrance of pilgrims. 
        LOGIC: we get the minium y at these x values that are in the mataf and put them as entry points. 
        HOW: we get the max of y at respective x in obstances and add 1 to it. adding 1 would get a 
        point in the Mataf. 
        """
        x_range = set(range(250//5,450//5)) # x-range of entry points. 
        # limiting the y-range. since all the entry points are below certain y. 
        obstancles = [(x,y) for x,y in list(self.obstacles) if (x in x_range) and (y<700//5)]
        # for each x, we find the maximum y in the obstacles. 
        max_y_for_x = {} # key is x, and y is the maximum value. 
        for x,y in list(obstancles):
            if x not in max_y_for_x or max_y_for_x[x] < y:
                max_y_for_x[x] = y

        self.start_points = {(x,y+1) for x,y in max_y_for_x.items()}

    def get_end_points(self):
        """
        THis function gets the end points. 
        from x>1000 and y>750 is the termination of Tawaaf of pilgrims. 
        LOGIC: we get the minium y at these x values that are in the mataf and put them as entry points. 
        HOW: we get the max of y at respective x in obstances and add 1 to it. adding 1 would get a 
        point in the Mataf. 
        """
        # limiting the y-range. since all the entry points are below certain y. 
        obstancles = [(x,y) for x,y in list(self.obstacles) if (x > 1200//5) and (1200//5 > y > 850//5)]
        # for each y, we find the minimum x.
        min_x_for_y = {} # key is x, and y is the maximum value. 
        for x,y in obstancles:
            if y not in min_x_for_y or min_x_for_y[y] > x:
                min_x_for_y[y] = x

        self.end_points = {(x-1,y) for y,x in min_x_for_y.items()}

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
        # plt.scatter(*self.start_point, color='red', s=100, label='Start Point')  # Highlight start point
        for start_point in self.start_points:
            plt.scatter(*start_point, color='yellow', s=1)  # Highlight end points
            
        for line_point in self.starting_line:
            plt.scatter(*line_point, color='blue', s=1)  # Highlight end points
            
        for end_point in self.end_points:
            plt.scatter(*end_point, color='red', s=1)  # Highlight end points

        for agent in agents:
            traj_x, traj_y = zip(*agent.trajectory)
            plt.plot(traj_x, traj_y, color='green', linewidth=1)  # Trajectory in green
            plt.scatter(*agent.trajectory[-1], color='orange', s=50)  # Agent's current position in orange

        
        plt.title("Grid with Obstacles, Start Point, and End Points")
        plt.title("Grid with Obstacles and Start Point")
        plt.xlabel("X")
        plt.ylabel("Y")
        # plt.colorbar(label="Obstacle Presence")
        if file_to_save:
            plt.savefig(file_to_save)
        plt.show()

    def is_obstacle(self, pos):
        # if this point is an obstacle. 
        return pos in self.obstacles

    def can_place_agent(self, agent, pos):
        # returns resistance
        """ Check if an agent can be placed at pos without overlapping obstacles or other agents """
        if self.out_of_bounds(pos) or self.is_obstacle(pos) or not self.is_cell_empty(pos) : 
            return float("inf") # infinity resistance, i.e., cannot be placed here. 
        else:
            return self.resistance_scores[pos[0],pos[1]] # returns resistance at this cell. 
    def place_agent(self, agent, pos):
        """ Place a 2x2 agent at pos """
        if self.can_place_agent(agent, pos) < float("inf"): # if the resistance is less than infinity. 
            super().place_agent(agent, pos)
            # agent.pos = pos
            # agent.trajectory.append(pos)
            return True
        return False

    def move_agent(self, agent, pos):
        """ Move a 2x2 agent to pos """
        if self.can_place_agent(agent, pos) < float("inf"):
            self.remove_agent(agent)
            self.place_agent(agent, pos)


    def update_resistance(self, agents):
        self.resistance_scores = deepcopy(self.resistance_template)
        for agent in agents:
            resistance = assign_resistance(agent.pos)
            for p_pos, resistance in resistance.items():
                x,y = p_pos
                self.resistance_scores[x,y] += resistance
            
            


    def remove_agent(self, agent):
        """ Remove a 2x2 agent from its current position """
        # remove resistance
        super().remove_agent(agent)






