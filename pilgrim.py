import random
from mesa import Agent
import numpy as np
from tools import euclidean_distance, nearest_neighbor
from collections import Counter
from grid import get_neighbor_positions


# Function to calculate points at different radii with the same angle
def get_movement_point(center, initial_position, step_distance, del_r):
    # translating center to (0,0)
    x,y = center
    center = (0,0) # (center[0]-720//5, center[1]-720//5)
    initial_position = (initial_position[0]-x, initial_position[1]-y)

    cx, cy = center
    x0, y0 = initial_position
    
    # Calculate the initial angle based on the initial position
    angle = np.arctan2(y0 - cy, x0 - cx)
    radius = np.linalg.norm(np.array(initial_position) - np.array(center))
    
    # Generate points with different radii for the same angle
    r = radius + del_r
    if r <=0:
        r = radius - 0.1*radius

    if radius == 0:
        r = 2
        step_distance = 0

    distant_position = (cx + r * np.cos(angle), cy + r * np.sin(angle))
    angle_step = step_distance / np.linalg.norm(np.array(distant_position) - np.array(center))
    distant_point = (cx + r * np.cos(angle + angle_step), cy + r * np.sin(angle + angle_step))

    # translating back. 
    distant_point = (round(distant_point[0]+x)), round(distant_point[1]+y)


    # return distant_position, distant_point, closer_position, closer_point
    return distant_point

def movement_dir(center, initial_position, step_distance, del_r):
    def sign(x):
        return 0 if x==0 else x/abs(x)
    dir_point = get_movement_point(center, initial_position, step_distance, del_r)
    # with closer_point.
    dir_diff = dir_point[0] - initial_position[0], dir_point[1] - initial_position[1] 
    direction = (int(sign(dir_diff[0])), int(sign(dir_diff[1])))
    
    return direction

def get_positions(center, position, step_distance, del_r):
    # get the positions for given step distance and del_r. 
    x , y = position
    dir = movement_dir(center, position, step_distance, del_r)
    del_x, del_y = int(dir[0]),int(dir[1])
    p1 = (x+del_x, y+del_y) 
    p2 = (x, y+del_y) 
    p3 = (x+del_x, y) 
    return [p1, p1, p2, p3]

def get_closer_moves(center, position):
    # agent's position. 
    x,y = position
    step_distance = 0
    distance = euclidean_distance(center, position)
    if distance < 1.5:
        return [center]

    del_r = -1 * max([1, 0.1*distance])
    return get_positions(center, position, step_distance, del_r)
    
def get_next_moves(center, position, signal):
    # signal can be close, forward and away.
    # agent's position. 
    r_pos = [] # stores next positions. 
    x,y = position # current position. 
    step_distance = 3 # 3 steps forward. it is default. 

    if signal == 'close':
        # return get_positions(center, position, step_distance, -4)
        close_m, same_m, away_m = 5,1,1
    if signal == 'forward':
        # return get_positions(center, position, step_distance, 0)
        close_m, same_m, away_m = 1,5,1
    if signal == 'away':
        # return get_positions(center, position, step_distance, 4)
        close_m, same_m, away_m = 1,1,5

    # move forward
    # closer
    del_r = -4
    r_pos += get_positions(center, position, step_distance, del_r) * close_m
    # same radius
    del_r = 0
    r_pos += get_positions(center, position, step_distance, del_r) * same_m
    # away
    del_r = 4
    r_pos += get_positions(center, position, step_distance, del_r) * away_m

    return r_pos


    
def calculate_relative_frequency(numbers):
    total_count = len(numbers)
    frequency_count = Counter(numbers)
    relative_frequency = {number: count / total_count for number, count in frequency_count.items()}
    return relative_frequency

# one pilgrim is very slow, 9 slow and 90 normal. 
# if very slow: walks 1 step in 2 seconds
# if slow: walks 1 step in 1 second. 
# if normal: walks 2 step in 1 second. 


class PilgrimAgent(Agent):
    def __init__(self, unique_id, model, start_time, walking_style, slow_at_start, get_closer_to_Kaaba, d1, d2):
        super().__init__(unique_id, model)
        # now everyone occupies a single cell
        # distance = np.random.normal(1.15, 0.06) # distance covered is in meters. 
        # approximate number of cells that the agent covers in every time step. 
        # everone covers at most 2 cells, i.e., a meter. 
        # self.cells_per_second = 10*distance # distance if float. each cell is 0.1 meter; hence, multiplied by 10. 
        # each person occupies 7X7 to 9X9 cells; assuming each cell to be 0.1 meter. 
        # self.cells_occupied = random.randint(7, 9) # int(10 * space_occupied ** 0.5) # 
        self.pos = None
        self.rounds_completed = -1 # even the first round is not started. 
        self.proper_started = True
        self.trajectory = [] # includes agent's trajectory every second. 
        self.trajectory_rounds = [] # includes agent's trajectory every second. 
        self.completed_tawaaf = False
        self.assigned_end_point = None
        self.tawaaf_start_time = start_time
        self.tawaaf_end_time = None
        self.next_position = None
        # Since, sometimes the round update is erroneous, we use 2 lines to decide updates. 
        # line 1 angle at which the agent gets ready for update. 
        self.ready_for_update_rounds = False # signal to be ready for update. 
        self.done_update_rounds = False # signal to be ready for update. 
        # angle at line 1. 
        x0,y0 = 700//5 - 720//5, 656//5-720//5 # it is middle between Yemeni corner and black stone. closer to Yemeni corner. 
        self.brace_for_update_agnle = np.arctan2(y0 , x0 ) 
        x0,y0 = 876//5 - 720//5, 715//5-720//5 # it is middle between Yemeni corner and black stone. closer to Yemeni corner. 
        self.slowing_ends = np.arctan2(y0 , x0 ) 
        # angle at starting line. at which we update rounds and make self.ready_for_update_rounds false. 
        # self.model.angle_at_starting_line = # np.arctan2(y0 - cy, x0 - cx)

        # normal guy go as normal and slow guy, reduces his speed to halv his speed with prob of 40%
        self.slow_at_start = slow_at_start
        # self.slow_at_start = random.choice(['slow','slow','slow','slow','slow','normal','normal','normal','normal','normal'])
        self.walking_style = walking_style
        self.get_closer_to_Kaaba = get_closer_to_Kaaba
        # self.get_closer_to_Kaaba = random.choice([True, True, True, True, True, False, False, False, False, False])
        self.d1 = d1
        self.d2 = d2
        
    
    def get_best_move_pos(self, best_pos, positions_dict):
        # firstly remove positions that have infinite resistance. 
        # possible_positions_dict = {k:v for k,v in positions_dict.items() if not ((p_pos in self.trajectory[-20:]) or (p_pos == self.pos))}
        
        best_score = 0
        for p_pos, prob_pos in positions_dict.items():
            resistance = float("inf") if ((p_pos in self.trajectory[-20:]) or (p_pos == self.pos)) else self.model.can_place_agent(self, p_pos)
            score = prob_pos / resistance
            if score > best_score:
                best_pos, best_score = p_pos, score
                
        return best_pos

    def get_steps_to_move(self):
        # if very slow: walks 1 step in 2 seconds
        # if slow: walks 1 step in 1 second. 
        # if normal: walks 2 step in 1 second.
        numb_steps = None
        if self.walking_style == "normal":
            numb_steps = 2
        elif self.walking_style == "slow":
            numb_steps = 1
        else:
            # on average takes a step in 2 seconds
            numb_steps = random.choice([0,1])

        # slows at Hajr e Aswad corner. 
        # get angle of the pilgrim. 
        x,y = self.pos
        angle = np.arctan2(y-720//5, x - 720//5)
        # if the pilgrim is in slowing zone and is slow. 
        if (self.brace_for_update_agnle < angle < self.slowing_ends) and (self.slow_at_start == "slow"):
            # normal guy go as normal and slow guy, reduces his speed to halv his speed with prob of 40%
            if numb_steps == 2:
                numb_steps = 1
            elif numb_steps == 1: # effectively halve his speed. 
                numb_steps = 1 if random.random() < 0.5 else 0
            else: # effectively halve his speed. 
                numb_steps = 0
                
        return numb_steps
        
    def get_circular_step_position(self):
        """
        It finds the position that the agent can be moved in one iteraton. 
        """
        best_pos = self.pos
        # we can iterate until maximum distance per second is achieved. 
        # second because our time steps are have a unit of second. 
        numb_steps = self.get_steps_to_move()
        for _ in range(numb_steps): # max two cells. 
            # get oissubke oisutuibm oruiruty and if the region should be updated. 
            x_pos, y_pos = best_pos
            pos_resistance = self.model.resistance_scores[x_pos, y_pos]
            if 0 <= pos_resistance <= self.d1: # 7 for stable. 
                signal = 'close'
            elif self.d1 < pos_resistance <= self.d2 : # 7 to 16 is stable for now. 
                signal = 'forward'
            else:
                signal = 'away'
            # if agent not started the Tawaaf, we make his signal close. 
            if ((self.rounds_completed == -1) and (signal =='forward') and (random.random() > 0.5)): 
                signal = 'close'
            # if agent not started the Tawaaf, we make his signal forward. 
            if ((self.rounds_completed == -1) and (signal =='away') and (random.random() > 0.5)): 
                signal = 'forward'

            # catering to pilgrims who want closer to Kaaba. 
            # if agent not started the Tawaaf, we make his signal forward. 
            if ( self.get_closer_to_Kaaba and (signal =='away') and (random.random() > 0.5)): 
                signal = 'forward'
            # if agent not started the Tawaaf, we make his signal forward. 
            if ( self.get_closer_to_Kaaba and (signal =='forward') and (random.random() > 0.5)): 
                signal = 'close'
            if len(set(self.trajectory[-60:])) < 5:
                if signal=='close':
                    signal='forward'
                elif signal == 'forward':
                    signal = 'away'
                
                
            if (best_pos, signal) not in self.model.move_cache:
                # print(best_pos, signal)
                actual_center = (720//5,720//5)
                positions = get_next_moves(actual_center, best_pos, signal) # you always get positions for the center. 
                self.model.move_cache[(best_pos, signal)] = calculate_relative_frequency( positions)

            positions_dict = self.model.move_cache[(best_pos, signal)]
            
            best_pos = self.get_best_move_pos(best_pos, positions_dict)
            if signal == 'away':
                best_pos = self.get_low_density_position()
                
                        
        return best_pos # new position is same as current position if agent cannot be moved to new position

    def get_low_density_position(self):
        pos = self.pos
        n_pos = get_neighbor_positions(pos)
        resistances = [self.model.can_place_agent(self, p) for p in n_pos]
        min_resistance = min(resistances)
        #print('pos',pos)
        #print('neighbor', n_pos)
        #print('resistance', resistances)
        min_res_pos = []
        for r,p in zip(resistances, n_pos):
            if r == min_resistance:
                min_res_pos.append(p)
        result = random.choice(min_res_pos)
        # print('res',result)
        
        return result

    
        
        
        

    def head_to_end_point(self):
        # Move to a random end point
        if self.assigned_end_point is None:
            self.assigned_end_point = random.choice(list(self.model.end_points))

        best_pos = self.pos
        numb_steps = self.get_steps_to_move()
        for _ in range(numb_steps): # max two cells. 
            # (133, 155, 131, 156)

            positions = get_closer_moves(self.assigned_end_point, best_pos)
            # restrict pilgrim who have completed Tawaaf not to go beyond the wall. 
            # add some margins.... in y from 156 and x from 155.
            # positions = [(x,y) for x,y in positions if (not y>160) and (not x< 150) ]
            # positions = [(x,y) for x,y in positions if (not y>160)]
            

            positions_dict = calculate_relative_frequency( positions)

            best_pos = self.get_best_move_pos(best_pos, positions_dict)

        return best_pos

    def find_next_step_position(self):
        """
        Just finds and return a position on which agent has to be moved. 
        """
        if self.completed_tawaaf: 
            return
        if self.rounds_completed < 7:
            # print("1",self.pos)
            next_move = self.get_circular_step_position()
            # print("2",next_move)
        else:
            # next_move = self.get_circular_step_position()
            next_move = self.head_to_end_point()

        self.next_position = next_move
        # print("3",self.next_position)


    def move(self):
        """
        It implements the move in one step. 
        """
        # priority. 
        # priority (closeness) diagonal, straight, away diagonal, same scale close, same scale away. 
        if not self.completed_tawaaf:
            c_pos = self.pos
            # print("4",c_pos)
            # print('5',self.next_position)
            # Move agent to the next position. 
            # Some agents may have same next_position; and hence the one who moves first gets it; the others are denied
            self.model.move_agent(self, self.next_position)
            self.trajectory.append(self.pos) # current and last position may be same because could not be moved. 
            self.trajectory_rounds.append(self.rounds_completed) # current and last position may be same because could not be moved. 
            # if the agent is proceeding to exit, i.e., 
            # self.assigned_end_point means agent completed Tawaaf and end point is assigned. 
            # len(self.trajectory) > 5 and len(set(self.trajectory)) == 1, means agent is unable to move for the last 5 iterations. 
            if (self.assigned_end_point and (len(self.trajectory) > 5) and (len(set(self.trajectory)) == 1)):
                # assign the nearest end point. We expect it to solve the blockage problem whereby agents get stuck near the end points. 
                self.assigned_end_point = nearest_neighbor(self.model.end_points, self.pos)   

            
            self.next_position = None
            # print("6",self.pos)
            
            self.update_rounds(c_pos)
            completed = self.tawaaf_status()
            if self.completed_tawaaf:
                return

    



    def update_rounds(self, last_position):
        # get the current angle of the agent. 
        x,y = self.pos
        angle = np.arctan2(y-720//5, x - 720//5)
        # agent ready for round update. 
        if self.ready_for_update_rounds:
            if (angle > self.model.angle_at_starting_line) and (not self.done_update_rounds): # moved beyond the starting line. 
                self.rounds_completed += 1 # updates the round. 
                self.ready_for_update_rounds = False
                self.done_update_rounds = True
        else: # not ready for round update. 
            if angle > 0:
                self.done_update_rounds = False
            # if it is between the reference and first line. i.e., ready for update. 
            if self.brace_for_update_agnle < angle < self.model.angle_at_starting_line: 
                self.ready_for_update_rounds = True # ready for update. 
                

    def tawaaf_status(self):
        if self.pos in self.model.end_points: 
            # print("an end point",self.pos)
            self.model.remove_agent(self) # kill the agent
            self.completed_tawaaf = True # designate tawaaf to be completed. 
    

if __name__ == "__main__":
    # Example of usage
    cache = {}
    for pos in get_next_moves(center, position, cache=cache):
        print(pos)



