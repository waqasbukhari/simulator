import random
from mesa import Agent
import numpy as np
from tools import euclidean_distance, nearest_neighbor
from collections import Counter
from grid import get_neighbor_positions
from pilgrim import PilgrimAgent, get_closer_moves,calculate_relative_frequency, get_next_moves




class SpiralPilgrimAgent(PilgrimAgent):
    def __init__(self, unique_id, model, start_time, walking_style, slow_at_start, get_closer_to_Kaaba, d1, d2):
        # Call parent constructor
        super().__init__(unique_id, model, start_time, walking_style, slow_at_start, get_closer_to_Kaaba, d1, d2)
        self.is_in_lane = True
        self.is_on_bridge = False

    def get_bridge_step_position(self):
        # print("agent", self.unique_id)
        
        #print("agent {} got on the bridge. ".format(self.unique_id))
        best_pos = self.pos
        # get the lane information. 
        lane_numb, lane_index = self.model.position_to_bridge_lane_info[self.pos]
        # print("bridge",lane_numb, lane_index)
        # we can iterate until maximum distance per second is achieved. 
        # second because our time steps are have a unit of second. 
        numb_steps = self.get_steps_to_move()
        # numb_steps can be 0, 1 or 2.  
        # position 1 step ahead. 
        if numb_steps > 0: # if 0, return current position. 
            if lane_index+1 < len(self.model.bridge_lanes[lane_numb]):
                # if there is an agent at this position. 
                pos_1_step_ahead = self.model.bridge_lanes[lane_numb][lane_index+1]
                if self.model.agents_on_bridge[pos_1_step_ahead] is not None:
                    # print("someone at 1 step ahead. ", self.model.agents_on_bridge[pos_1_step_ahead].unique_id)
                    return best_pos # agent need to remain in his position. 
                if numb_steps == 1:
                    best_pos = pos_1_step_ahead
                else: 
                    # if there is no agent 1-step from current agent, you can move agent by 2 steps. 
                    # since this agent is on the bridge, his position can coincide 
                    if lane_index+2 < len(self.model.bridge_lanes[lane_numb]):
                        pos_2_step_ahead = self.model.bridge_lanes[lane_numb][lane_index+2]
                        if self.model.agents_on_bridge[pos_2_step_ahead] is not None:
                            # print("someone at 2 step ahead. ", pos_2_step_ahead)
                            return pos_1_step_ahead
                        else:
                            best_pos = pos_2_step_ahead
                    else: 
                        return pos_1_step_ahead

        return best_pos # new position is same as current position if agent cannot be moved to new position

    def switch_lane(self, pos):
        return pos
        # agent is at pos and is considering lane switch. 
        # print("considering lane switch")
        # print("switching pos", pos)
        switch_pos = pos
        nearest_neighbors = self.model.lane_neighbros[pos]
        for neighbor in nearest_neighbors:
            # print("neighbor",neighbor)
            lane_numb, lane_index = self.model.position_to_lane_info[neighbor]
            # print("lane, index",lane_numb, lane_index)
            for idx in range(lane_index, lane_index+3):
                if (idx < len(self.model.lanes[lane_numb]) ) and (self.model.can_place_agent(self, self.model.lanes[lane_numb][idx]) < float("inf")):
                    switch_pos = self.model.lanes[lane_numb][lane_index]

        # print("switched pos",switch_pos)
        # print()
        return switch_pos
            

    def get_lane_step_position(self):
        """
        It finds the position that the agent can be moved in one iteraton. 
        """
        # print(self.pos)
        # current position. 
        best_pos = self.pos
        numb_steps = self.get_steps_to_move()
        # numb_steps can be 0, 1 or 2.  
        # position 1 step ahead. 
        if not numb_steps > 0: # if 0, return current position. 
            return best_pos
            
        # get the lane information. 
        lane_numb, lane_index = self.model.position_to_lane_info[self.pos]
        if lane_index+1 < len(self.model.lanes[lane_numb]):
            best_pos = self.model.lanes[lane_numb][lane_index+1]
            if not self.model.can_place_agent(self, best_pos) < float("inf"):
                best_pos = self.switch_lane(self.model.lanes[lane_numb][lane_index])

        if numb_steps == 1:
            return best_pos

        lane_numb, lane_index = self.model.position_to_lane_info[self.pos]
        if lane_index+1 < len(self.model.lanes[lane_numb]):
            best_pos = self.model.lanes[lane_numb][lane_index+1]
            if not self.model.can_place_agent(self, best_pos) < float("inf"):
                best_pos = self.switch_lane(self.model.lanes[lane_numb][lane_index])

        if numb_steps == 2:
            return best_pos
        # print("leaving.",best_pos)
        
        return best_pos # new position is same as current position if agent cannot be moved to new position

    def move(self):
        """
        It implements the move in one step. 
        """
        # 
        # if (self.next_position is None) or (self.pos is None):
            # print(self.trajectory[-10:])
        if self.is_on_bridge: 
            # print("moving", self.pos, self.next_position)
            # print("agent", self.unique_id, "on bridge", self.pos, self.next_position)
            c_pos = self.pos
            f_pos = self.next_position
            # print('positions', self.pos, f_pos)
            self.model.agents_on_bridge[f_pos] = self
            self.model.agents_on_bridge[c_pos] = None
            self.pos = f_pos
            # print('updated pos', self.pos, f_pos)
            
            self.trajectory.append(self.pos) # current and last position may be same because could not be moved. 
            self.trajectory_rounds.append(self.rounds_completed) # current and last position may be same because could not be moved. 
            
            self.next_position = None
            # it should get the round update that would happen once. 
            self.update_rounds(c_pos)

            # check if agent reached end point. 
            if self.pos in self.model.end_points:
                self.completed_tawaaf = True
                self.model.agents_on_bridge[self.pos] = None
            # print("moved", self.pos, self.next_position)
            # print("agent", self.unique_id, "was on bridge", self.pos)
            return
        
        if self.is_in_lane:
            # print("agent", self.unique_id, "not on bridge", self.pos,  self.next_position)
            c_pos = self.pos
            # Some agents may have same next_position; and hence the one who moves first gets it; the others are denied
            
            # print(self.model.out_of_bounds(self.next_position) , self.model.is_obstacle(self.next_position) , not self.model.is_cell_empty(self.next_position))

            self.model.move_agent(self, self.next_position)
            self.trajectory.append(self.pos) # current and last position may be same because could not be moved. 
            self.trajectory_rounds.append(self.rounds_completed) # current and last position may be same because could not be moved. 
            
            self.next_position = None
            
            self.update_rounds(c_pos)
            # print("agent", self.unique_id, "was not on bridge", self.pos)
            # when agent reaches the lane end point, we make the signal that it is no more in lane. 
            if self.pos in self.model.lane_end_points:
                self.is_in_lane = False
                self.rounds_completed = 5
            return

        if (not self.is_in_lane) and (not self.is_on_bridge):
            # print("middle way")
            # print("agent", self.unique_id, "not on bridge", self.pos,  self.next_position)
            c_pos = self.pos
            # Some agents may have same next_position; and hence the one who moves first gets it; the others are denied
            
            # print(self.model.out_of_bounds(self.next_position) , self.model.is_obstacle(self.next_position) , not self.model.is_cell_empty(self.next_position))
            if self.next_position not in set(self.model.position_to_lane_info.keys()):
                self.model.move_agent(self, self.next_position)
                
            self.trajectory.append(self.pos) # current and last position may be same because could not be moved. 
            self.trajectory_rounds.append(self.rounds_completed) # current and last position may be same because could not be moved. 
            
            self.next_position = None
            
            self.update_rounds(c_pos)
            # print("agent", self.unique_id, "was not on bridge", self.pos)
            # when agent reaches the lane end point, we make the signal that it is no more in lane. 
            if (self.pos[1]>150) and (self.rounds_completed == 6) and (self.pos in set(self.model.position_to_bridge_lane_info.keys())):
                self.is_on_bridge = True
                old_pos = self.pos
                self.model.special_move_agent(self, (144,144))
                self.pos = old_pos
                self.rounds_completed = 6
                
            return
                    
                
        # print("moved", self.pos, self.next_position)

            

    def find_next_step_position(self):
        """
        Just finds and return a position on which agent has to be moved. 
        """
        if self.completed_tawaaf: 
            return
            
        if self.is_in_lane:
            # print("in line")
            next_move = self.get_lane_step_position()
        if (not self.is_in_lane) and (not self.is_on_bridge):
            # print("neither in line nor in bridge")
            next_move = self.get_circular_step_position()
        if self.is_on_bridge:
            # print(" in bridge")
            next_move = self.get_bridge_step_position()

        if not next_move:
            print(self.trajectory[-20:])

        # print(next_move, self.is_in_lane, self.is_on_bridge)
            
            
        self.next_position = next_move

