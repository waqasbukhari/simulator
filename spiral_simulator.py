import random
from time import time
from concurrent.futures import ThreadPoolExecutor
from visualization import gen_density_plot
from spiral_pilgrim import SpiralPilgrimAgent
from visualization import SimulationVisualization, gen_density_plot

def initialize_agents(model, n_agents, d1,d2, agents_diversity, exp_name):
    agents = []
    resistances = {}
    resistances[0] = model.resistance_scores
    max_retries = 100
    for _ in range(n_agents):
        # here all the agents start at 0
        new_agent = SpiralPilgrimAgent(len(agents), model, 0, 
                                 random.choice(agents_diversity['pilgrim_walking_style']), 
                                 random.choice(agents_diversity['slow_at_start_options']),  
                                 random.choice(agents_diversity['get_closer_to_Kaaba_options']), 
                                 d1, d2)
        placed = False
        retries = 0
        while not placed and retries < max_retries:
            # last, we had range(7)
            new_agent.rounds_completed = random.choice(list(range(1,6)))
            new_agent.proper_started = False
            tmp_pos = ( random.choice(list(range(289))), random.choice(list(range(289))) )
            placed = model.place_agent(new_agent, tmp_pos)   
            retries += 1
        if not placed:
            print(f"Agent {len(agents)} failed to be placed after {max_retries} attempts. Stopping further placements.")
            model.update_resistance(agents)
            break

        new_agent.trajectory.append(new_agent.pos)
        new_agent.trajectory_rounds.append(new_agent.rounds_completed)
        agents.append(new_agent)

    model.update_resistance(agents)
    return agents, resistances

def get_next_move(agent):
    agent.find_next_step_position()

def run_simulator(model, n_agents, agents, terminated_agents, agents_diversity, resistances, d1,d2, numb_iter=121, show_progress_interval = 60):
    init_start_points = [l[0] for l in model.lanes]
    # terminated_agents = []
    active_agents_list_per_minute = []
    inactive_agents_list_per_minute = []
    current_active_agents_less = 0
    current_inactive_agents_less = 0
    exit_data = {}
    c_time = time()
    for t in range(len(resistances), numb_iter):
        resistances[t] = model.resistance_scores
        if t and (t%show_progress_interval == 0):
            print("Iterations (simulation seconds): {:3.0f}".format(t))
            print("Active agents:", len(agents))
            print("Inactive agents:", len(terminated_agents))
            active_agents_list_per_minute.append(len(agents))
            inactive_agents_list_per_minute.append(len(terminated_agents))
            print("Time elapsed: {:3.2f}".format(time() - c_time))
            print("Average time per simulation second: {:3.2f}".format((time() - c_time)/t))
            print("{} of {} Agents in round {}".format(len([agent for agent in agents if agent.rounds_completed==-1]), len(agents),-1))
            print("{} of {} Agents in round {}".format(len([agent for agent in agents if agent.rounds_completed==0]), len(agents),0))
            print("{} of {} Agents in round {}".format(len([agent for agent in agents if agent.rounds_completed==1]), len(agents),1))
            print("{} of {} Agents in round {}".format(len([agent for agent in agents if agent.rounds_completed==2]), len(agents),2))
            print("{} of {} Agents in round {}".format(len([agent for agent in agents if agent.rounds_completed==3]), len(agents),3))
            print("{} of {} Agents in round {}".format(len([agent for agent in agents if agent.rounds_completed==4]), len(agents),4))
            print("{} of {} Agents in round {}".format(len([agent for agent in agents if agent.rounds_completed==5]), len(agents),5))
            print("{} of {} Agents in round {}".format(len([agent for agent in agents if agent.rounds_completed==6]), len(agents),6))
            print("{} of {} Agents in round {}".format(len([agent for agent in agents if agent.rounds_completed==7]), len(agents),7))
            # locations. 
            print()
            print("{} of {} Agents in lane".format(len([agent for agent in agents if agent.is_in_lane]), len(agents)))
            print("{} of {} Agents in between".format(len([agent for agent in agents if (not agent.is_in_lane) and (not agent.is_on_bridge)]), len(agents)))
            print("{} of {} Agents on bridge".format(len([agent for agent in agents if agent.is_on_bridge]), len(agents)))
            # gen_density_plot(resistances, t)
            print()
            # display snapshot. 
            if len(active_agents_list_per_minute) > 5:
                current_active_agents, last_active_agents = active_agents_list_per_minute[-1], active_agents_list_per_minute[-2]
                current_inactive_agents, last_inactive_agents = inactive_agents_list_per_minute[-1] - inactive_agents_list_per_minute[-2], inactive_agents_list_per_minute[-2] - inactive_agents_list_per_minute[-3]
                print("current and last active agents",current_active_agents, last_active_agents)
                print("current and last inactive agents",current_inactive_agents, last_inactive_agents)
                print("last 3 inactivate agents list", inactive_agents_list_per_minute[-3:])
                current_active_agents_less += 1 if current_active_agents <= last_active_agents else 0
                current_inactive_agents_less += 1 if ( current_inactive_agents) and (current_inactive_agents <= last_inactive_agents) else 0
                print("current active agnets less, current inactive agnets less",current_active_agents_less, current_inactive_agents_less)
                
            tawaaf_animator = SimulationVisualization(agents + terminated_agents, len(resistances), list(model.obstacles),[])
            tawaaf_animator.agent_flow_snap_t(t-1)
            exit_data[t] = {'total_terminated_agents':len(terminated_agents)}
            print()

        current_inactive_agents_less = 0 if current_active_agents_less==0 else current_inactive_agents_less

        if (current_active_agents_less > 4) and (current_inactive_agents_less > 4):
            break;


        with ThreadPoolExecutor() as executor:
            futures = [executor.submit(get_next_move, agent) for agent in agents]

        for agent in agents:
            try:
                agent.move()
            except:
                print(agent.trajectory[-10:], agent.is_in_lane, agent.is_on_bridge, agent.pos, agent.next_position)
                print("agnet could not be moved. ", agent.find_next_step_position(), agent.get_circular_step_position())
                senkse
            
        for agent in agents:
            if agent.completed_tawaaf:
                agent.tawaaf_end_time = t
                terminated_agents.append(agent)


        agents = [agent for agent in agents if agent not in terminated_agents]
        agents_born = n_agents - len(agents) # int(32*random.random())
        max_retries = 10
        for _ in range(agents_born):
            new_agent = SpiralPilgrimAgent(len(agents) + len(terminated_agents), model, t, 
                                     random.choice(agents_diversity['pilgrim_walking_style']), 
                                     random.choice(agents_diversity['slow_at_start_options']),  
                                     random.choice(agents_diversity['get_closer_to_Kaaba_options']), 
                                     d1,d2)
            placed = False
            retries = 0
            while not placed and retries < max_retries:
                if len(set(agents_diversity['pilgrim_walking_style'])) > 1:
                    walking_style = new_agent.walking_style
                    if walking_style == 'normal' :
                        start_pos = random.choice(init_start_points[3:])
                    elif walking_style == 'slow':
                        start_pos = random.choice(init_start_points[:3] )
                else:
                    start_pos = random.choice(init_start_points)
                    
                placed = model.place_agent(new_agent, start_pos)   
                retries += 1

            if not placed:
                #print(f"Agents {len(agents)} failed to be placed after {max_retries} attempts. Stopping further placements.")
                model.update_resistance(agents)
                break
                
            new_agent.trajectory.append(new_agent.pos)
            new_agent.trajectory_rounds.append(new_agent.rounds_completed)
            agents.append(new_agent)

        model.update_resistance(agents)

    return n_agents, agents, terminated_agents, resistances, exit_data