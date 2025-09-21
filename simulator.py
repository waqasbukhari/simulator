import random
from time import time
from pilgrim import PilgrimAgent
from concurrent.futures import ThreadPoolExecutor
from visualization import gen_density_plot

def get_next_move(agent):
    agent.find_next_step_position()

def initialize_agents(model, n_agents, d1,d2, agents_diversity, exp_name):
    agents = []
    resistances = {}
    resistances[0] = model.resistance_scores
    max_retries = 100
    for _ in range(n_agents):
        # here all the agents start at 0
        new_agent = PilgrimAgent(len(agents), model, 0, 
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

def run_simulator(model, n_agents, agents, agents_diversity, resistances, d1,d2, numb_iter=600, show_progress_interval = 60):
    terminated_agents = []
    exit_data = {}
    c_time = time()
    for t in range(len(resistances),numb_iter):
        resistances[t] = model.resistance_scores
        if t and (t%show_progress_interval == 0):
            print("Iterations (simulation seconds): {:3.0f}".format(t))
            print("Active agents:", len(agents))
            print("Active agents, proper started:", len([a for a in agents if a.proper_started]))
            print("Inactive agents:", len(terminated_agents))
            print("Inactive agents, proper started:", len([a for a in terminated_agents if a.proper_started]))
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
            gen_density_plot(resistances, t)
            print()
            exit_data[t] = {'total_terminated_agents':len(terminated_agents)}
            

        with ThreadPoolExecutor() as executor:
            futures = [executor.submit(get_next_move, agent) for agent in agents]

        for agent in agents:
            agent.move()
            
        for agent in agents:
            if agent.completed_tawaaf:
                agent.tawaaf_end_time = t
                terminated_agents.append(agent)

        agents = [agent for agent in agents if agent not in terminated_agents]
        agents_born = n_agents - len(agents) # int(32*random.random())
        max_retries = 10
        for _ in range(agents_born):
            new_agent = PilgrimAgent(len(agents), model, t, 
                                     random.choice(agents_diversity['pilgrim_walking_style']), 
                                     random.choice(agents_diversity['slow_at_start_options']),  
                                     random.choice(agents_diversity['get_closer_to_Kaaba_options']), 
                                     d1,d2)
            placed = False
            retries = 0
            while not placed and retries < max_retries:
                start_pos = random.choice(list(model.start_points))
                placed = model.place_agent(new_agent, start_pos)   
                retries += 1

            if not placed:
                print(f"Agents {len(agents)} failed to be placed after {max_retries} attempts. Stopping further placements.")
                model.update_resistance(agents)
                break
                
            new_agent.trajectory.append(new_agent.pos)
            new_agent.trajectory_rounds.append(new_agent.rounds_completed)
            agents.append(new_agent)

        model.update_resistance(agents)
        if len([a for a in terminated_agents if a.proper_started]) > 100: 
            break;

    return n_agents, agents, terminated_agents, resistances, exit_data



