import matplotlib.pyplot as plt
import numpy as np
from celluloid import Camera

from IPython.display import display



color_map = {
    -1: (0.9, 0.9, 0.5),  # Pale Yellow
     0: (0.8, 0.8, 0.6),  # Light Yellow-Gray
     1: (0.7, 0.7, 0.7),  # Light Gray
     2: (0.6, 0.6, 0.9),  # Pale Blue
     3: (0.5, 0.5, 0.8),  # Light Blue-Gray
     4: (0.4, 0.4, 0.7),  # Medium Blue-Gray
     5: (0.3, 0.3, 0.5),  # Bluish Gray
     6: (0.2, 0.2, 0.3),  # Dark Blue-Gray
     7: (0.1, 0.1, 0.1),   # Dark Gray
     8: (1, 0, 0)   # Dark Gray
}
color_map = {
    -1: (0.9, 0.9, 0.9),  # Very Light Gray
     0: (0.8, 0.85, 0.7), # Pale Yellow-Green
     1: (0.7, 0.8, 0.5),  # Light Green
     2: (0.6, 0.75, 0.6), # Light Olive Green
     3: (0.5, 0.7, 0.7),  # Soft Teal
     4: (0.4, 0.6, 0.8),  # Light Blue-Gray
     5: (0.3, 0.5, 0.7),  # Medium Blue-Gray
     6: (0.2, 0.4, 0.6),  # Dark Blue-Gray
     7: (0.1, 0.3, 0.5) ,  # Dark Teal
     8: (1, 0, 0)   # Dark Gray
}

color_map = {
    -1: (0.5, 0.5, 0.5),  # Gray
     0: (0.1, 0.3, 0.5) ,  # Dark Teal
     1: (0, 0, 1),        # Blue
     2: (0, 1, 0),        # Green
     3: (1, 1, 0),        # Yellow
     4: (0, 1, 1),        # Cyan
     5: (1, 0, 1),        # Magenta
     6: (1, 0.5, 0) ,      # Orange
     7: (1, 0, 0),        # Red
     8: (1, 0, 0),        # Red
}


color_map = {
    -1: (0.5, 0.5, 0.5),  # Gray
     0: (0, 1, 1),        # Cyan
     1: (1, 1, 0),        # Yellow
     2: (1, 0, 1),        # Magenta
     3: (0, 1, 0),        # Green
     4: (1, 0.5, 0) ,      # Orange
     5: (0, 0, 0),        # Black
     6: (0, 0, 1),        # Blue
     7: (1, 0, 0),        # Red
     8: (1, 0, 0),        # Red
     9: (1, 0, 0),        # Red
     10: (1, 0, 0),        # Red
     11: (1, 0, 0),        # Red
     12: (1, 0, 0),        # Red
     13: (1, 0, 0),        # Red
     14: (1, 0, 0),        # Red
     15: (1, 0, 0),        # Red
     16: (1, 0, 0),        # Red
     17: (1, 0, 0),        # Red
     18: (1, 0, 0),        # Red
}

colors = plt.cm.rainbow(np.linspace(0, 1, 9))
color_map = {k-1:colors[k] for k in range(9)}


def gen_density_plot(resistances, idx, save_img = None):
    d_resistance = resistances[idx] # - resistances[0]# - g.resistance_template
    plt.figure(figsize=(10, 10))
    rotated_array = np.rot90(d_resistance)
    # Display the rotated array
    plt.imshow(rotated_array, cmap='nipy_spectral',origin='upper', interpolation='none')
    
    # Set the ticks to match the coordinates you want
    plt.xticks(ticks=np.arange(11), labels=np.arange(11))
    plt.yticks(ticks=np.arange(11), labels=np.arange(11))
    
    # Add a color bar to indicate the scale
    plt.colorbar()

    plt.title("Pilgrims' density and artifacts profile")
    if save_img:
        plt.savefig(save_img)
    plt.show()
    

class SimulationVisualization:
    def __init__(self, agents, simulation_time, obstacles, selected_points):
        self.agents = agents
        self.simulation_time = simulation_time
        self.obstacles = obstacles
        self.selected_points = selected_points
        
        # it stores trajectory of all agents. 
        # key is the time, and value is the list of 2-tuples; each tuple is (point, round) for an arbitrary agent. 
        trajectory_dict = {t:[] for t in range(self.simulation_time)}
        rounds_dict = {t:[] for t in range(self.simulation_time)}
        for _,agent in enumerate(agents):
            st = agent.tawaaf_start_time 
            en = agent.tawaaf_end_time
            agent_trajectory = agent.trajectory
            agent_trajectory_rounds = agent.trajectory_rounds
            # print(len(agent_trajectory), len(agent_trajectory_rounds), simulation_time)
            for i, (point, round) in enumerate(zip(agent_trajectory, agent_trajectory_rounds)):
                trajectory_dict[st+i].append(point)
                rounds_dict[st+i].append(round)

        self.trajectory_dict = trajectory_dict
        self.rounds_dict = rounds_dict
        
    def get_trajectory_at_t(self, time):
        return self.trajectory_dict[time]

    def get_trajectory_rounds_at_t(self, time):
        return self.rounds_dict[time]

    def add_obstacles(self, points, points_rounds):
        points = points + self.obstacles
        points_rounds = points_rounds + [(0,0,0)] * len(self.obstacles)

        #print(len(points), len(points_rounds))
        return points, points_rounds
        
    def agent_flow_animation(self, filepath='scatter.mp4'):
        # Initialize the figure and camera
        fig, ax = plt.subplots()
        camera = Camera(fig)
        
        # Set x and y axis limits
        ax.set_xlim(0, 1440//5)
        ax.set_ylim(0, 1440//5)
        # ax.grid(True)
        # Loop through the time steps
        selected_time = self.selected_points if len(self.selected_points) > 0 else range(self.simulation_time)
        for i in selected_time:
            # print(i)
            # Assuming `v.get_snapshot_at_t(i)` returns a list of (x, y) tuples
            points = self.get_trajectory_at_t(i)  
            points_rounds = [color_map[a] for a in self.get_trajectory_rounds_at_t(i)]
            # print(set(points_rounds))
            points, points_rounds = self.add_obstacles(points, points_rounds)
            points = np.array(points).reshape((-1,2))
            if points.shape[0]:
                # Separate x and y coordinates
                x, y = points[:, 0], points[:, 1]
                # Plot the scatter points
                ax.scatter(x, y, s=2, c=points_rounds)

            # Capture the frame
            camera.snap()
        # Generate the animation
        anim = camera.animate(blit=True)
        anim.save(filepath)

    def agent_flow_snap_t(self, t, filepath='scatter.png'):
        "get snap at time t. "
        # Initialize the figure and camera
        fig, ax = plt.subplots()
        
        # Set x and y axis limits
        ax.set_xlim(0, 1440//5)
        ax.set_ylim(0, 1440//5)
        points = self.get_trajectory_at_t(t)
        points_rounds = [color_map[a] for a in self.get_trajectory_rounds_at_t(t)]
        # print(set(points_rounds))
        points, points_rounds = self.add_obstacles(points, points_rounds)
        points = np.array(points).reshape((-1,2))
        if points.shape[0]:
            # Separate x and y coordinates
            x, y = points[:, 0], points[:, 1]
            # Plot the scatter points
            ax.scatter(x, y, s=2, c=points_rounds)
        display(fig)
        plt.close(fig)  # Close the figure after displaying to avoid duplication
