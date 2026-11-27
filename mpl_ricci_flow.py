
import networkx as nx
import numpy as np
import time
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import matplotlib.animation as animation
from matplotlib.colors import TwoSlopeNorm

class RicciFlowWidget:
    def __init__(self, G, pos, epsilon=0.1):
        self.G = G
        self.L = nx.laplacian_matrix(G, weight="weight").toarray()
        self.pos = pos
        self.epsilon = epsilon
        self.num_nodes = G.number_of_nodes()

        for e in G.edges():
            if "length" in G.edges[e[0], e[1]].keys():
                pass
            else:
                G.edges[e[0], e[1]]["length"] = 1
            
        self.edge_resistance = {}
        self.edge_curvature = {}
        # node_weights = "resistance curvature" after Derviendt and Lambiotte
        self.node_weights = np.array(
            [1 for _ in G.nodes()]
        )
        # self.edge_weights = np.array(
        #     [1 for _ in G.edges()]
        # )
        self.iter_count = 1
        self.compute_resistance_curvature()

        self.ax = None
        self.drawn_nodes = None
        self.drawn_labels = None
        self.cmap = plt.cm.bwr

    def compute_resistance_curvature(self):
        """resistance matrix"""
        G = self.G
        # update Laplacian ("weight" is maintained as 1/"length" throughout
        # this class, i.e. it already holds the conductances)
        self.L = nx.laplacian_matrix(G, weight="weight").toarray()
        # All-pairs resistance distance from the Laplacian pseudoinverse:
        # Omega[i,j] = Linv[i,i] + Linv[j,j] - 2*Linv[i,j]. Equivalent to
        # calling nx.resistance_distance(G, u, v, weight="length") for every
        # pair of nodes, but without recomputing a fresh pseudoinverse of a
        # copied graph on each of the O(n^2) calls.
        Linv = np.linalg.pinv(self.L, hermitian=True)
        diag = np.diag(Linv)
        # resistance distance matrix
        self.Omega = diag[:, None] + diag[None, :] - 2 * Linv
        self.two_tau = 1/2 * np.matmul(
            self.Omega, np.matmul(self.L, self.Omega))[0, 0]
        # "kappa" is node curvature
        self.kappa = np.matmul(
            np.linalg.inv(self.Omega),
            np.ones((self.num_nodes, 1)) * self.two_tau)
        # node_weights = "resistance curvature" after Derviendt and Lambiotte
        self.node_weights = self.kappa.flatten()
        # add resistance attribute to edges
        for e in G.edges():
            self.edge_resistance[e] = self.Omega[e[0], e[1]]
            self.edge_curvature[e] = (
                1 / G.degree[e[0]] + 1 / G.degree[e[1]] 
                - self.edge_resistance[e] / G.edges[e[0], e[1]]["length"]
            )
            # add curvature attribute to edges
            G.edges[e[0], e[1]]["resistance"] = self.Omega[e[0], e[1]]
            G.edges[e[0], e[1]]["curvature"] = self.edge_curvature[e]

    def ricci_flow_step(self):
        G = self.G
        # update lengths according to Ricci flow
        self.iter_count += 1
        # print("button pressed; count=", self.iter_count)
        # compute gradient using curvature, update length 
        for e in G.edges():
            curv = G.edges[e[0], e[1]]["curvature"]
            new_length = G.edges[e[0], e[1]]["length"]
            new_length += - self.epsilon * curv
            if new_length < 0.01: # community-detection parameter, to investigate
                new_length = 0.01
            # new_length += - self.epsilon * curv * length
            G.edges[e[0], e[1]]["length"] = new_length
            G.edges[e[0], e[1]]["weight"] = 1 / new_length
        # update curvatures
        self.compute_resistance_curvature()

    def save_animation(self):
        fig, ax = plt.subplots()
        x = np.arange(0, 2*np.pi, 0.01)
        line, = ax.plot(x, np.sin(x))

        def animate(i):
            line.set_ydata(np.sin(x + i/100))
            return line,

        ani = animation.FuncAnimation(fig, animate, frames=200, interval=20, blit=True)

        # Ensure you have Pillow installed: pip install Pillow
        writergif = animation.PillowWriter(fps=30)
        ani.save('animation.gif', writer=writergif)
        pass

    def animate(self):
        G = self.G
        fig, ax = plt.subplots()
        self.ax = ax
        fig.set_size_inches(8, 8)
        
        e_label_dict = {
            e: np.around(G.edges[e[0], e[1]]["length"], decimals=2) 
            for e in G.edges()
        }
        # Draw graph, warm-started from the layout passed into the
        # constructor so later frames (which also warm-start from the
        # previous frame's layout) evolve continuously from here
        pos = nx.spring_layout(G, pos=self.pos, seed=1)
        self.pos = pos
        self.drawn_nodes = nx.draw_networkx_nodes(
            G, pos, ax=self.ax,
            node_color=[-self.node_weights[v] for v in G.nodes()],
            edgecolors="black",
            cmap=self.cmap,
            vmin=-0.5,
            vmax=0.5)
        # draw edges and color edges
        self.drawn_edges_color = nx.draw_networkx_edges(
            G, pos, ax=self.ax,
            width=6,
            edge_color=[-self.edge_curvature[e] for e in G.edges()],
            edge_cmap=self.cmap,
            edge_vmin=-0.5,
            edge_vmax=0.5,
        )
        self.drawn_edges = nx.draw_networkx_edges(
            G, pos, ax=self.ax,
        )
        # drawn_labels is a dict whose values are ax.text() objects
        # self.drawn_labels = nx.draw_networkx_labels(
        #     G, pos, ax=self.ax, labels=n_labels)
        # draw edge weights over edges
        self.edge_labels = nx.draw_networkx_edge_labels(
            G, pos, 
            ax=self.ax, 
            edge_labels=e_label_dict,
        )
        # show iteration count
        props = dict(alpha=0.5)
        self.count_box = ax.text(
            0.05, -0.07, 
            f"Iteration: {self.iter_count}", 
            transform=ax.transAxes, 
            fontsize=14,
            verticalalignment='top', 
            bbox=props)
        
        ani = animation.FuncAnimation(
            fig, self.animate_next, interval=30, save_count=30,
        )
        plt.show()
        

    def draw(self):
        G = self.G
        fig, ax = plt.subplots()
        self.ax = ax
        fig.set_size_inches(8, 8)
        fig.subplots_adjust(right=0.85)
        # Create a `matplotlib.widgets.Button` to increment
        ax_button = fig.add_axes([0.6, 0.025, 0.3, 0.04])
        self.button = Button(
            ax_button, 'Increment', hovercolor='0.975')
        # Make graph options
        n_labels = {
            v : str(np.around(self.node_weights[v], decimals=2)) + "\n\n" 
            for v in G.nodes()
        }
        e_label_dict = {
            e: np.around(G.edges[e[0], e[1]]["length"], decimals=2) 
            for e in G.edges()
        }
        # Draw graph, warm-started from the layout passed into the
        # constructor so later frames evolve continuously from here
        pos = nx.spring_layout(G, pos=self.pos, seed=1)
        self.pos = pos
        self.drawn_nodes = nx.draw_networkx_nodes(
            G, pos, ax=self.ax,
            node_color=[-self.node_weights[v] for v in G.nodes()],
            cmap=self.cmap,
            vmin=-0.5,
            vmax=0.5)
        # draw edges and color edges
        self.drawn_edges_color = nx.draw_networkx_edges(
            G, pos, ax=self.ax,
            width=6,
            edge_color=[-self.edge_curvature[e] for e in G.edges()],
            edge_cmap=self.cmap,
            edge_vmin=-0.5,
            edge_vmax=0.5
        )
        self.drawn_edges = nx.draw_networkx_edges(
            G, pos, ax=self.ax,
        )
        # drawn_labels is a dict whose values are ax.text() objects
        # self.drawn_labels = nx.draw_networkx_labels(
        #     G, pos, ax=self.ax, labels=n_labels)
        # draw edge weights over edges
        self.edge_labels = nx.draw_networkx_edge_labels(
            G, pos, 
            ax=self.ax, 
            edge_labels=e_label_dict
        )
        # show iteration count
        props = dict(alpha=0.5)
        self.count_box = ax.text(
            0.05, -0.07, 
            f"Iteration: {self.iter_count}", 
            transform=ax.transAxes, 
            fontsize=14,
            verticalalignment='top', 
            bbox=props)

    def animate_next(self, i):
        # update lengths according to Ricci flow
        self.on_press(None)
        # self.draw_update()
        # print("i=", i)
        print("self.iter_count=", self.iter_count)

        time.sleep(0.2)

    def draw_update(self):
        G = self.G
        # update labels to reflect changed length
        n_label_dict = {
            v : np.around(self.node_weights[v], decimals=2)
            for v in G.nodes()
        }
        # for v in G.nodes():
        #     t = self.drawn_labels[v]
        #     t.set_text(str(n_label_dict[v]) + "\n\n" )
        e_label_dict = {
            e: np.around(G.edges[e[0], e[1]]["length"], decimals=2) 
            for e in G.edges()
        }
        for e in G.edges():
            t = self.edge_labels[e]
            t.set_text(str(e_label_dict[e]))
        # update layout, warm-started from the previous frame's positions
        # so the graph settles smoothly instead of jumping to an
        # independent fresh layout every frame
        pos = nx.spring_layout(G, pos=self.pos, seed=1)
        self.pos = pos
        self.drawn_nodes.set_offsets(
            [list(x) for x in pos.values()]
        )
        self.drawn_nodes.set(
            color=[self.cmap(0.5 -self.node_weights[v]) for v in G.nodes()],
            edgecolor="black"
        )
        # for v in G.nodes():
        #     t = self.drawn_labels[v]
        #     t.set_position(pos[v])
        self.drawn_edges_color.set_segments(
            [[pos[e[0]], pos[e[1]]] for e in G.edges()]
        )
        self.drawn_edges_color.set_color(
            [self.cmap(0.5-self.edge_curvature[e]) for e in G.edges()]
        )
        self.drawn_edges.set_segments(
            [[pos[e[0]], pos[e[1]]] for e in G.edges()]
        )
        for e in G.edges():
            t = self.edge_labels[e]
            # networkx's CurvedArrowText recomputes its own position and
            # rotation from `t.arrow` on every draw, overriding any manual
            # set_position()/set_rotation() calls. So the underlying
            # FancyArrowPatch endpoints must be updated instead.
            if hasattr(t, "arrow"):
                t.arrow.set_positions(pos[e[0]], pos[e[1]])
            else:
                x1, y1 = pos[e[0]]
                x2, y2 = pos[e[1]]
                avg_pos = [0.5 * (x1 + x2), 0.5 * (y1 + y2)]
                t.set_position(avg_pos)
                # `angle` computation taken from networkx source code
                angle = np.arctan2(y2 - y1, x2 - x1) / (2.0 * np.pi) * 360
                # make label orientation "right-side-up"
                if angle > 90:
                    angle -= 180
                if angle < -90:
                    angle += 180
                t.set_rotation(angle)
        # nx.draw_networkx_edges(G, pos, ax=self.ax)
        # drawn_labels is a dict whose values are ax.text() objects
        '''update node colors''' 
        
        self.count_box.set_text(f"Iteration: {self.iter_count}")
        self.ax.set_xlim(
            -0.2 + min(pos[v][0] for v in G.nodes()), 
            0.2 + max(pos[v][0] for v in G.nodes())
        )
        self.ax.set_ylim(
            -0.2 + min(pos[v][1] for v in G.nodes()), 
            0.2 + max(pos[v][1] for v in G.nodes())
        )
        # draw_idle() merely requests a redraw at the next idle moment,
        # rather than forcing an immediate synchronous one: when running
        # under animate()'s FuncAnimation, which already schedules its own
        # draw_idle() after this callback returns, this avoids rendering
        # the frame twice; for the button-driven draw()/connect() path
        # (no FuncAnimation) it's still the correct way to request a redraw.
        self.ax.figure.canvas.draw_idle()

    def connect(self):
        """Connect to all the events we need."""
        self.cidbutton = self.button.on_clicked(self.on_press)

    def on_press_animate(self):
        self.on_press(None)
    
    def on_press(self, event):
        # update lengths according to Ricci flow
        self.ricci_flow_step()
        # update labels to reflect changed curvature
        self.draw_update()

    def disconnect(self):
        """Disconnect all callbacks."""

if __name__ ==  "__main__":

    # G = nx.path_graph(6)
    # G = nx.cycle_graph(7)
    # G = nx.grid_graph([2,5])

    # G = nx.bull_graph()
    # G = nx.frucht_graph()
    # G = nx.barbell_graph(4, 0)
    # G = nx.diamond_graph()
    # G = nx.karate_club_graph()
    
    # tree graph
    # G = nx.Graph(); G.add_edges_from([(0,1),(1,2),(1,3),(3,4),(3,5),(5,6)])

    # barbell-like graph
    G = nx.Graph(); G.add_edges_from([
            (0,1),(1,2),(0,3),(3,2),(1,3),(0,4),(4,2),(4,9),
            (5,6),(6,7),(5,8),(8,7),(6,8),(5,9),(9,7)
    ])

    # uneven cycle
    # G = nx.Graph(); G.add_weighted_edges_from([
    #     (0,1, 1), (1,2, 1), (2,0, 5)
    # ], weight="length")

    # pillow graph
    # G = nx.Graph(); G.add_weighted_edges_from([
    #     (0,1, 1), (1,2, 1), (0,3, 1), (3,2, 1), 
    #     (4,5, 1), (5,6, 1), (4,7, 1), (7,6, 1), 
    #     (0,8, 0.5), (8,4, 0.5), (2,9, 0.5), (9,6, 0.5)],
    #     weight="length"
    # )

    # triangular prism
    # G = nx.Graph(); G.add_weighted_edges_from([
    #     (0,1, 1), (1,2, 1), (2,0, 0.1), (3,4, 1), (4,5, 1), (5,3, 0.1), 
    #     (0,3, 1), (1,4, 1), (2,5, 1)
    # ], weight="length")

    G = nx.Graph(); G.add_edges_from([
        (0,1), (1,2), (2,0), (0,3), (3,4), (4,0), (1,5), (5,6), (6,1)
    ])

    # change node names to integers
    mapping = {e : i for i, e in enumerate(G.nodes())}
    G = nx.relabel_nodes(G, mapping)
    # for (i, e) in enumerate(G.edges()):
    #     G.edges[e[0], e[1]]["length"] = 1 + i % 1
    #     G.edges[e[0], e[1]]["weight"] = 1.0 / (1 + i % 1)
    pos = nx.spring_layout(G, seed=932861)

    widget = RicciFlowWidget(G, pos, epsilon=0.04)
    # widget.draw()
    # widget.connect()
    # plt.show()

    widget.animate()

