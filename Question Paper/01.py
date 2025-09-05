# Scatter Plot
import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv(r"D:\Jupyter Notebook\CSV files\ToyotaCorolla.csv") # Replace this path and add 'r' in the beginning.

plt.figure()
plt.scatter(data['KM'], data['Doors'])
plt.title("Scatter Plot: KM vs Doors")
plt.xlabel("KM")
plt.ylabel("Doors")
plt.show()


# Hill Climbing
def hill_climbing(graph, start, goal, heuristic):
    current = start

    while current != goal:
        neighbors = graph[current]

        if not neighbors:
            print(f"No neighbors to explore from {current}. Stuck at local maxima.")
            return current

        next_node = min(neighbors, key=lambda x: heuristic[x])

        if heuristic[next_node] >= heuristic[current]:
            print(f"Reached local maxima at {current}. Stopping search.")
            return current

        current = next_node

    return current

graph = {
    'A': ['B', 'C', 'D'],
    'B': ['A', 'E'],
    'C': ['A', 'E', 'D', 'F'],
    'D': ['A', 'F', 'C'],
    'E': ['B', 'C', 'H'],
    'F': ['G', 'C', 'D'],
    'G': [],
    'H': ['E', 'G']
}

heuristic = {
    'A': 40,
    'B': 32,
    'C': 25,
    'D': 35,
    'E': 19,
    'F': 17,
    'G': 0,
    'H': 10 
}

start = 'A'
goal = 'G'

result = hill_climbing(graph, start, goal, heuristic)

if result == goal:
    print(f"Goal {goal} reached!")
else:
    print(f"Goal not reached. Stopped at {result}")
