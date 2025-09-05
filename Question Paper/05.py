# Box Plot
import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv(r"D:\Jupyter Notebook\CSV files\ToyotaCorolla.csv") # Replace this path and add 'r' in the beginning.

plt.boxplot([data["Price"], data["HP"], data["KM"]])
plt.title("Box Plot: Price, HP, KM")
plt.show()


# Alpha Beta Pruning
def alphabeta(depth, nodeIndex, maximizingPlayer, values, alpha, beta):
    # Terminal condition: leaf node reached
    if depth == 3:
        return values[nodeIndex]

    if maximizingPlayer:
        best = float('-inf')
        # Explore left and right child
        for i in range(2):
            val = alphabeta(depth + 1, nodeIndex * 2 + i, False, values, alpha, beta)
            best = max(best, val)
            alpha = max(alpha, best)

            # Prune remaining branches
            if beta <= alpha:
                break
        return best

    else:
        best = float('inf')
        # Explore left and right child
        for i in range(2):
            val = alphabeta(depth + 1, nodeIndex * 2 + i, True, values, alpha, beta)
            best = min(best, val)
            beta = min(beta, best)

            # Prune remaining branches
            if beta <= alpha:
                break
        return best


# Example tree values (leaf nodes)
values = [3, 5, 2, 9, 12, 5, 23, 23]

# Start the Alpha-Beta Pruning algorithm
result = alphabeta(0, 0, True, values, float('-inf'), float('inf'))

print("The optimal value is:", result)

