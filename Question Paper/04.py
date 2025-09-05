# Heatmap
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv(r"D:\Jupyter Notebook\CSV files\ToyotaCorolla.csv") # Replace this path and add 'r' in the beginning.
sns.heatmap(data[["Price", "KM", "Doors", "Weight"]].corr())
plt.title("Heatmap of Correlations")
plt.show()


# Min-Max Algorithm
def minmax(depth, nodeIndex, maximizingPlayer, values, alpha, beta):
    # Terminal condition: when depth is 3 (leaf nodes)
    if depth == 3:
        return values[nodeIndex]

    if maximizingPlayer:
        best = float('-inf')

        # Traverse the left and right child
        for i in range(2):
            val = minmax(depth + 1, nodeIndex * 2 + i, False, values, alpha, beta)
            best = max(best, val)
            alpha = max(alpha, best)

            # Alpha Beta Pruning
            if beta <= alpha:
                break
        return best

    else:
        best = float('inf')

        # Traverse the left and right child
        for i in range(2):
            val = minmax(depth + 1, nodeIndex * 2 + i, True, values, alpha, beta)
            best = min(best, val)
            beta = min(beta, best)

            # Alpha Beta Pruning
            if beta <= alpha:
                break
        return best


# Example tree values at depth 3 (leaf nodes)
values = [3, 5, 2, 9, 12, 5, 23, 23]

# Start the Minimax algorithm with alpha-beta pruning
result = minmax(0, 0, True, values, float('-inf'), float('inf'))

print("The optimal value is:", result)


