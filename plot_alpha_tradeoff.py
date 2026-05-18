import matplotlib.pyplot as plt

# ✅ Change dataset name if needed
file_name = 'alpha_results_Last.fm-360K.txt'
#file_name = 'alpha_results_ML-1M.txt'


alpha_values = []
rmse_values = []
parity_values = []

# ----------------------------------------
# ✅ Read file
# ----------------------------------------
with open(file_name, 'r') as f:
    for line in f:
        alpha, rmse, parity = map(float, line.strip().split())
        alpha_values.append(alpha)
        rmse_values.append(rmse)
        parity_values.append(parity)

# ----------------------------------------
# ✅ Plot
# ----------------------------------------
plt.figure()

plt.plot(alpha_values, rmse_values, marker='o', label='RMSE (Accuracy)')
plt.plot(alpha_values, parity_values, marker='s', label='Parity (Fairness)')

plt.xlabel('Fairness parameter α')
plt.ylabel('Metric value')
plt.title('Fairness–Accuracy Trade-off')

plt.legend()
plt.grid()

# ✅ Save figure
plt.savefig('alpha_tradeoff.pdf', bbox_inches='tight')

plt.show()

print("✅ Figure saved as alpha_tradeoff.pdf")
