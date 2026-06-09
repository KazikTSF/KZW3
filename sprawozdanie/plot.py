import pandas as pd
import matplotlib.pyplot as plt
import glob
# Style
plt.style.use('seaborn-v0_8-whitegrid')
# Comparison plots
for file in glob.glob("../comparison_data*.csv"):
    df = pd.read_csv(file)
    name = file.split("comparison_")[1].split(".csv")[0]
    plt.figure(figsize=(10, 6))
    plt.plot(df['iteration'], df['sa_cmax'], label='Simulated Annealing $C_{max}$')
    plt.axhline(y=df['qneh_cmax'].iloc[0], color='r', linestyle='-', label='QNEH $C_{max}$')
    plt.title(f'QNEH vs SA for {name}')
    plt.xlabel('Iteration')
    plt.ylabel('$C_{max}$')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'plot_{name}.png', dpi=300)
    plt.close()
# Temperature plot for data80
df_temp = pd.read_csv("../temperature_data80.csv")
fig, ax1 = plt.subplots(figsize=(10, 6))
color = 'tab:blue'
ax1.set_xlabel('Iteration')
ax1.set_ylabel('Temperature', color=color)
ax1.plot(df_temp['iteration'], df_temp['temperature'], color=color, label='Temperature')
ax1.tick_params(axis='y', labelcolor=color)
ax2 = ax1.twinx()  
color = 'tab:red'
ax2.set_ylabel('$C_{max}$', color=color)  
ax2.plot(df_temp['iteration'], df_temp['cmax'], color=color, alpha=0.5, label='$C_{max}$')
ax2.tick_params(axis='y', labelcolor=color)
plt.title('Temperature and $C_{max}$ over Iterations for data80')
fig.tight_layout()  
plt.savefig('plot_temp_data80.png', dpi=300)
plt.close()
