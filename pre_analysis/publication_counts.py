import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# Load data
df = pd.read_csv('publication_counts.csv', index_col='Year')
df = df.reset_index()
data = df.melt(id_vars='Year', var_name='Publication', value_name='Count')

# Define journals and conferences
journals = ['AOS', 'BKA', 'JASA', 'JRSSB']
conferences = ['ICML', 'NeurIPS', 'AISTATS']

# Add category column
data['Type'] = data['Publication'].apply(lambda x: 'Conference' if x in conferences else 'Journal')

# Create plot - VERSION 2: LOG2 TRANSFORMED DATA
plt.figure(figsize=(12, 8))
ax = plt.gca()

# Apply log2 transformation to Count
data_log2 = data.copy()
data_log2['Count'] = np.log2(data_log2['Count'])

# Plot journals (solid lines)
for pub in journals:
    subset = data_log2[data_log2['Publication'] == pub]
    ax.plot(subset['Year'], subset['Count'], label=pub, linewidth=2, marker='o', markevery=1)

# Plot conferences (dashed lines + markers)
for pub in conferences:
    subset = data_log2[data_log2['Publication'] == pub]
    ax.plot(subset['Year'], subset['Count'], label=pub, linestyle='--', linewidth=2, marker='s', markevery=1)

# Labels
# ax.set_xlabel('Year', fontsize=12)
# ax.set_ylabel('Number of Published Articles (log₂ scale)', fontsize=12)

# Grid and ticks
ax.grid(True, which='both', linestyle='--', linewidth=0.5)
ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

# Custom formatter to show original counts as 2^y
def log2_formatter(y, pos):
    if y <= 0:
        return "0"
    return f"$2^{{{int(y)}}}$" if y.is_integer() else f"{2**y:.1f}"

ax.yaxis.set_major_formatter(ticker.FuncFormatter(log2_formatter))

# Legend
ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), borderaxespad=0)

# # Add trend lines (linear regression on log2 data)
# for pub in data_log2['Publication'].unique():
#     subset = data_log2[data_log2['Publication'] == pub]
#     if len(subset) > 1:  # Ensure enough data points
#         z = np.polyfit(subset['Year'], subset['Count'], 1)
#         p = np.poly1d(z)(subset['Year'])
#         ax.plot(subset['Year'], p, linestyle=':', linewidth=1, color='gray')

tick_years = range(1980, 2025, 4)
plt.xticks(tick_years)
plt.tight_layout()
plt.savefig('motivation_publish_log2_transformed.pdf', format='pdf', dpi=300, bbox_inches='tight', pad_inches=0.1)