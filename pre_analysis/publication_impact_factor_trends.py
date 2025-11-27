import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
# Load data
df = pd.read_csv('publication_impact_factor_trends.csv', index_col='Year')

# Melt into long format
df = df.reset_index()
data = df.melt(id_vars='Year', var_name='Publication', value_name='Count')

# Define journals and conferences
journals = ['AOS', 'BKA', 'JASA', 'JRSSB']  # BKA → Biometrika

# Add category column
data['Type'] = data['Publication'].apply(lambda x: 'Journal' if x in journals else 'Conference')


# Create plot
plt.figure(figsize=(12, 8))
ax = plt.gca()

# Plot journals (solid lines)
for pub in journals:
    subset = data[data['Publication'] == pub]
    ax.plot(subset['Year'], subset['Count'], label=pub, linewidth=2, marker='o', markevery=1)

# # Plot conferences (dashed lines + markers)
# for pub in conferences:
#     subset = data[data['Publication'] == pub]
#     ax.plot(subset['Year'], subset['Count'], label=pub, linestyle='--', linewidth=2, marker='s', markevery=1)

# Log scale and labels
# ax.set_yscale('log')
# ax.set_xlabel('Year', fontsize=12)
# ax.set_ylabel('Number of Published Articles (log scale)', fontsize=12)
# ax.set_title('Temporal Submission ', fontsize=14)

# Grid and ticks
ax.grid(True, which='both', linestyle='--', linewidth=0.5)
ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))  # Show integer years

# Legend
ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), borderaxespad=0)

# Optional: Add trend lines (e.g., linear regression)
# for pub in data['Publication'].unique():
#     subset = data[data['Publication'] == pub]
#     z = np.polyfit(subset['Year'], np.log10(subset['Count']), 1)
#     p = np.poly10(np.poly1d(z))
#     ax.plot(subset['Year'], p, linestyle=':', linewidth=1, color='gray')

tick_years = range(2000, 2025, 4)
plt.xticks(tick_years)
# plt.xlim(1980, 2024)

plt.tight_layout()
# plt.show()

plt.savefig('__publish_if.pdf', format='pdf', dpi=300, bbox_inches='tight', pad_inches=0.1)
