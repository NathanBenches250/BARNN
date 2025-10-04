import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# ARIMA (per-series)
ps_rmsle = 0.2743
ps_rmse = 0.95
ps_mae = 0.17
ps_cov90 = 0.947
ps_crps = 0.175

# ARIMA (total)
tot_rmsle = 0.0255
tot_rmse = 1787.3
tot_mae = 1662.4
tot_cov90 = 1
tot_crps = 1662.384

# LSTM
lstm_rmsle = 0.2542
lstm_rmse = 1.26
lstm_mae = 0.25
lstm_cov90 = 0.027
lstm_crps = 0.255

# BARNN
barnn_rmsle = 0.3225
barnn_rmse = 2.28
barnn_mae = 0.31
barnn_cov90 = 0.960
barnn_crps = 0.173

results_data = {
    'Model': [
        'ARIMA (total)', 'ARIMA (total)', 'ARIMA (total)', 'ARIMA (total)', 'ARIMA (total)',
        'ARIMA (per-series)', 'ARIMA (per-series)', 'ARIMA (per-series)', 'ARIMA (per-series)', 'ARIMA (per-series)',
        'LSTM', 'LSTM', 'LSTM', 'LSTM', 'LSTM',
        'BARNN', 'BARNN', 'BARNN', 'BARNN', 'BARNN'
    ],
    'Metric': [
        'RMSLE', 'RMSE', 'MAE', 'Cov90', 'CRPS',
        'RMSLE', 'RMSE', 'MAE', 'Cov90', 'CRPS',
        'RMSLE', 'RMSE', 'MAE', 'Cov90', 'CRPS',
        'RMSLE', 'RMSE', 'MAE', 'Cov90', 'CRPS'
    ],
    'Value': [
        tot_rmsle, tot_rmse, tot_mae, tot_cov90, tot_crps,
        ps_rmsle, ps_rmse, ps_mae, ps_cov90, ps_crps,
        lstm_rmsle, lstm_rmse, lstm_mae, lstm_cov90, lstm_crps,
        barnn_rmsle, barnn_rmse, barnn_mae, barnn_cov90, barnn_crps
    ]
}
results_df = pd.DataFrame(results_data)

# Plotting
sns.set_theme(style="whitegrid")
palette = sns.color_palette("viridis", n_colors=4) # Or "muted", "pastel", etc.
model_order = ['ARIMA (total)', 'ARIMA (per-series)', 'LSTM', 'BARNN']

plt.figure(figsize=(18, 12))
plt.rcParams.update({'font.size': 12}) # Increase font size for readability

# RMSLE (All models)
ax1 = plt.subplot(2, 3, 1)
sns.barplot(x='Model', y='Value', data=results_df[results_df['Metric'] == 'RMSLE'],
            order=model_order, palette=palette, ax=ax1, hue='Model', dodge=False, legend=False)
ax1.set_title('RMSLE', fontsize=14)
ax1.set_ylabel('RMSLE Value', fontsize=12)
ax1.set_xlabel('')
ax1.tick_params(axis='x', rotation=15, labelsize=11) 
ax1.tick_params(axis='y', labelsize=11)
for container in ax1.containers:
    ax1.bar_label(container, fmt='%.4f', fontsize=9, padding=3)


# RMSE (Per-series models + BARNN)
ax2 = plt.subplot(2, 3, 2)
models_for_rmse_mae_crps = ['ARIMA (per-series)', 'LSTM', 'BARNN']
sns.barplot(x='Model', y='Value',
            data=results_df[(results_df['Metric'] == 'RMSE') & (results_df['Model'].isin(models_for_rmse_mae_crps))],
            order=models_for_rmse_mae_crps, palette=palette[1:], ax=ax2, hue='Model', dodge=False, legend=False)
ax2.set_title('RMSE\n(Per-series Models)', fontsize=14)
ax2.set_ylabel('RMSE Value', fontsize=12)
ax2.set_xlabel('')
ax2.tick_params(axis='x', rotation=15, labelsize=11) 
ax2.tick_params(axis='y', labelsize=11)
for container in ax2.containers:
    ax2.bar_label(container, fmt='%.2f', fontsize=9, padding=3)


# MAE (Per-series models + BARNN)
ax3 = plt.subplot(2, 3, 3)
sns.barplot(x='Model', y='Value',
            data=results_df[(results_df['Metric'] == 'MAE') & (results_df['Model'].isin(models_for_rmse_mae_crps))],
            order=models_for_rmse_mae_crps, palette=palette[1:], ax=ax3, hue='Model', dodge=False, legend=False)
ax3.set_title('MAE\n(Per-series Models)', fontsize=14)
ax3.set_ylabel('MAE Value', fontsize=12)
ax3.set_xlabel('')
ax3.tick_params(axis='x', rotation=15, labelsize=11) 
ax3.tick_params(axis='y', labelsize=11)
for container in ax3.containers:
    ax3.bar_label(container, fmt='%.2f', fontsize=9, padding=3)


# 90% Coverage (All models)
ax4 = plt.subplot(2, 3, 4)
sns.barplot(x='Model', y='Value', data=results_df[results_df['Metric'] == 'Cov90'],
            order=model_order, palette=palette, ax=ax4, hue='Model', dodge=False, legend=False)
ax4.axhline(0.9, color='r', linestyle='--', label='Target (0.9)')
ax4.set_title('90% Coverage', fontsize=14)
ax4.set_ylabel('Coverage', fontsize=12)
ax4.set_xlabel('')
ax4.legend(loc='best', fontsize=10)
ax4.tick_params(axis='x', rotation=15, labelsize=11) 
ax4.tick_params(axis='y', labelsize=11)
for container in ax4.containers:
    ax4.bar_label(container, fmt='%.3f', fontsize=9, padding=3)


# CRPS (Per-series models + BARNN)
ax5 = plt.subplot(2, 3, 5)
sns.barplot(x='Model', y='Value',
            data=results_df[(results_df['Metric'] == 'CRPS') & (results_df['Model'].isin(models_for_rmse_mae_crps))],
            order=models_for_rmse_mae_crps, palette=palette[1:], ax=ax5, hue='Model', dodge=False, legend=False)
ax5.set_title('CRPS\n(Per-series Models)', fontsize=14)
ax5.set_ylabel('CRPS Value', fontsize=12)
ax5.set_xlabel('')
ax5.tick_params(axis='x', rotation=15, labelsize=11) 
ax5.tick_params(axis='y', labelsize=11)
for container in ax5.containers:
    ax5.bar_label(container, fmt='%.3f', fontsize=9, padding=3)


# ARIMA (total) Error Metrics (RMSE, MAE, CRPS)
ax6 = plt.subplot(2, 3, 6)
arima_total_error_metrics = results_df[
    (results_df['Model'] == 'ARIMA (total)') &
    (results_df['Metric'].isin(['RMSE', 'MAE', 'CRPS']))
]
if not arima_total_error_metrics.empty:
    sns.barplot(x='Metric', y='Value',
                data=arima_total_error_metrics,
                palette=[palette[0]]*len(arima_total_error_metrics['Metric'].unique()),
                ax=ax6, hue='Metric', dodge=False, legend=False)
    ax6.set_title('ARIMA (total) - Error Metrics\n(Note: Different Scale/Task)', fontsize=14)
    ax6.set_ylabel('Value', fontsize=12)
    ax6.set_xlabel('Metric', fontsize=12)
    ax6.tick_params(axis='x', labelsize=11) # Rotation not typically needed for 'Metric' names
    ax6.tick_params(axis='y', labelsize=11)
    if arima_total_error_metrics['Value'].max() > 1000 and arima_total_error_metrics['Value'].min() > 0 :
         ax6.set_yscale('log')
         ax6.set_ylabel('Value (Log Scale)', fontsize=12)
    for container in ax6.containers:
        ax6.bar_label(container, fmt='%.1f', fontsize=9, padding=3)
else:
    ax6.text(0.5, 0.5, 'ARIMA (total) Error Metrics\nData Not Available',
             horizontalalignment='center', verticalalignment='center',
             fontsize=10, transform=ax6.transAxes)
    ax6.axis('off')

plt.tight_layout(rect=[0, 0.02, 1, 0.97])
plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')