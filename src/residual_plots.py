# plots.py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd;
from statsmodels.graphics.tsaplots import plot_acf

def residual_plots(train, test):
    # expects columns: 't','LnY','LnY_hat'
    train = train.copy()
    test  = test.copy()
    train['Residual'] = train['LnY'] - train['LnY_hat']
    test['Residual']  = test['LnY']  - test['LnY_hat']
    df = pd.concat([train, test], ignore_index=True)

    # absolute error on the ORIGINAL scale
    df['Y_true'] = np.exp(df['LnY'])
    df['Y_pred'] = np.exp(df['LnY_hat'])
    df['AbsErr'] = (df['Y_true'] - df['Y_pred']).abs()

    N = 16

    gg = (df.groupby('DepartureAirportId')
        .agg(AbsErrSum=('AbsErr','sum')))
    
    top_origins = gg.sort_values('AbsErrSum', ascending=False).head(N).index
       
    df['OriginGroup'] = np.where(
        df['DepartureAirportId'].isin(top_origins),
        df['DepartureAirportId'].astype(str),
        'Other'
    )
    
    groups = df['OriginGroup'].unique()
    top_groups = [g for g in groups if g != 'Other']
    cmap = plt.cm.get_cmap('tab20', len(top_groups))
    color_map = {g: cmap(i) for i, g in enumerate(sorted(top_groups))}
    color_map['Other'] = (0.7, 0.7, 0.7, 0.4)  # light gray, semi-transparent

    plt.figure(figsize=(16,9))
    for g, gdf in df.groupby('OriginGroup'):
        plt.scatter(gdf['t'], gdf['Residual'], s=8, alpha=0.6, label=g,
                c=[color_map[g]])
        
    plt.axhline(0, lw=1, color='k')
    plt.xlabel("t (years since start)")
    plt.ylabel("Residual = LnY - LnY_hat")
    plt.title(f"Residuals by DepartureAirportId (top {N} colored, others gray)")

    # Put legend outside; limit entries if too many
    handles, labels = plt.gca().get_legend_handles_labels()
    plt.legend(handles, labels, bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0.)
    plt.tight_layout()
    plt.show()


    # 1) Residuals vs time
    # plt.figure(figsize=(10,4))
    # plt.scatter(train['t'], train['Residual'], s=8, alpha=0.5, label='Train')
    # plt.scatter(test['t'],  test['Residual'],  s=8, alpha=0.5, label='Test')
    # plt.axhline(0, color='black', lw=1)
    # plt.xlabel("t (years since start)")
    # plt.ylabel("Residual (LnY - LnY_hat)")
    # plt.title("Residuals vs Time")
    # plt.legend()
    # plt.show()

    # 2) Histogram (train)
    plt.figure(figsize=(6,4))
    plt.hist(train['Residual'], bins=50, alpha=0.7)
    plt.axvline(0, color='black', lw=1)
    plt.xlabel("Residual"); plt.ylabel("Count"); plt.title("Residuals (Train)")
    plt.show()

    # # 3) ACF (train)
    # plt.figure(figsize=(6,4))
    # plot_acf(train['Residual'], lags=24)
    # plt.title("ACF of residuals (Train)")
    # plt.show()
