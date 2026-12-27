#!/usr/bin/env python3
"""Chart functions for Part C - Statistical Evidence"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scipy import stats
import seaborn as sns

def chart_city_bar(df_subs=None):
    """
    Return a bar chart figure of subscriber count by city.

    If df_subs is None, loads from data/clean/subscribers.csv
    """
    if df_subs is None:
        df_subs = pd.read_csv("data/clean/subscribers.csv")

    city_counts = df_subs['city'].value_counts().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(12, 6))
    city_counts.plot(kind='bar', ax=ax, color='steelblue')
    ax.set_title('Subscriber Count by City', fontsize=14)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_xlabel('City', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    return fig


def chart_resolution_hist(df_tickets=None):
    """
    Return a histogram figure of ticket resolution hours.

    If df_tickets is None, loads from data/clean/tickets.csv
    """
    if df_tickets is None:
        df_tickets = pd.read_csv("data/clean/tickets.csv")

    # Drop NaN values in resolution_hours
    resolution = df_tickets['resolution_hours'].dropna()

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(resolution, bins=20, edgecolor='black', color='coral', alpha=0.7)
    ax.set_title('Ticket Resolution Hours Distribution', fontsize=14)
    ax.set_xlabel('Resolution Hours', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    plt.tight_layout()
    return fig


def chart_corr_heatmap(df_subs=None):
    """
    Return a correlation heatmap figure of numerical columns.

    If df_subs is None, loads from data/clean/subscribers.csv
    """
    if df_subs is None:
        df_subs = pd.read_csv("data/clean/subscribers.csv")

    # Select numerical columns for correlation
    num_cols = df_subs[['tenure_months', 'monthly_charges_inr', 'support_calls_30d']].corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(num_cols, annot=True, cmap='coolwarm', center=0,
                fmt='.2f', ax=ax, square=True)
    ax.set_title('Correlation Heatmap of Numerical Features', fontsize=14)
    plt.tight_layout()
    return fig


if __name__ == "__main__":
    # Generate and save charts
    import os
    os.makedirs("outputs", exist_ok=True)

    # chart_city_bar
    fig1 = chart_city_bar()
    fig1.savefig("outputs/chart_city_bar.png", bbox_inches='tight')
    plt.close(fig1)
    print("Saved outputs/chart_city_bar.png")

    # chart_resolution_hist
    fig2 = chart_resolution_hist()
    fig2.savefig("outputs/chart_resolution_hist.png", bbox_inches='tight')
    plt.close(fig2)
    print("Saved outputs/chart_resolution_hist.png")

    # chart_corr_heatmap
    fig3 = chart_corr_heatmap()
    fig3.savefig("outputs/chart_corr_heatmap.png", bbox_inches='tight')
    plt.close(fig3)
    print("Saved outputs/chart_corr_heatmap.png")

    print("\nAll charts generated successfully!")