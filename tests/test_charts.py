#!/usr/bin/env python3
"""Pytest tests for chart functions in charts.py"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from charts import chart_city_bar, chart_resolution_hist, chart_corr_heatmap


@pytest.fixture(scope="module")
def df_subs():
    """Load clean subscribers data."""
    return pd.read_csv("data/clean/subscribers.csv")


@pytest.fixture(scope="module")
def df_tickets():
    """Load clean tickets data."""
    return pd.read_csv("data/clean/tickets.csv")


@pytest.fixture(scope="module", autouse=True)
def close_all_figures():
    """Close all figures after the module completes."""
    yield
    plt.close('all')


class TestChartCityBar:
    """Tests for chart_city_bar function."""

    def test_returns_figure(self, df_subs):
        """chart_city_bar returns a matplotlib Figure."""
        fig = chart_city_bar(df_subs)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_has_axes(self, df_subs):
        """Figure contains at least one axes."""
        fig = chart_city_bar(df_subs)
        assert len(fig.axes) >= 1
        plt.close(fig)

    def test_has_title(self, df_subs):
        """Figure has a title set."""
        fig = chart_city_bar(df_subs)
        ax = fig.axes[0]
        assert ax.get_title() != ''
        assert 'City' in ax.get_title()
        plt.close(fig)

    def test_has_axis_labels(self, df_subs):
        """Figure has both axis labels set."""
        fig = chart_city_bar(df_subs)
        ax = fig.axes[0]
        assert ax.get_xlabel() != ''
        assert ax.get_ylabel() != ''
        plt.close(fig)

    def test_bars_match_city_count(self, df_subs):
        """Number of bars matches number of distinct cities."""
        fig = chart_city_bar(df_subs)
        ax = fig.axes[0]
        n_bars = len(ax.patches)
        n_cities = df_subs['city'].nunique()
        assert n_bars == n_cities
        plt.close(fig)

    def test_works_without_dataframe(self):
        """chart_city_bar works when df_subs is None (loads its own data)."""
        fig = chart_city_bar()
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


class TestChartResolutionHist:
    """Tests for chart_resolution_hist function."""

    def test_returns_figure(self, df_tickets):
        """chart_resolution_hist returns a matplotlib Figure."""
        fig = chart_resolution_hist(df_tickets)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_has_axes(self, df_tickets):
        """Figure contains at least one axes."""
        fig = chart_resolution_hist(df_tickets)
        assert len(fig.axes) >= 1
        plt.close(fig)

    def test_has_title(self, df_tickets):
        """Figure has a title set."""
        fig = chart_resolution_hist(df_tickets)
        ax = fig.axes[0]
        assert ax.get_title() != ''
        assert 'Resolution' in ax.get_title()
        plt.close(fig)

    def test_has_axis_labels(self, df_tickets):
        """Figure has both axis labels set."""
        fig = chart_resolution_hist(df_tickets)
        ax = fig.axes[0]
        assert ax.get_xlabel() != ''
        assert ax.get_ylabel() != ''
        plt.close(fig)

    def test_has_bars(self, df_tickets):
        """Histogram has at least one bar (non-empty data)."""
        fig = chart_resolution_hist(df_tickets)
        ax = fig.axes[0]
        assert len(ax.patches) > 0
        plt.close(fig)

    def test_works_without_dataframe(self):
        """chart_resolution_hist works when df_tickets is None."""
        fig = chart_resolution_hist()
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


class TestChartCorrHeatmap:
    """Tests for chart_corr_heatmap function."""

    def test_returns_figure(self, df_subs):
        """chart_corr_heatmap returns a matplotlib Figure."""
        fig = chart_corr_heatmap(df_subs)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_has_axes(self, df_subs):
        """Figure contains at least one axes."""
        fig = chart_corr_heatmap(df_subs)
        assert len(fig.axes) >= 1
        plt.close(fig)

    def test_has_title(self, df_subs):
        """Figure has a title set."""
        fig = chart_corr_heatmap(df_subs)
        ax = fig.axes[0]
        assert ax.get_title() != ''
        assert 'Correlation' in ax.get_title()
        plt.close(fig)

    def test_correlation_matrix_properties(self, df_subs):
        """Underlying correlation matrix is symmetric with unit diagonal."""
        num_cols = df_subs[['tenure_months', 'monthly_charges_inr', 'support_calls_30d']].corr()
        # Symmetric
        assert np.allclose(num_cols.values, num_cols.values.T)
        # Unit diagonal
        assert np.allclose(np.diag(num_cols.values), 1.0)
        # Bounded in [-1, 1]
        assert (num_cols.values >= -1.0).all() and (num_cols.values <= 1.0).all()

    def test_works_without_dataframe(self):
        """chart_corr_heatmap works when df_subs is None."""
        fig = chart_corr_heatmap()
        assert isinstance(fig, plt.Figure)
        plt.close(fig)