# ai_tools.py — LangChain AI Tools for Bond Risk Agent

import json
import os
import sys

# Ensure src directory is in path
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
from langchain_core.tools import tool

from data_loader import load_csv
from bond_tools import (
    portfolio_summary,
    top_duration_bonds,
    top_yield_bonds,
    credit_rating_distribution,
    sector_analysis,
    issuer_analysis,
)
from risk_engine import (
    bond_risk_analysis,
    portfolio_risk_summary,
    stress_test_analysis,
)


# ============================================================
# Helper — Load Bond Portfolio Data
# ============================================================

def _load_bond_data() -> pd.DataFrame:
    """Load the bond portfolio CSV. Raises if unavailable."""
    df = load_csv("bond_portfolio_data.csv")
    if df is None:
        raise FileNotFoundError(
            "bond_portfolio_data.csv could not be loaded. "
            "Make sure it exists in the /data folder."
        )
    return df


def _df_to_json(df: pd.DataFrame, orient: str = "records") -> str:
    """Convert a DataFrame to a clean JSON string."""
    return df.to_json(orient=orient, indent=2, force_ascii=False)


# ============================================================
# Tool 1 — Portfolio Summary
# ============================================================

@tool
def get_portfolio_summary(query: str = "") -> str:
    """
    Returns a high-level summary of the entire bond portfolio.

    Provides:
    - Total number of bonds
    - Total Market Value (INR)
    - Average Yield to Maturity (%)
    - Average Modified Duration
    - Average Convexity

    Use this when the user asks about overall portfolio stats, size, yield, or duration.
    """
    try:
        df = _load_bond_data()
        result = portfolio_summary(df)
        return json.dumps(result, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


# ============================================================
# Tool 2 — Top Duration Bonds
# ============================================================

@tool
def get_top_duration_bonds(top_n: int = 10) -> str:
    """
    Returns the bonds with the highest Modified Duration in the portfolio.

    Modified Duration measures interest rate sensitivity — higher duration means
    the bond price will move more for a given change in interest rates.

    Args:
        top_n: Number of top bonds to return (default: 10).

    Use when user asks about duration risk, interest rate sensitive bonds,
    or which bonds are most sensitive to rate changes.
    """
    try:
        df = _load_bond_data()
        result = top_duration_bonds(df, top_n=top_n)
        return _df_to_json(result)
    except Exception as e:
        return json.dumps({"error": str(e)})


# ============================================================
# Tool 3 — Top Yield Bonds
# ============================================================

@tool
def get_top_yield_bonds(top_n: int = 10) -> str:
    """
    Returns the bonds with the highest Yield to Maturity (YTM) in the portfolio.

    Higher yield often indicates higher credit risk or lower liquidity.

    Args:
        top_n: Number of top bonds to return (default: 10).

    Use when user asks about high-yield bonds, returns, or income-generating bonds.
    """
    try:
        df = _load_bond_data()
        result = top_yield_bonds(df, top_n=top_n)
        return _df_to_json(result)
    except Exception as e:
        return json.dumps({"error": str(e)})


# ============================================================
# Tool 4 — Credit Rating Distribution
# ============================================================

@tool
def get_credit_rating_distribution(query: str = "") -> str:
    """
    Returns the distribution of bonds across different credit ratings.

    Credit ratings range from SOV (sovereign/safest) to lower grades.
    This shows how much of the portfolio is in each rating category.

    Use when user asks about credit quality, rating breakdown, or credit risk exposure.
    """
    try:
        df = _load_bond_data()
        result = credit_rating_distribution(df)
        return json.dumps(result.to_dict(), indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


# ============================================================
# Tool 5 — Sector Analysis
# ============================================================

@tool
def get_sector_analysis(query: str = "") -> str:
    """
    Returns sector-wise analysis of the bond portfolio.

    Shows for each sector:
    - Total number of bonds
    - Total Market Value (INR)
    - Average Yield
    - Average Duration

    Use when user asks about sector exposure, concentration, or diversification by industry.
    """
    try:
        df = _load_bond_data()
        result = sector_analysis(df)
        return _df_to_json(result, orient="index")
    except Exception as e:
        return json.dumps({"error": str(e)})


# ============================================================
# Tool 6 — Issuer Analysis
# ============================================================

@tool
def get_issuer_analysis(top_n: int = 10) -> str:
    """
    Returns issuer-wise analysis of the top bond issuers in the portfolio.

    Shows for each issuer:
    - Total number of bonds
    - Total Market Value (INR)
    - Average Yield
    - Average Duration

    Args:
        top_n: Number of top issuers to return (default: 10).

    Use when user asks about concentration risk, specific issuers, or counterparty exposure.
    """
    try:
        df = _load_bond_data()
        result = issuer_analysis(df, top_n=top_n)
        return _df_to_json(result, orient="index")
    except Exception as e:
        return json.dumps({"error": str(e)})


# ============================================================
# Tool 7 — Bond Risk Analysis
# ============================================================

@tool
def get_bond_risk_analysis(top_n: int = 20) -> str:
    """
    Returns a detailed risk analysis for each bond in the portfolio.

    Calculates a composite Risk Score (0-100) using:
    - Credit Rating Risk (30%)
    - Duration Risk (25%)
    - Spread (OAS) Risk (20%)
    - Convexity Risk (15%)
    - Concentration Risk (10%)

    Also assigns a Risk Level: Low / Medium / High / Critical.

    Args:
        top_n: Number of riskiest bonds to return (default: 20).

    Use when user asks about risky bonds, individual bond risk, or want to see risk scores.
    """
    try:
        df = _load_bond_data()
        result = bond_risk_analysis(df)
        return _df_to_json(result.head(top_n))
    except Exception as e:
        return json.dumps({"error": str(e)})


# ============================================================
# Tool 8 — Portfolio Risk Summary
# ============================================================

@tool
def get_portfolio_risk_summary(query: str = "") -> str:
    """
    Returns an aggregated portfolio-level risk summary.

    Includes:
    - Average, Min, Max Risk Score
    - Value-Weighted Risk Score
    - Risk Level Distribution (count of Low / Medium / High / Critical bonds)
    - Top 5 riskiest bonds

    Use when user asks about overall portfolio risk level, risk exposure summary,
    or a risk dashboard view.
    """
    try:
        df = _load_bond_data()
        result = portfolio_risk_summary(df)
        return json.dumps(result, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


# ============================================================
# Tool 9 — Stress Test Analysis
# ============================================================

@tool
def get_stress_test_analysis(query: str = "") -> str:
    """
    Runs a stress test on the portfolio for 6 interest rate shift scenarios:
    +50bps, -50bps, +100bps, -100bps, +200bps, -200bps.

    For each scenario, returns:
    - Total Portfolio PnL (INR)
    - Average Price Change (%)
    - Number of bonds incurring losses
    - Most impacted bond

    Use when user asks about stress testing, rate shock scenarios, worst-case PnL,
    how portfolio performs under rate changes, or sensitivity analysis.
    """
    try:
        df = _load_bond_data()
        result = stress_test_analysis(df)
        return json.dumps(result, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


# ============================================================
# Exported Tool List (used by agent.py)
# ============================================================

ALL_TOOLS = [
    get_portfolio_summary,
    get_top_duration_bonds,
    get_top_yield_bonds,
    get_credit_rating_distribution,
    get_sector_analysis,
    get_issuer_analysis,
    get_bond_risk_analysis,
    get_portfolio_risk_summary,
    get_stress_test_analysis,
]


# ============================================================
# Standalone Test
# ============================================================

if __name__ == "__main__":

    print("\n========== TEST: get_portfolio_summary ==========")
    print(get_portfolio_summary.invoke({"query": ""}))

    print("\n========== TEST: get_credit_rating_distribution ==========")
    print(get_credit_rating_distribution.invoke({"query": ""}))

    print("\n========== TEST: get_portfolio_risk_summary ==========")
    print(get_portfolio_risk_summary.invoke({"query": ""}))

    print("\n========== TEST: get_stress_test_analysis ==========")
    print(get_stress_test_analysis.invoke({"query": ""}))
