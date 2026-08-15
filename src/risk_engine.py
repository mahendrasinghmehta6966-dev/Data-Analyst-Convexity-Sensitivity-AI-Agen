# risk_engine.py — Bond Risk Calculation Engine

import pandas as pd
import numpy as np


# ============================================================
# Credit Rating Mapping — Lower score = safer, Higher = riskier
# ============================================================

CREDIT_RATING_SCORES = {
    "SOV": 5,
    "AAA": 10,
    "AA+": 15,
    "AA": 20,
    "AA-": 25,
    "A+": 30,
    "A": 35,
    "A-": 40,
    "BBB+": 50,
    "BBB": 55,
    "BBB-": 60,
    "BB+": 70,
    "BB": 75,
    "BB-": 80,
    "B+": 85,
    "B": 90,
    "B-": 95,
}


# ============================================================
# 1. Calculate Risk Score (0-100) for each bond
# ============================================================

def calculate_risk_score(df):
    """
    Calculate a composite risk score (0-100) for each bond.

    Scoring Components (weighted):
    - Credit Risk       (30%) — Based on credit rating
    - Duration Risk     (25%) — Higher duration = more interest rate risk
    - Spread Risk       (20%) — Higher OAS spread = more credit/liquidity risk
    - Convexity Risk    (15%) — Negative or low convexity = more risk
    - Concentration Risk(10%) — Higher portfolio weight = more concentration risk

    Returns:
        DataFrame with 'RiskScore' column added.
    """

    df = df.copy()

    # --- Credit Risk Score (0-100) ---
    df["CreditRiskScore"] = df["CreditRating"].map(CREDIT_RATING_SCORES).fillna(50)

    # --- Duration Risk Score (0-100) ---
    max_duration = df["ModifiedDuration"].max()
    if max_duration > 0:
        df["DurationRiskScore"] = (df["ModifiedDuration"] / max_duration) * 100
    else:
        df["DurationRiskScore"] = 0

    # --- Spread Risk Score (0-100) ---
    max_spread = df["OAS_bps"].max()
    if max_spread > 0:
        df["SpreadRiskScore"] = (df["OAS_bps"] / max_spread) * 100
    else:
        df["SpreadRiskScore"] = 0

    # --- Convexity Risk Score (0-100) ---
    # Lower or negative convexity = higher risk
    max_convexity = df["Convexity"].max()
    min_convexity = df["Convexity"].min()
    convexity_range = max_convexity - min_convexity

    if convexity_range > 0:
        # Invert: low convexity -> high risk
        df["ConvexityRiskScore"] = (
            (max_convexity - df["Convexity"]) / convexity_range
        ) * 100
    else:
        df["ConvexityRiskScore"] = 0

    # --- Concentration Risk Score (0-100) ---
    max_weight = df["PortfolioWeight"].max()
    if max_weight > 0:
        df["ConcentrationRiskScore"] = (df["PortfolioWeight"] / max_weight) * 100
    else:
        df["ConcentrationRiskScore"] = 0

    # --- Weighted Composite Risk Score ---
    df["RiskScore"] = (
        df["CreditRiskScore"]        * 0.30
        + df["DurationRiskScore"]    * 0.25
        + df["SpreadRiskScore"]      * 0.20
        + df["ConvexityRiskScore"]   * 0.15
        + df["ConcentrationRiskScore"] * 0.10
    ).round(2)

    # Clamp between 0 and 100
    df["RiskScore"] = df["RiskScore"].clip(0, 100)

    # Drop intermediate columns
    df.drop(
        columns=[
            "CreditRiskScore",
            "DurationRiskScore",
            "SpreadRiskScore",
            "ConvexityRiskScore",
            "ConcentrationRiskScore",
        ],
        inplace=True,
    )

    return df


# ============================================================
# 2. Assign Risk Level based on Risk Score
# ============================================================

def assign_risk_level(score):
    """
    Maps a numeric risk score to a risk level category.

    Args:
        score (float): Risk score between 0 and 100.

    Returns:
        str: Risk level — 'Low', 'Medium', 'High', or 'Critical'
    """

    if score <= 25:
        return "Low"
    elif score <= 50:
        return "Medium"
    elif score <= 75:
        return "High"
    else:
        return "Critical"


# ============================================================
# 3. Full Bond Risk Analysis
# ============================================================

def bond_risk_analysis(df):
    """
    Runs the full risk analysis pipeline:
    1. Calculates risk score for each bond.
    2. Assigns risk level.
    3. Returns enriched DataFrame sorted by RiskScore (descending).

    Returns:
        DataFrame with BondID, Issuer, Sector, CreditRating, ModifiedDuration,
        YieldToMaturity, OAS_bps, MarketValue_INR, PortfolioWeight, RiskScore, RiskLevel
    """

    # Step 1: Calculate risk scores
    df = calculate_risk_score(df)

    # Step 2: Assign risk levels
    df["RiskLevel"] = df["RiskScore"].apply(assign_risk_level)

    # Step 3: Select output columns and sort
    output_columns = [
        "BondID",
        "Issuer",
        "Sector",
        "CreditRating",
        "ModifiedDuration",
        "YieldToMaturity",
        "OAS_bps",
        "MarketValue_INR",
        "PortfolioWeight",
        "RiskScore",
        "RiskLevel",
    ]

    result = df[output_columns].sort_values(by="RiskScore", ascending=False)

    return result


# ============================================================
# 4. Portfolio Risk Summary (Aggregated)
# ============================================================

def portfolio_risk_summary(df):
    """
    Returns an aggregated portfolio-level risk summary.

    Includes:
    - Average, Min, Max risk scores
    - Risk level distribution (count of bonds per risk level)
    - Top 5 riskiest bonds
    - Value-weighted average risk score

    Returns:
        dict with portfolio risk metrics
    """

    # Run full risk analysis
    risk_df = bond_risk_analysis(df)

    # Risk level distribution
    risk_distribution = risk_df["RiskLevel"].value_counts().to_dict()

    # Top 5 riskiest bonds
    top_risky = (
        risk_df.head(5)[["BondID", "Issuer", "CreditRating", "RiskScore", "RiskLevel"]]
        .to_dict(orient="records")
    )

    # Value-weighted risk score
    total_market_value = risk_df["MarketValue_INR"].sum()
    if total_market_value > 0:
        value_weighted_risk = round(
            (risk_df["RiskScore"] * risk_df["MarketValue_INR"]).sum()
            / total_market_value,
            2,
        )
    else:
        value_weighted_risk = 0.0

    summary = {
        "Total Bonds Analyzed": int(len(risk_df)),
        "Average Risk Score": float(round(risk_df["RiskScore"].mean(), 2)),
        "Min Risk Score": float(round(risk_df["RiskScore"].min(), 2)),
        "Max Risk Score": float(round(risk_df["RiskScore"].max(), 2)),
        "Value Weighted Risk Score": float(value_weighted_risk),
        "Risk Distribution": risk_distribution,
        "Top 5 Riskiest Bonds": top_risky,
    }

    return summary


# ============================================================
# 5. Stress Test Analysis
# ============================================================

def stress_test_analysis(df):
    """
    Analyze portfolio stress using PriceChange scenario columns.

    Scenarios: +50bps, -50bps, +100bps, -100bps, +200bps, -200bps

    For each scenario, calculates:
    - Total portfolio PnL (INR)
    - Average price change (%)
    - Number of bonds with negative PnL
    - Most impacted bond

    Returns:
        dict with stress test results per scenario
    """

    df = df.copy()

    scenarios = {
        "Rate Rise +50bps": "PriceChange_Up50bps",
        "Rate Fall -50bps": "PriceChange_Dn50bps",
        "Rate Rise +100bps": "PriceChange_Up100bps",
        "Rate Fall -100bps": "PriceChange_Dn100bps",
        "Rate Rise +200bps": "PriceChange_Up200bps",
        "Rate Fall -200bps": "PriceChange_Dn200bps",
    }

    results = {}

    for scenario_name, column in scenarios.items():
        if column not in df.columns:
            continue

        # PnL in INR for each bond = PriceChange(%) * MarketValue / 100
        pnl_series = (df[column] / 100) * df["MarketValue_INR"]
        total_pnl = round(float(pnl_series.sum()), 2)
        avg_change = round(float(df[column].mean()), 4)
        bonds_with_loss = int((pnl_series < 0).sum())

        # Most impacted bond (largest absolute PnL)
        worst_idx = pnl_series.abs().idxmax()
        most_impacted = {
            "BondID": str(df.loc[worst_idx, "BondID"]),
            "Issuer": str(df.loc[worst_idx, "Issuer"]),
            "PnL_INR": round(float(pnl_series.loc[worst_idx]), 2),
            "PriceChange_Pct": round(float(df.loc[worst_idx, column]), 4),
        }

        results[scenario_name] = {
            "Total PnL (INR)": total_pnl,
            "Average Price Change (%)": avg_change,
            "Bonds With Loss": bonds_with_loss,
            "Total Bonds": int(len(df)),
            "Most Impacted Bond": most_impacted,
        }

    return results


# ============================================================
# Standalone Test
# ============================================================

if __name__ == "__main__":

    import sys
    import os

    sys.path.insert(0, os.path.dirname(__file__))

    from data_loader import load_csv

    # Load bond data
    bond_data = load_csv("bond_portfolio_data.csv")

    if bond_data is not None:

        print("\n========== BOND RISK ANALYSIS (Top 10) ==========")
        risk_df = bond_risk_analysis(bond_data)
        print(risk_df.head(10).to_string(index=False))

        print("\n========== PORTFOLIO RISK SUMMARY ==========")
        summary = portfolio_risk_summary(bond_data)
        for key, value in summary.items():
            if key == "Top 5 Riskiest Bonds":
                print(f"\n{key}:")
                for bond in value:
                    print(f"  {bond}")
            else:
                print(f"{key}: {value}")

        print("\n========== STRESS TEST ANALYSIS ==========")
        stress = stress_test_analysis(bond_data)
        for scenario, data in stress.items():
            print(f"\n--- {scenario} ---")
            for k, v in data.items():
                print(f"  {k}: {v}")