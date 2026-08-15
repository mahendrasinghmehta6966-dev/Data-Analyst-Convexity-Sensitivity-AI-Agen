import os
import pandas as pd

from bond_tools import (
    portfolio_summary,
    top_duration_bonds,
    top_yield_bonds,
    credit_rating_distribution,
    sector_analysis,
    issuer_analysis,
)

# Data folder path
DATA_FOLDER = "data"


def load_csv(file_name):
    """
    Load a CSV file from the data folder.
    """

    file_path = os.path.join(DATA_FOLDER, file_name)

    try:
        df = pd.read_csv(file_path)
        print(f"✅ Loaded: {file_name}")
        return df

    except FileNotFoundError:
        print(f"❌ File not found: {file_name}")
        return None

    except Exception as e:
        print(f"❌ Error: {e}")
        return None


# Run this file directly
if __name__ == "__main__":

    # Load datasets
    bond_data = load_csv("bond_portfolio_data.csv")
    yield_curve = load_csv("yield_curve_history.csv")
    monte_carlo = load_csv("monte_carlo_scenarios.csv")

    # -----------------------------
    # Bond Portfolio Preview
    # -----------------------------
    print("\n========== Bond Portfolio ==========")
    print(bond_data.head())

    # Shape
    print("\nRows, Columns:", bond_data.shape)

    # Column Names
    print("\nColumn Names:")
    print(bond_data.columns.tolist())

    # Missing Values
    print("\n========== Missing Values ==========")
    print(bond_data.isnull().sum())

    # Duplicate Rows
    print("\n========== Duplicate Rows ==========")
    print("Duplicate Rows:", bond_data.duplicated().sum())

    # Data Info
    print("\n========== DATA INFO ==========")
    bond_data.info()

    # Column Names Again
    print("\n========== COLUMN NAMES ==========")
    print(bond_data.columns.tolist())

    # -----------------------------
    # Analytics Functions
    # -----------------------------

    print("\n========== PORTFOLIO SUMMARY ==========")
    print(portfolio_summary(bond_data))

    print("\n========== TOP 10 DURATION BONDS ==========")
    print(top_duration_bonds(bond_data))

    print("\n========== TOP 10 YIELD BONDS ==========")
    print(top_yield_bonds(bond_data))

    print("\n========== CREDIT RATING DISTRIBUTION ==========")
    print(credit_rating_distribution(bond_data))
    print("\n========== SECTOR ANALYSIS ==========")
    print(sector_analysis(bond_data))
    
    print("\n========== TOP 10 ISSUER ANALYSIS ==========")
    print(issuer_analysis(bond_data)) 
