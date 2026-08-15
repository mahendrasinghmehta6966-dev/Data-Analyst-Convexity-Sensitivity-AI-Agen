import pandas as pd


def portfolio_summary(df):
    """
    Returns important portfolio statistics.
    """

    summary = {
        "Total Bonds": int(len(df)),
        "Total Market Value (INR)": float(round(df["MarketValue_INR"].sum(), 2)),
        "Average Yield (%)": float(round(df["YieldToMaturity"].mean(), 2)),
        "Average Duration": float(round(df["ModifiedDuration"].mean(), 2)),
        "Average Convexity": float(round(df["Convexity"].mean(), 2))
    }

    return summary


def top_duration_bonds(df, top_n=10):
    """
    Returns bonds with the highest Modified Duration.
    """

    return (
        df[
            [
                "BondID",
                "Issuer",
                "CreditRating",
                "ModifiedDuration",
                "YieldToMaturity",
                "MarketValue_INR",
            ]
        ]
        .sort_values(by="ModifiedDuration", ascending=False)
        .head(top_n)
    )


def top_yield_bonds(df, top_n=10):
    """
    Returns bonds with the highest Yield to Maturity.
    """

    return (
        df[
            [
                "BondID",
                "Issuer",
                "CreditRating",
                "YieldToMaturity",
                "ModifiedDuration",
                "MarketValue_INR",
            ]
        ]
        .sort_values(by="YieldToMaturity", ascending=False)
        .head(top_n)
    )


def credit_rating_distribution(df):
    """
    Returns the count of bonds by Credit Rating.
    """

    return df["CreditRating"].value_counts()
def sector_analysis(df):
    """
    Returns sector-wise portfolio analysis.
    """

    sector_df = (
        df.groupby("Sector")
        .agg(
            Total_Bonds=("BondID", "count"),
            Total_Market_Value=("MarketValue_INR", "sum"),
            Average_Yield=("YieldToMaturity", "mean"),
            Average_Duration=("ModifiedDuration", "mean"),
        )
        .round(2)
        .sort_values(by="Total_Market_Value", ascending=False)
    )

    return sector_df

def issuer_analysis(df, top_n=10):
    """
    Returns issuer-wise portfolio analysis.
    """

    issuer_df = (
        df.groupby("Issuer")
        .agg(
            Total_Bonds=("BondID", "count"),
            Total_Market_Value=("MarketValue_INR", "sum"),
            Average_Yield=("YieldToMaturity", "mean"),
            Average_Duration=("ModifiedDuration", "mean"),
        )
        .round(2)
        .sort_values(by="Total_Market_Value", ascending=False)
        .head(top_n)
    )

    return issuer_df