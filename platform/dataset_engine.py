
import pandas as pd


def analyze_dataset(df):

    if df is None or df.empty:
        raise ValueError("The uploaded dataset is empty.")

    if len(df.columns) == 0:
        raise ValueError("No columns found in the dataset.")

    total_rows = len(df)
    total_columns = len(df.columns)

    missing_values = df.isnull().sum()
    duplicate_rows = int(df.duplicated().sum())

    numerical_columns = df.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    missing_percentage = (
        df.isnull().sum() / total_rows * 100
    ).round(2)

    column_information = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": missing_values.values,
        "Missing Percentage": missing_percentage.values,
        "Unique Values": df.nunique().values
    })

    return {
        "rows": total_rows,
        "columns": total_columns,
        "duplicates": duplicate_rows,
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "missing_values": missing_values.to_dict(),
        "column_info": column_information
    }
