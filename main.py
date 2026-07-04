import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import logging
from typing import Dict, Tuple

# -------------------- Logging Setup --------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s"
)
logger = logging.getLogger(__name__)

# -------------------- Configuration --------------------
RULES = {
    "input_file": "./assets/retail_sales_dataset.csv",
    "output_FileExcel": "./output/retail_sales_dataset.xlsx",
    "Output_csvFile": "./output/retail_sales_dataset.csv",
    "Chart_file": "./output/charts/",
    "charts_folder": "./output/charts/",
    "high_sales_limit": 100_000,
    "mid_sales_limit": 50_000,
}

# -------------------- Data Loading --------------------
def load_data(file_path: str) -> pd.DataFrame:
    """Load CSV and log basic info."""
    try:
        df = pd.read_csv(file_path)
        logger.info(f"Data loaded successfully from {file_path}")
        logger.info(f"Original Dataset:\n{df.head()}\n")
        logger.info(f"Info:\n{df.info()}\n")
        logger.info(f"Basic Statistics:\n{df.describe()}\n")
        logger.info(f"Missing Values Sum:\n{df.isnull().sum()}\n")
        return df
    except FileNotFoundError:
        logger.error(f"File not found: {file_path}")
        raise
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        raise

# -------------------- Data Cleaning --------------------
def data_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values, negatives, duplicates, dates, and text standardisation."""
    try:
        # ---- 1. Fill Missing Values ----
        df["Customer_Name"] = df["Customer_Name"].fillna("Unknown")
        df["Customer_Age"] = df["Customer_Age"].fillna(df["Customer_Age"].median())
        df["Price"] = df["Price"].fillna(df["Price"].median())
        df["Discount"] = df["Discount"].fillna(df["Discount"].median())
        df["Sales"] = df["Sales"].fillna(df["Sales"].median())
        df["Profit"] = df["Profit"].fillna(df["Profit"].median())
        df["Shipping_Cost"] = df["Shipping_Cost"].fillna(df["Shipping_Cost"].median())
        df["Delivery_Time_Days"] = df["Delivery_Time_Days"].fillna(df["Delivery_Time_Days"].median())
        df["Customer_Rating"] = df["Customer_Rating"].fillna(df["Customer_Rating"].median())

        # ---- 2. Remove logically invalid negative values ----
        # (In columns where negative is physically impossible)
        cols_to_remove_negative = ["Customer_Age", "Price", "Shipping_Cost", "Delivery_Time_Days", "Discount"]
        for col in cols_to_remove_negative:
            neg_count = (df[col] < 0).sum()
            if neg_count > 0:
                df = df[df[col] >= 0]
                logger.info(f"Removed {neg_count} rows with negative {col}. Remaining rows: {len(df)}")

        # ---- 3. Fix negative Quantity (Convert to absolute, because quantity is a count) ----
        neg_qty = (df["Quantity"] < 0).sum()
        if neg_qty > 0:
            logger.info(f"Converting {neg_qty} negative Quantity values to positive.")
            df["Quantity"] = df["Quantity"].abs()
            # Recalculate Sales because it was derived from Quantity
            df["Sales"] = df["Price"] * df["Quantity"]
            logger.info("Sales recalculated successfully using corrected Quantity.")

        # ---- 4. Ensure Customer_Rating is within valid range (e.g., 0 to 5) ----
        # If rating is negative or above 5, we cap or remove. Let's remove invalid ones.
        invalid_rating = ((df["Customer_Rating"] < 0) | (df["Customer_Rating"] > 5)).sum()
        if invalid_rating > 0:
            df = df[(df["Customer_Rating"] >= 0) & (df["Customer_Rating"] <= 5)]
            logger.info(f"Removed {invalid_rating} rows with invalid Customer_Rating (must be 0-5).")

        # ---- 5. Remove duplicates ----
        df.drop_duplicates(inplace=True)

        # ---- 6. Convert date and extract time features ----
        df["Order_Date"] = pd.to_datetime(df["Order_Date"])
        df["Year"] = df["Order_Date"].dt.year
        df["Month"] = df["Order_Date"].dt.month_name()
        df["Day"] = df["Order_Date"].dt.day_name()

        # ---- 7. Standardise text columns ----
        for col in ["Customer_Name", "Gender", "City", "Region"]:
            df[col] = df[col].str.title()

        logger.info("Data cleaning completed.")
        logger.info(f"After cleaning – missing values:\n{df.isnull().sum()}")
        logger.info(f"Final remaining rows: {len(df)}")
        return df
    except Exception as e:
        logger.error(f"Data cleaning error: {e}")
        raise

# -------------------- Feature Engineering --------------------
def feature_engineering(df: pd.DataFrame) -> Dict:
    """Create new features and return performance metrics."""
    performance = {}
    try:
        # Total bill (should now be positive)
        df["Total_Bill"] = df["Price"] * df["Quantity"]
        performance["Total_Bill"] = df["Total_Bill"].sum()
        logger.info(f"Total bill is: {performance['Total_Bill']}")

        # Profit margin (as a column)
        df["Profit_Margin"] = (df["Profit"] / df["Price"]) * 100
        performance["Overall_Profit_Margin"] = (df["Profit"].sum() / df["Price"].sum()) * 100 if df["Price"].sum() != 0 else 0
        logger.info(f"Overall profit margin is: {performance['Overall_Profit_Margin']}")

        # Average sales (scalar)
        performance["Average_Sales"] = df["Total_Bill"].mean()
        logger.info(f"Average sales is: {performance['Average_Sales']}")

        # Orders (each row is one order)
        df["Orders"] = 1
        performance["Total_Orders"] = df["Orders"].sum()
        logger.info(f"Total orders is: {performance['Total_Orders']}")

        performance["Average_Order"] = df["Total_Bill"].sum() / len(df) if len(df) > 0 else 0
        logger.info(f"Average order is: {performance['Average_Order']}")

        # Total profit / average profit
        performance["Total_Profit"] = df["Profit"].sum()
        logger.info(f"Total profit is: {performance['Total_Profit']}")

        performance["Average_Profit"] = df["Profit"].mean()
        logger.info(f"Average profit is: {performance['Average_Profit']}")

        # Monthly / Yearly order counts
        performance["Order_Month"] = df.groupby(df["Order_Date"].dt.month_name())["Orders"].sum()
        logger.info(f"Order month is: {performance['Order_Month']}")

        performance["Order_Year"] = df.groupby(df["Order_Date"].dt.year)["Orders"].sum()
        logger.info(f"Order year is: {performance['Order_Year']}")

        # Age group distribution
        performance["AgeGroup"] = df["Customer_Age"].value_counts()
        logger.info(f"Age group is: {performance['AgeGroup']}")

        # Gender distribution
        performance["no_of_male_female"] = df["Gender"].value_counts()
        logger.info(f"No of male female is: {performance['no_of_male_female']}")

        # Delivery status (add as column for later use)
        df["Delivery_Status"] = np.where(
            df["Delivery_Time_Days"] < 3, "In Transit",
            np.where(df["Delivery_Time_Days"] == 3, "Delivered", "Late Delivery")
        )
        logger.info("Delivery status column created.")

        logger.info("Feature engineering completed.")
        return performance
    except Exception as e:
        logger.error(f"Feature engineering error: {e}")
        raise


# -------------------- Business KPIs --------------------
def business_kpis(df: pd.DataFrame, performance: Dict) -> Dict:
    """Compute and store key performance indicators."""
    try:
        performance["Total_Revenue"] = df["Total_Bill"].sum()
        logger.info(f"Total revenue is: {performance['Total_Revenue']}")

        performance["Total_Profit"] = df["Profit"].sum()
        logger.info(f"Total profit is: {performance['Total_Profit']}")

        performance["Total_Orders"] = df["Orders"].sum()
        logger.info(f"Total orders is: {performance['Total_Orders']}")

        performance["Average_Order_Value"] = df["Total_Bill"].mean()
        logger.info(f"Average order value is: {performance['Average_Order_Value']}")

        performance["Avg_Customer_Rating"] = df["Customer_Rating"].mean()
        logger.info(f"Average customer rating is: {performance['Avg_Customer_Rating']}")

        # Return rate – convert "Yes"/"No" to 1/0 if exists
        if "Returned" in df.columns:
            # If Returned is object with Yes/No, map to 1/0
            if df["Returned"].dtype == object:
                df["Returned_Binary"] = df["Returned"].map({"Yes": 1, "No": 0}).fillna(0)
            else:
                df["Returned_Binary"] = df["Returned"]
            performance["Return_Rate"] = df["Returned_Binary"].mean()
            logger.info(f"Return rate is: {performance['Return_Rate']}")
        else:
            logger.warning("'Returned' column not found. Setting return rate to 0.")
            performance["Return_Rate"] = 0

        # Profit margin (again, for KPI)
        performance["Profit_Margin_Percent"] = (df["Profit"].sum() / df["Price"].sum()) * 100 if df["Price"].sum() != 0 else 0
        logger.info(f"Profit margin percent is: {performance['Profit_Margin_Percent']}")

        logger.info("Business KPIs computed.")
        return performance
    except Exception as e:
        logger.error(f"Business KPIs error: {e}")
        raise


# -------------------- Product Analysis --------------------
def product_analysis(df: pd.DataFrame) -> Dict:
    """Top/worst products, category-wise performance, discount impact."""
    result = {}
    try:
        result["top10_products"] = df.groupby("Product")["Total_Bill"].sum().sort_values(ascending=False).head(10)
        logger.info(f"Top 10 products is:\n\n {result['top10_products']}")

        result["Low5_products"] = df.groupby("Product")["Total_Bill"].sum().sort_values().head(5)
        logger.info(f"Low 5 products is:\n\n {result['Low5_products']}")

        result["Category_wise_sales"] = df.groupby("Category")["Total_Bill"].sum().sort_values(ascending=False)
        logger.info(f"Category wise sales is:\n\n {result['Category_wise_sales']}")

        result["Category_wise_profit"] = df.groupby("Category")["Profit"].sum().sort_values(ascending=False)
        logger.info(f"Category wise profit is:\n\n {result['Category_wise_profit']}")

        result["Discount_Impact"] = df.groupby("Product")["Discount"].sum().sort_values(ascending=False)
        logger.info(f"Discount impact is: {result['Discount_Impact']}")

        return result
    except Exception as e:
        logger.error(f"Product analysis error: {e}")
        raise

# -------------------- Customer Analysis --------------------
def customer_analysis(df: pd.DataFrame, rules: Dict) -> Tuple[pd.DataFrame, Dict]:
    """Segment customers, top/worst, gender & age analysis."""
    try:
        customer_insights = {}

        # Top & worst customers
        customer_insights["Top_5_Customers"] = df[["Customer_Name", "Total_Bill"]].sort_values(by="Total_Bill", ascending=False).head(5)
        logger.info(f"Top 5 customers is:\n\n {customer_insights['Top_5_Customers']}")

        customer_insights["Worst_5_Customers"] = df[["Customer_Name", "Total_Bill"]].sort_values(by="Total_Bill").head(5)
        logger.info(f"Worst 5 customers is:\n\n {customer_insights['Worst_5_Customers']}")

        # Segmentation
        df["Customer_Segmentation"] = np.where(
            df["Total_Bill"] > rules["high_sales_limit"], "High_level_Customer",
            np.where(df["Total_Bill"] >= rules["mid_sales_limit"], "Middle_level_Customer", "Low_level_Customer")
        )
        logger.info("Customer segmentation column created.")

        customer_insights["Segment_Distribution"] = df["Customer_Segmentation"].value_counts()
        logger.info(f"Segment distribution is:\n\n {customer_insights['Segment_Distribution']}")
    
        # Gender-wise analysis (aggregated)
        customer_insights["Gender_wise_analysis"] = df.groupby("Gender").agg({
            "Quantity": ["sum", "mean"],
            "Price": ["sum", "mean"],
            "Discount": ["sum", "mean"],
            "Sales": ["sum", "mean"],
            "Profit": ["sum", "mean"],
        })
        logger.info(f"Gender wise analysis is:\n\n {customer_insights['Gender_wise_analysis']}")
    
        # Age-wise analysis
        customer_insights["Age_wise_analysis"] = df.groupby("Customer_Age").agg({
            "Quantity": ["sum", "mean"],
            "Price": ["sum", "mean"],
            "Discount": ["sum", "mean"],
            "Sales": ["sum", "mean"],
            "Profit": ["sum", "mean"],
        })
        logger.info(f"Age wise analysis is:\n\n {customer_insights['Age_wise_analysis']}")
    
        logger.info("Customer analysis completed.")
        return df, customer_insights
    except Exception as e:
        logger.error(f"customer analysis error: {e}")
        raise



# -------------------- Regional Analysis --------------------
def regional_analysis(df: pd.DataFrame) -> Dict:
    """City and region wise sales and profit."""
    try:
        regional_result = {}
        regional_result["city_wise_sales"] = df.groupby("City")["Total_Bill"].sum().sort_values(ascending=False)
        logger.info(f"City wise sales is:\n\n {regional_result['city_wise_sales']}")
        regional_result["Region_wise_sales"] = df.groupby("Region")["Total_Bill"].sum().sort_values(ascending=False)
        logger.info(f"Region wise sales is:\n\n {regional_result['Region_wise_sales']}")
        regional_result["city_wise_profit"] = df.groupby("City")["Profit"].sum().sort_values(ascending=False)
        logger.info(f"City wise Profit is:\n\n {regional_result['city_wise_profit']}")
        regional_result["Region_wise_profit"] = df.groupby("Region")["Profit"].sum().sort_values(ascending=False)
        logger.info(f"Region wise Profit is:\n\n {regional_result['Region_wise_profit']}")
        return regional_result
    except Exception as e:
        logger.error(f"Regional analysis error: {e}")
        raise

# -------------------- Advanced Analysis --------------------
def advanced_analysis(df: pd.DataFrame) -> Dict:
    """Monthly/yearly trends, correlation, delivery performance."""
    try:
        advanced = {}
    
        # Monthly trend (numeric month for order)
        advanced["Monthly_wise_analysis"] = df.groupby(df["Order_Date"].dt.month).agg({
            "Quantity": ["sum", "mean"],
            "Price": ["sum", "mean"],
            "Discount": ["sum", "mean"],
            "Sales": ["sum", "mean"],
            "Profit": ["sum", "mean"],
            "Region": "count"
        })
        logger.info(f"Monthly wise analysis is:\n\n {advanced['Monthly_wise_analysis']}")
    
        # Yearly trend
        advanced["Yearly_wise_analysis"] = df.groupby(df["Order_Date"].dt.year).agg({
            "Quantity": ["sum", "mean"],
            "Price": ["sum", "mean"],
            "Discount": ["sum", "mean"],
            "Sales": ["sum", "mean"],
            "Profit": ["sum", "mean"],
            "Region": "count"
        })
        logger.info(f"Yearly wise analysis is:\n\n {advanced['Yearly_wise_analysis']}")
    
    
        # Correlation matrix (select numeric columns)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        advanced["Correlation"] = df[numeric_cols].corr()
        logger.info(f"Advanced Correlation is:\n\n {advanced['Correlation']}")
    
        # Delivery performance
        advanced["Delivery_Status_Distribution"] = df["Delivery_Status"].value_counts()
    
        logger.info("Advanced analysis completed.")
        return advanced
    except Exception as e:
        logger.error(f"Advanced analysis error: {e}")
        raise
    

# -------------------- Visualization --------------------
def visualization(df: pd.DataFrame, product_result: Dict, regional_result: Dict,
                  customer_insights: Dict, advanced: Dict, save_folder: str):
    """Generate and save all required charts."""
    os.makedirs(save_folder, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="muted")
    fig_size = (12, 6)

    # 1. Top 10 products
    plt.figure(figsize=fig_size)
    top10 = product_result["top10_products"].reset_index()
    if not top10.empty:
        sns.barplot(data=top10, x="Total_Bill", y="Product", palette="Blues_r")
        plt.title("Top 10 Products by Total Sales", fontsize=14, fontweight="bold")
        plt.xlabel("Total Sales ($)")
        plt.ylabel("Product")
        plt.tight_layout()
        plt.savefig(f"{save_folder}01_top_products.png", dpi=150)
    plt.close()

    # 2. Region wise sales
    plt.figure(figsize=fig_size)
    region_data = regional_result["Region_wise_sales"].reset_index()
    if not region_data.empty:
        sns.barplot(data=region_data, x="Region", y="Total_Bill", palette="Set2")
        plt.title("Region Wise Sales Performance", fontsize=14, fontweight="bold")
        plt.xlabel("Region")
        plt.ylabel("Total Sales ($)")
        plt.tight_layout()
        plt.savefig(f"{save_folder}02_region_performance.png", dpi=150)
    plt.close()

    # 3. Monthly sales trend
    monthly_agg = advanced["Monthly_wise_analysis"].reset_index()
    if not monthly_agg.empty:
        monthly_agg.columns = ["Month", "Quantity_sum", "Quantity_mean", "Price_sum", "Price_mean",
                               "Discount_sum", "Discount_mean", "Sales_sum", "Sales_mean",
                               "Profit_sum", "Profit_mean", "Region_count"]
        plt.figure(figsize=fig_size)
        sns.lineplot(data=monthly_agg, x="Month", y="Sales_sum", marker="o", color="steelblue", linewidth=2.5)
        plt.title("Monthly Sales Trend", fontsize=14, fontweight="bold")
        plt.xlabel("Month Number")
        plt.ylabel("Total Sales ($)")
        plt.xticks(range(1, 13))
        plt.tight_layout()
        plt.savefig(f"{save_folder}03_monthly_trend.png", dpi=150)
        plt.close()

    # 4. Customer Segment Distribution (Pie)
    segment_dist = customer_insights["Segment_Distribution"]
    if not segment_dist.empty:
        plt.figure(figsize=(7, 7))
        plt.pie(segment_dist.values, labels=segment_dist.index, autopct="%1.1f%%",
                startangle=140, colors=sns.color_palette("pastel"))
        plt.title("Customer Segment Distribution", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(f"{save_folder}04_customer_segments.png", dpi=150)
        plt.close()

    # 5. Correlation Heatmap
    corr = advanced["Correlation"]
    if not corr.empty and not corr.isnull().all().all():
        plt.figure(figsize=(9, 7))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5, square=True)
        plt.title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(f"{save_folder}05_correlation_heatmap.png", dpi=150)
        plt.close()

    # 6. Profit Margin by Region (box plot)
    if "Profit_Margin" in df.columns and not df["Profit_Margin"].isnull().all():
        plt.figure(figsize=fig_size)
        sns.boxplot(data=df, x="Region", y="Profit_Margin", palette="Set3")
        plt.title("Profit Margin Distribution by Region", fontsize=14, fontweight="bold")
        plt.xlabel("Region")
        plt.ylabel("Profit Margin (%)")
        plt.tight_layout()
        plt.savefig(f"{save_folder}06_profit_margin_region.png", dpi=150)
        plt.close()

    logger.info("All visualizations saved.")

# -------------------- Export Reports --------------------
def export_reports(df: pd.DataFrame, performance: Dict, regional_result: Dict,
                   advanced: Dict, product_result: Dict, customer_insights: Dict,
                   save_excel: str, save_csv: str):
    """Export all analysis results to Excel and CSV."""
    os.makedirs(os.path.dirname(save_excel), exist_ok=True)

    # KPI DataFrame
    kpi_data = {
        "Metric": [
            "Total Revenue", "Total Profit", "Average Sales",
            "Average Profit", "Average Order Value", "Total Orders",
            "Overall Profit Margin %", "Return Rate"
        ],
        "Value": [
            performance["Total_Revenue"],
            performance["Total_Profit"],
            performance["Average_Sales"],
            performance["Average_Profit"],
            performance["Average_Order_Value"],
            performance["Total_Orders"],
            performance["Overall_Profit_Margin"],
            performance["Return_Rate"]
        ]
    }
    kpi_df = pd.DataFrame(kpi_data)
    kpi_df["Value"] = kpi_df["Value"].round(2)

    try:
        with pd.ExcelWriter(save_excel, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name="Cleaned_Data", index=False)
            kpi_df.to_excel(writer, sheet_name="Business_KPIs", index=False)
            product_result["top10_products"].to_excel(writer, sheet_name="Top_10_Products", index=False)
            product_result["Low5_products"].to_excel(writer, sheet_name="Worst_5_Products", index=False)
            product_result["Category_wise_sales"].to_excel(writer, sheet_name="Category_wise_sales")
            product_result["Category_wise_profit"].to_excel(writer, sheet_name="Category_wise_profit")
            regional_result["Region_wise_sales"].to_excel(writer, sheet_name="Region_wise_sales")
            regional_result["city_wise_sales"].to_excel(writer, sheet_name="City_wise_sales")
            regional_result["city_wise_profit"].to_excel(writer, sheet_name="City_wise_profit")
            regional_result["Region_wise_profit"].to_excel(writer, sheet_name="Region_wise_profit")
            advanced["Monthly_wise_analysis"].to_excel(writer, sheet_name="Monthly_Trend")
            advanced["Yearly_wise_analysis"].to_excel(writer, sheet_name="Yearly_Trend")
            advanced["Correlation"].to_excel(writer, sheet_name="Correlation_Matrix")
            customer_insights["Segment_Distribution"].to_excel(writer, sheet_name="Customer_Segments")
            customer_insights["Gender_wise_analysis"].to_excel(writer, sheet_name="Gender_Analysis")
            customer_insights["Age_wise_analysis"].to_excel(writer, sheet_name="Age_Analysis")

        print(f"✓ Excel report saved: {save_excel}")

        df.to_csv(save_csv, index=False)
        print(f"✓ CSV saved: {save_csv}")

        logger.info("All reports exported successfully.")
    except Exception as e:
        logger.error(f"Export failed: {e}")
        raise

# -------------------- Main Pipeline --------------------
def main():
    try:
        print("\n\n===================================================================================================================================")
        print("====================================================   Load Data      =============================================================")
        print("===================================================================================================================================\n\n")
        df = load_data(RULES["input_file"])

        print("\n\n===================================================================================================================================")
        print("====================================================   Data Cleaning      =========================================================")
        print("===================================================================================================================================\n\n")
        df = data_cleaning(df)

        print("\n\n===================================================================================================================================")
        print("====================================================   Feature Engineering      ===================================================")
        print("===================================================================================================================================\n\n")
        performance = feature_engineering(df)

        print("\n\n===================================================================================================================================")
        print("====================================================   Business KPIS     ==========================================================")
        print("===================================================================================================================================\n\n")
        performance = business_kpis(df, performance)

        print("\n\n===================================================================================================================================")
        print("====================================================   Product Analysis     =======================================================")
        print("===================================================================================================================================\n\n")
        product_result = product_analysis(df)

        print("\n\n===================================================================================================================================")
        print("====================================================   Customer Analysis      =====================================================")
        print("===================================================================================================================================\n\n")
        df, customer_insights = customer_analysis(df, RULES)

        print("\n\n===================================================================================================================================")
        print("====================================================   Regional Analysis      =====================================================")
        print("===================================================================================================================================\n\n")
        regional_result = regional_analysis(df)

        print("\n\n===================================================================================================================================")
        print("====================================================   Advanced Analysis      =====================================================")
        print("===================================================================================================================================\n\n")
        advanced = advanced_analysis(df)

        print("\n\n===================================================================================================================================")
        print("====================================================   Visualization      =========================================================")
        print("===================================================================================================================================\n\n")
        visualization(df, product_result, regional_result, customer_insights, advanced, RULES["Chart_file"])

        print("\n\n===================================================================================================================================")
        print("====================================================   Export Reports      ========================================================")
        print("===================================================================================================================================\n\n")
        export_reports(df, performance, regional_result, advanced, product_result, customer_insights,
                       RULES["output_FileExcel"], RULES["Output_csvFile"])

        logger.info("Pipeline execution completed successfully.")
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        raise

if __name__ == "__main__":
    main()