# 🌾 Rice Business Analytics

An end-to-end **Rice Business Analytics** project developed using Python to analyse rice market trends, demand, supply, pricing, regional performance, trade activities, and climate-related insights.

This project involves data cleaning, preprocessing, exploratory data analysis, and the development of an interactive five-page dashboard to generate meaningful business insights.

---

## 📌 Project Overview

The main objective of this project is to analyse rice market data and understand the relationship between demand, supply, pricing, regional performance, rice varieties, trade activities, and climate conditions.

The project transforms raw and inconsistent data into a structured dataset and presents business insights through an interactive dashboard.

## 📂 Dataset

This project uses the **Rice Price Dirty Dataset**, sourced from Kaggle.

- **Dataset Name:** Rice Price Dirty Dataset
- **Platform:** Kaggle
- **Dataset Link:** [Rice Price Dirty Dataset – Kaggle](https://www.kaggle.com/datasets/abhishekkaggle8585/rice-price-dirty-dataset)

The original dataset was used for data cleaning, preprocessing, exploratory data analysis, and rice market analytics.

**Data Preparation Includes:**
- Handling missing values.
- Identifying and removing duplicate records.
- Handling duplicate Rice IDs.
- Standardising categorical values.
- Handling missing and invalid numerical values.
- Reconstructing missing dates.
- Creating additional calendar columns.
- Performing data quality validation.
- Identifying outliers using the IQR method.

## 🎯 Business Requirements

- Analyse the rice market across different regions and rice varieties.
- Evaluate market demand and supply patterns.
- Identify regions experiencing supply shortages or surpluses.
- Analyse rice price trends over time.
- Compare demand, supply, and pricing across rice varieties.
- Understand import and export activity across regions.
- Explore the relationship between climate conditions and rice market performance.
- Provide insights to support business planning and market-related decisions.

## ⚙️ Functional Requirements

- Clean and prepare the raw rice market dataset.
- Handle missing values, duplicate records, and inconsistent data.
- Validate data quality after cleaning.
- Perform exploratory data analysis using Python.
- Calculate key business metrics, including average price, total demand, total supply, and supply coverage.
- Analyse year-wise, quarterly, and monthly trends.
- Provide interactive filters for Year, Month, Region, Rice Variety, and Trade Type.
- Support navigation across five dashboard pages.
- Provide interactive charts with hover information and cross-filtering.
- Allow users to clear all selected filters.
- Export all five dashboard pages into a single PDF file.

## 📊 Dashboard Pages

The interactive dashboard contains five pages:

### 1️⃣ Introduction
- Project introduction.
- Business context.
- Project objectives.
- Overview of the analysis.

### 2️⃣ Executive Market Overview
- Overall market performance.
- Total demand and supply.
- Supply coverage.
- Average rice price.
- Monthly demand and supply trends.
- Monthly price trends.
- Year-over-year analysis.
- Key market insights.

### 3️⃣ Regional Performance
- Regional demand and supply comparison.
- Regional supply gap analysis.
- Average price by region.
- Region-wise rice supply coverage.
- Quarterly supply coverage.
- Identification of regions requiring attention.

### 4️⃣ Variety & Pricing Analysis
- Rice variety performance.
- Average price by rice variety.
- Demand and supply comparison.
- Shortage risk analysis.
- Quarterly price trends.
- Rice price distribution.

### 5️⃣ Trade, Climate & Market Insights
- Import and export analysis.
- Trade activity by region.
- Quarterly trade trends.
- Price comparison by rice variety and trade type.
- Rainfall and demand relationship.
- Temperature and supply relationship.
- Climate-related market insights.

## 🛠️ Tools & Technologies

| Technology | Purpose |
|---|---|
| 🐍 Python | Primary programming language |
| 🐼 Pandas | Data cleaning and manipulation |
| 🔢 NumPy | Numerical operations |
| 📊 Matplotlib | Data visualisation and dashboard development |
| 📗 Jupyter Notebook | Data cleaning and analysis |
| 💻 Visual Studio Code | Development environment |
| 📂 OpenPyXL | Excel file handling |

## 📁 Project Structure

```text
Rice-Business-Analytics/
│
├── 01_Dataset/
│   ├── Raw_Data_Rice.xlsx
│   └── rice_market_cleaned.csv
│
├── 02_Python_Code/
│   ├── 01_Data_Cleaning.ipynb
│   ├── 02_Dashboard_Visualization.py
│   └── requirements.txt
│
├── 03_Dashboard_Screenshots/
│   ├── Page_01_Introduction.png
│   ├── Page_02_Executive_Overview.png
│   ├── Page_03_Regional_Performance.png
│   ├── Page_04_Variety_Pricing.png
│   └── Page_05_Trade_Climate.png
│
├── 04_Documentation/
│   ├── 01_Project_Documentation.docx
│   ├── 02_Project_Documentation.pdf
│   └── 03_Data_Dictionary.xlsx
│
└── 05_Output/
    ├── rice_data_cleaning_report.txt
    ├── Rice_Business_Analytics_Dashboard.pdf
    └── README.md
```

## 🚀 Key Highlights

- End-to-end data cleaning and preparation.
- Data quality validation.
- Exploratory data analysis.
- Interactive five-page dashboard.
- Business-focused KPIs and visualisations.
- Regional demand and supply analysis.
- Rice variety and pricing comparison.
- Import and export analysis.
- Climate-related market analysis.
- Interactive filters and dashboard navigation.
- PDF export functionality.

## 👨‍💻 Author

**Revanth Narindi**

🔗 **LinkedIn:** [Connect with me on LinkedIn](https://www.linkedin.com/in/revanth-narindi/)

---

⭐ If you find this project interesting, feel free to explore the repository and share your feedback.

**Thank you for visiting my project!** 🌾
