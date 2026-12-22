# Data Science

Data-science learning notebooks by Raju Sharma: pandas practice, exploratory data analysis (EDA) on public/sample datasets, data-visualization practice, and introductory linear regression. These are practice/learning projects, not production models.

## Pandas practice

| Notebook | What it covers | Data |
| --- | --- | --- |
| [pandas/Seriea.ipynb](pandas/Seriea.ipynb) | Creating and working with pandas Series | Built in the notebook |
| [pandas/DataFrame.ipynb](pandas/DataFrame.ipynb) | Creating DataFrames (from lists/dicts) and basic operations | Built in the notebook |

## Projects

| Project | Notebook | What it covers | Dataset in repo |
| --- | --- | --- | --- |
| Diwali sales analysis | [projects/Diwali_Sales_analysis/Diwali_sales_Analysis.ipynb](projects/Diwali_Sales_analysis/Diwali_sales_Analysis.ipynb) | EDA and charts on Diwali-season sales (gender, age group, state, occupation, product category) | `Sales Data.csv` (about 11,251 rows) |
| HR data analysis | [projects/HR_DATA_ANALYSIS_PROJECT/HR_DATA_ANALYSIS.ipynb](projects/HR_DATA_ANALYSIS_PROJECT/HR_DATA_ANALYSIS.ipynb) | Department/location/status breakdowns, average salary by department and job title, resigned vs terminated counts | **Missing:** the notebook reads `HR_Data_MNC_Data.csv`, which is not in this repo — add that file next to the notebook to run it |
| Netflix analysis | [projects/Netflix_analysis/netflix_analysis.ipynb](projects/Netflix_analysis/netflix_analysis.ipynb) | EDA on a Netflix catalogue dataset (titles, ratings, duration, release years) | `Netflix Dataset.csv` (about 7,791 rows) |
| Weather analysis | [projects/Weather_Analysis/Weather_Project.ipynb](projects/Weather_Analysis/Weather_Project.ipynb) | Exploring hourly weather observations (temperature, humidity, wind, visibility, pressure) | `Project 1 - Weather Dataset.csv` (about 8,784 rows) |
| Data visualization practice | [projects/DataVisulization/DataVisulization.ipynb](projects/DataVisulization/DataVisulization.ipynb) | Matplotlib/Seaborn/Plotly chart practice | Seaborn's built-in `tips` dataset (downloaded/cached by seaborn) |
| Visualization mini-project | [projects/DataVisulization/practice/miniproject.ipynb](projects/DataVisulization/practice/miniproject.ipynb) | Scatter plot of study hours vs marks for 5 sample students | Built in the notebook |
| Package prediction (linear regression) | [projects/Linear_regration/Package_predection/pckeage_predcation.ipynb](projects/Linear_regration/Package_predection/pckeage_predcation.ipynb) | Predicting placement package (LPA) from CGPA with scikit-learn `LinearRegression`; asks for a CGPA input | `placement_data.csv` (200 rows) |
| Placement data analysis | [projects/Linear_regration/canada_per_capita_income/Placement_data_anlysis.ipynb](projects/Linear_regration/canada_per_capita_income/Placement_data_anlysis.ipynb) | EDA + linear regression on the same CGPA/package placement data | Reads `../Package_predection/placement_data.csv` |
| Canada per-capita income | [projects/Linear_regration/canada_per_capita_income/Untitled.ipynb](projects/Linear_regration/canada_per_capita_income/Untitled.ipynb) | Linear regression of Canada per-capita income by year | `canada_per_capita_income.csv` (47 rows) |

Folder and file names are kept as originally created (including a few spelling quirks) so existing links keep working.

## Run

```bash
pip install -r requirements.txt
jupyter notebook
```

Open a notebook and run it from its own folder so the relative CSV paths resolve. The HR notebook additionally needs the missing `HR_Data_MNC_Data.csv` mentioned above.

## Author

**Raju Sharma** — B.Tech CSE '27, Delhi, India

- LinkedIn: [linkedin.com/in/rajukumarlinkd](https://www.linkedin.com/in/rajukumarlinkd)
- Portfolio: [devraju.netlify.app](https://devraju.netlify.app)
- GitHub: [@rajusharmadata](https://github.com/rajusharmadata)
