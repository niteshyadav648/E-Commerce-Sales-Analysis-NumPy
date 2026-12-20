
import numpy as np

# ==========================================
# E-COMMERCE SALES DATA ANALYSIS USING NUMPY
# ==========================================

# Dataset
products = np.array([
    "Laptop", "Mobile", "Tablet",
    "Headphones", "Smartwatch"
])

sales = np.array([
    [10, 12, 15, 18, 20],
    [25, 30, 28, 35, 40],
    [12, 15, 18, 20, 22],
    [30, 35, 32, 40, 45],
    [15, 18, 20, 22, 25]
])

prices = np.array([50000, 20000, 15000, 3000, 5000])

months = np.array(["Jan", "Feb", "Mar", "Apr", "May"])


# ==========================================
# PART A: BASIC DATA ANALYSIS
# ==========================================

print("\n--- PART A: BASIC ANALYSIS ---")

print("Shape:", sales.shape)
print("Dimensions:", sales.ndim)
print("Total Elements:", sales.size)

# 1. Total units sold by each product
product_total = np.sum(sales, axis=1)
print("Product-wise Total Sales:", product_total)

# 2. Total units sold in each month
monthly_total = np.sum(sales, axis=0)
print("Monthly Total Sales:", monthly_total)

# 3. Average monthly sales of each product
print("Product-wise Average:", np.mean(sales, axis=1))

# 4. Overall units sold
print("Overall Units Sold:", np.sum(sales))


# ==========================================
# PART B: REVENUE ANALYSIS
# ==========================================

print("\n--- PART B: REVENUE ANALYSIS ---")

# 5. Total revenue of each product
revenue = prices * product_total
print("Product-wise Revenue:", revenue)

# 6. Monthly revenue
monthly_product_revenue = sales * prices[:, np.newaxis]
monthly_revenue = np.sum(monthly_product_revenue, axis=0)
print("Monthly Revenue:", monthly_revenue)

# 7. Overall revenue
print("Overall Revenue:", np.sum(revenue))

# 8. Highest revenue product
print("Highest Revenue Product:", products[np.argmax(revenue)])

# 9. Lowest revenue product
print("Lowest Revenue Product:", products[np.argmin(revenue)])


# ==========================================
# PART C: FILTERING AND SORTING
# ==========================================

print("\n--- PART C: FILTERING AND SORTING ---")

# 10. Products with more than 100 units sold
print("Products with Sales > 100:",
      products[product_total > 100])

# 11. Months with more than 30 units sold
print("Months with Sales > 30:",
      months[monthly_total > 30])

# 12. Products having any monthly revenue above 20,000
condition = np.any(monthly_product_revenue > 20000, axis=1)
print("Products with Monthly Revenue > 20000:",
      products[condition])

# 13. Top 3 products by units sold
top_3_indices = np.argsort(product_total)[-3:][::-1]
print("Top 3 Products:", products[top_3_indices])

# 14. Products sorted by revenue (descending)
revenue_indices = np.argsort(revenue)[::-1]
print("Revenue Ranking:", products[revenue_indices])


# ==========================================
# PART D: ADVANCED NUMPY OPERATIONS
# ==========================================

print("\n--- PART D: ADVANCED OPERATIONS ---")

# 15. Transpose
print("Transpose:\n", sales.T)

# 16. Flatten array
print("Flattened Array:", sales.flatten())

# 17. Copy vs View
copy_array = sales.copy()
view_array = sales.view()

original_value = sales[0, 0]
view_array[0, 0] = 999

print("Original after view change:", sales[0, 0])
print("Copy remains unchanged:", copy_array[0, 0])

# Restore original dataset
view_array[0, 0] = original_value

# 18. Broadcasting: increase monthly sales by growth factors
growth = np.array([1.1, 1.2, 1.1, 1.15, 1.2])
increased_sales = sales * growth
print("Sales after Growth:\n", increased_sales)

# 19. Unique values and their frequency
unique_values, counts = np.unique(sales, return_counts=True)
print("Unique Sales:", unique_values)
print("Frequency:", counts)


# ==========================================
# PART E: MORE NUMPY FUNCTIONS
# ==========================================

print("\n--- PART E: MORE NUMPY FUNCTIONS ---")

# 20. Find sales greater than 35
row, col = np.where(sales > 35)
print("Products with Sales > 35:", products[row])
print("Months:", months[col])

# 21. Clip sales between 15 and 40
print("Clipped Sales:\n", np.clip(sales, 15, 40))

# 22. Randomly select 3 products
print("Random Products:", np.random.choice(products, 3, replace=False))

# 23. Handle missing values
sales_missing = sales.astype(float).copy()
sales_missing[0, 0] = np.nan

print("Mean ignoring missing values:", np.nanmean(sales_missing))


# ==========================================
# PART F: FINAL BUSINESS REPORT
# ==========================================

def final_report():

    print("\n========== FINAL BUSINESS REPORT ==========")

    print("Overall Revenue:", np.sum(revenue))

    print("Best Selling Product:",
          products[np.argmax(product_total)])

    print("Highest Revenue Product:",
          products[np.argmax(revenue)])

    print("Best Sales Month:",
          months[np.argmax(monthly_total)])

    print("Average Units Sold Per Product:",
          np.mean(sales, axis=1))

    print("============================================")


final_report()
