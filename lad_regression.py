import pandas as pd
import numpy as np
import re
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os

feature_mapping = {
    "crimcp": "crim",
    "zncp": "zn",
    "induscp": "indus",
    "chascp": "chas",
    "noxcp": "nox",
    "rmcp": "rm",
    "agecp": "age",
    "discp": "dis",
    "radcp": "rad",
    "taxcp": "tax",
    "ptratiocp": "ptratio",
    "bcp": "b",
    "lstatcp": "lstat"
}

def load_rules_from_csv(rule_files):
    """
    Load rules from all CSV files.
    Each CSV is assumed to have a header with at least a 'rule' column and optionally a 'source_index' column.
    The function returns a tuple containing:
        1. A list of unique rule strings.
        2. A dictionary mapping each rule to its source_index.
    """
    all_rules = set()
    rule_to_source_index = {}
    
    for file in rule_files:
        df = pd.read_csv(file)
        # Extract only the 'rule' column and optionally the 'source_index' column
        for _, row in df.iterrows():
            rule = row['rule'].strip()
            if rule:
                all_rules.add(rule)
                if 'source_index' in df.columns:
                    rule_to_source_index[rule] = row['source_index']
    
    return list(all_rules), rule_to_source_index

def rule_to_function(rule):
    """
    Converts a rule string into a function that checks the rule.
    The rule is assumed to be a conjunction (AND) of conditions separated by '&'.
    Each condition is of one of the following forms:
        "feature_name >= threshold_value"  or "feature_name < threshold_value"
    Returns a function that takes a pandas Series (a row) and returns 1 if
    all conditions are met, else 0.
    """
    # Split the rule by the '&' operator into individual conditions
    conditions = [cond.strip() for cond in rule.split('&')]
    
    def rule_func(row):
        for cond in conditions:
            m = re.match(r'(\w+)\s*(>=|<)\s*([\d.]+)', cond)
            if not m:
                raise ValueError(f"Condition not recognized: {cond}")
            feature, operator, threshold_str = m.groups()
            threshold = float(threshold_str)
            
            # Map the feature name to the dataset column name
            if feature in feature_mapping:
                feature = feature_mapping[feature]
            
            # Evaluate condition depending on the operator
            if operator == '>=':
                if row[feature] < threshold:
                    return 0
            elif operator == '<':
                if row[feature] >= threshold:
                    return 0
        return 1
    return rule_func

def generate_binary_feature_matrix(data, rule_functions, rules_to_source_index, all_rules):
    """
    Given a data DataFrame (with features), a list of rule functions, and a mapping of rules to source indices,
    compute a new DataFrame of binary features. Each column corresponds to one rule.
    Also, track the source_index of each rule in the final binary matrix.

    Returns:
        pd.DataFrame: Binary feature matrix.
        dict: Mapping of column names to source indices.
    """
    n = data.shape[0]
    n_rules = len(rule_functions)
    binary_matrix = np.zeros((n, n_rules))
    column_to_source_index = {}

    # Apply each rule function to every row in the data.
    for j, func in enumerate(rule_functions):
        # .apply returns a Series which we store as a column.
        binary_matrix[:, j] = data.apply(func, axis=1)
        # Track the source index of the rule
        column_name = f"pattern_{j+1}"
        column_to_source_index[column_name] = rules_to_source_index.get(all_rules[j], None)

    # Name the columns as pattern_1, pattern_2, ...
    return pd.DataFrame(binary_matrix, columns=column_to_source_index.keys()), column_to_source_index

def preprocess_binary_feature_matrix(X_patterns, y, column_to_source_index, min_support=0.01, max_support=0.99, min_correlation=0.1):
    """
    Preprocess the binary feature matrix by applying the following steps:
    1. Remove patterns with low or high support.
    2. Remove duplicate patterns.
    3. Remove patterns with low correlation to the target variable.
    4. Remove highly correlated patterns (redundant patterns).
    5. Select the top patterns based on feature importance using a linear regression model.

    Parameters:
        X_patterns (pd.DataFrame): Binary feature matrix (patterns as columns).
        y (pd.Series): Target variable.
        column_to_source_index (dict): Mapping of column names to source indices.
        min_support (float): Minimum support threshold (default: 0.01).
        max_support (float): Maximum support threshold (default: 0.99).
        min_correlation (float): Minimum correlation threshold with the target variable (default: 0.1).

    Returns:
        pd.DataFrame: Preprocessed binary feature matrix.
        dict: Updated column_to_source_index after preprocessing.
    """
    # Step 1: Remove patterns with low or high support
    print("Step 1: Removing patterns with low or high support...")
    support = X_patterns.mean(axis=0)
    valid_support = (support >= min_support) & (support <= max_support)
    X_patterns = X_patterns.loc[:, valid_support]
    column_to_source_index = {col: column_to_source_index[col] for col in X_patterns.columns}
    print(f"Remaining patterns after support filtering: {X_patterns.shape[1]}")

    # Step 2: Remove duplicate patterns
    print("Step 2: Removing duplicate patterns...")
    X_patterns = X_patterns.loc[:, ~X_patterns.T.duplicated()]
    column_to_source_index = {col: column_to_source_index[col] for col in X_patterns.columns}
    print(f"Remaining patterns after duplicate removal: {X_patterns.shape[1]}")

    # Step 4: Remove perfectly correlated patterns
    print("Step 4: Removing perfectly correlated patterns...")
    tol = 0.01  # Tolerance for correlation
    X_np = X_patterns.values
    corr = np.corrcoef(X_np, rowvar=False)
    iu = np.triu_indices_from(corr, k=1)
    to_remove = set()
    cols = X_patterns.columns.to_numpy()
    # Find pairs that are within tol of perfect correlation (or anti-correlation).
    correlated_pairs = np.where(np.abs(np.abs(corr[iu]) - 1) < tol)[0]
    for idx in correlated_pairs:
        i = iu[0][idx]
        j = iu[1][idx]
        to_remove.add(cols[j])  # arbitrary: remove the latter
    X_patterns = X_patterns.drop(columns=list(to_remove))
    column_to_source_index = {col: column_to_source_index[col] for col in X_patterns.columns}
    print(f"Remaining patterns after redundancy removal: {X_patterns.shape[1]}")

    return X_patterns, column_to_source_index

def lad_regressor(original_data_file_path, folder_path, target_value, test_file_path):
    # === Step A: Load the original dataset ===

    data = pd.read_csv(original_data_file_path)

    # Separate features and target
    target_label = data.columns[-1]  # Get the last column name as the target label
    X = data.drop(columns=[target_label])
    y = data[target_label]
    
    # === Step B: Gather all rules from CSV files (Step 4) ===
    # Assume rule files (both for positive and negative rules) are stored in the folder "rules/"
    
    # Original folder path provided in the command line
    rule_files = []

    # Iterate over all subdirectories in the provided folder path
    for subdir, _, _ in os.walk(folder_path):
        ch_value_path = os.path.join(subdir, "ch_value")

        # Check if 'ch_value' directory exists in the current subdirectory
        if os.path.exists(ch_value_path) and os.path.isdir(ch_value_path):
            target_dir = os.path.join(ch_value_path, str(target_value))

            # Check if the directory with the target value exists
            if os.path.exists(target_dir) and os.path.isdir(target_dir):
                # Search for pos_rules.csv and neg_rules.csv in the target directory
                pos_rules_file = os.path.join(target_dir, "pos_rules.csv")
                neg_rules_file = os.path.join(target_dir, "neg_rules.csv")
                
                if os.path.exists(pos_rules_file):
                    rule_files.append(pos_rules_file)
                if os.path.exists(neg_rules_file):
                    rule_files.append(neg_rules_file)

    print(f"Found {len(rule_files)} rule files.")
    
    all_rules, rules_to_source_index = load_rules_from_csv(rule_files)
    print(f"Total unique rules loaded: {len(all_rules)}")
    
    # === Step C: Convert rules to functions (for checking) ===

    rule_functions = [rule_to_function(rule) for rule in all_rules]
    
    # === Step D: Build binary feature matrix where each column indicates if a rule is satisfied (Step 5) ===
    X_patterns, column_to_source_index = generate_binary_feature_matrix(X, rule_functions, rules_to_source_index, all_rules)
    print("Binary pattern feature matrix shape:", X_patterns.shape)

    # Usage in the main function
    # After generating the binary feature matrix (X_patterns), preprocess it:
    X_patterns, updated_column_to_source_index = preprocess_binary_feature_matrix(X_patterns, y, column_to_source_index)

    print("After preprocessing, Binary pattern feature matrix shape:", X_patterns.shape)

    # Count occurrences of each source index in the updated_column_to_source_index
    source_index_counts = {}
    for source_index in updated_column_to_source_index.values():
        if source_index is not None:
            source_index_counts[source_index] = source_index_counts.get(source_index, 0) + 1

    # Print the counts
    print("Source index counts:")
    for source_index, count in source_index_counts.items():
        print(f"Count of final rules coming from threshold {source_index}: {count}")
    
    # === Step E: Train a linear regression model using these binary features (Step 6) ===
    model = LinearRegression()
    
    # === Step F: Train the model on the full training set ===
    if X_patterns.empty or y.empty:
        raise ValueError("X_patterns or y is empty. Ensure the data preprocessing steps retain valid data.")
    if X_patterns.shape[0] != y.shape[0]:
        raise ValueError(f"Shape mismatch: X_patterns has {X_patterns.shape[0]} rows but y has {y.shape[0]} rows.")
    model.fit(X_patterns, y)
    print("Model training completed on the full training set.")

    # === Step G: Test the model on the test set and evaluate performance ===

    test_data = pd.read_csv(test_file_path)

    # Separate features and target in the test data
    X_test_original = test_data.drop(columns=[target_label])
    y_test = test_data[target_label]

    # Convert test data features into binary feature matrix using the same rules
    X_test_patterns, test_column_to_source_index = generate_binary_feature_matrix(X_test_original, rule_functions, rules_to_source_index, all_rules)
    print("Test Binary pattern feature matrix shape (before preprocessing):", X_test_patterns.shape)

    # Apply the same preprocessing steps as the training binary matrix
    X_test_patterns = X_test_patterns.loc[:, X_patterns.columns]
    print("Test Binary pattern feature matrix shape (after preprocessing):", X_test_patterns.shape)

    # Predict on the test set
    y_test_pred = model.predict(X_test_patterns)

    # Evaluate performance on the test set
    test_mse = mean_squared_error(y_test, y_test_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_r2 = r2_score(y_test, y_test_pred)

    print()
    print("Validation Set Performance:")
    print(f"MSE: {test_mse}")
    print(f"MAE: {test_mae}")
    print(f"R²: {test_r2}")
    print()

    # Return the performance metrics
    return test_mse, test_mae, test_r2