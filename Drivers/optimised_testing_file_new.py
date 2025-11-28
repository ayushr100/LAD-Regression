from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import pandas as pd
import os
import sys
import matplotlib.pyplot as plt

def parse_single_term(term):
    term = term.strip()
    is_negated = term.startswith("~")
    if is_negated:
        term = term[1:].strip()
    feature, condition = term.split('cp')
    feature = feature.strip()
    condition = condition.strip()
    if '>=' in condition:
        op, val = '>=', float(condition.split('>=')[1])
    elif '<' in condition:
        op, val = '<', float(condition.split('<')[1])
    else:
        raise ValueError(f"Unsupported condition: {condition}")
    return (is_negated, feature, op, val)

def evaluate_parsed_term(term_info, df):
    is_negated, feature, op, val = term_info
    if op == '>=':
        mask = df[feature] >= val
    elif op == '<':
        mask = df[feature] < val
    if is_negated:
        mask = ~mask
    return mask

def testing(test_df, orig_df, pos_patterns_df, neg_patterns_df, metric):
    pos_scores = pd.Series(0.0, index=test_df.index)
    for _, row in pos_patterns_df.iterrows():
        terms = [parse_single_term(t) for t in row['rule'].split(' & ')]
        mask = pd.Series(True, index=test_df.index)
        for term in terms:
            mask &= evaluate_parsed_term(term, test_df)
        pos_scores += mask * row[f'normalized_{metric}']
    
    neg_scores = pd.Series(0.0, index=test_df.index)
    for _, row in neg_patterns_df.iterrows():
        terms = [parse_single_term(t) for t in row['rule'].split(' & ')]
        mask = pd.Series(True, index=test_df.index)
        for term in terms:
            mask &= evaluate_parsed_term(term, test_df)
        neg_scores += mask * row[f'normalized_{metric}']
    
    pred_result = pd.Series(-1, index=test_df.index)
    pred_result[(pos_scores > neg_scores) | ((pos_scores != 0) & (neg_scores == 0))] = 1
    pred_result[(pos_scores < neg_scores) | ((pos_scores == 0) & (neg_scores != 0))] = 0
    
    return pd.DataFrame({
        'actual_result': orig_df[orig_df.columns[-1]],
        'pred_result': pred_result
    })

def cm(pos_patterns_df, neg_patterns_df, orig_df, output_path, metric):
    test_df = orig_df.drop(orig_df.columns[-1], axis=1)
    result_df = testing(test_df, orig_df, pos_patterns_df, neg_patterns_df, metric)
    num_unknown = (result_df['pred_result'] == -1).sum()
    
    result_df['adjusted_pred_result'] = result_df.apply(
        lambda row: 0 if row['actual_result'] == 1 and row['pred_result'] == -1 else
        1 if row['actual_result'] == 0 and row['pred_result'] == -1 else
        row['pred_result'], axis=1)
    
    y_true = result_df['actual_result']
    y_pred = result_df['adjusted_pred_result']
    
    precision = precision_score(y_true, y_pred, zero_division=1)
    recall = recall_score(y_true, y_pred, zero_division=1)
    f1 = f1_score(y_true, y_pred, zero_division=1)
    accuracy = accuracy_score(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    metrics = f"Precision: {precision}\nRecall: {recall}\nF1: {f1}\nAccuracy: {accuracy}\nConfusion Matrix:\n[[{tn} {fp}]\n [{fn} {tp}]]"
    with open(output_path, 'w') as f:
        f.write(metrics)

def normalize_helper(df, path, metric):
    total = df[metric].sum()
    df[f'normalized_{metric}'] = df[metric] / total
    df.to_csv(path, index=False)
    return df

def normalize_and_testing(pos_file, neg_file, top_n_lower, top_n_higher, path):
    pos_rules = pd.read_csv(pos_file)
    neg_rules = pd.read_csv(neg_file)
    metrics = ['normalized_support', 'coverage', 'h_value', 'ch_value', 'oh_value']
    all_results = pd.DataFrame(columns=['metric', 'num_rules', 'accuracy'])
    
    for metric in metrics:
        metric_path = os.path.join(path, metric)
        os.makedirs(metric_path, exist_ok=True)
        rules_counts = []
        accuracies = []
        
        for i in range(top_n_lower, top_n_higher + 1, 10):
            folder_path = os.path.join(metric_path, str(i))
            os.makedirs(folder_path, exist_ok=True)
            
            pos_sorted = pos_rules.sort_values(metric, ascending=False).head(i)
            neg_sorted = neg_rules.sort_values(metric, ascending=False).head(i)
            
            pos_path = os.path.join(folder_path, "pos_rules.csv")
            neg_path = os.path.join(folder_path, "neg_rules.csv")
            pos_processed = normalize_helper(pos_sorted.copy(), pos_path, metric)
            neg_processed = normalize_helper(neg_sorted.copy(), neg_path, metric)

# Get the base paths from command line arguments
all_weights_path = sys.argv[1]
output_base_path = sys.argv[2]

# Create the "Combined_Rules" directory in the parent folder of all_weights_path
combined_rules_path = os.path.join(os.path.dirname(os.path.abspath(all_weights_path)), "Combined_Rules")
os.makedirs(combined_rules_path, exist_ok=True)

# Create empty files for combined positive and negative rules
all_pos_rules_path = os.path.join(combined_rules_path, "all_pos_rules.csv")
all_neg_rules_path = os.path.join(combined_rules_path, "all_neg_rules.csv")

# Ensure the files are empty initially
open(all_pos_rules_path, 'w').close()
open(all_neg_rules_path, 'w').close()

# Iterate through all subdirectories in the All_Weights folder
for subdir in os.listdir(all_weights_path):
    subdir_path = os.path.join(all_weights_path, subdir)

    if os.path.isdir(subdir_path):
        # Extract the index value from the subdir name (last integer in the name)
        index_value = int(subdir.split('_')[-1])

        # Construct paths for pos_rules.csv and neg_rules.csv
        pos_rules_path = os.path.join(subdir_path, f"{subdir}_pos_rules.csv")
        neg_rules_path = os.path.join(subdir_path, f"{subdir}_neg_rules.csv")
        
        # Append contents of pos_rules.csv to all_pos_rules.csv with the dummy index column
        if os.path.exists(pos_rules_path):
            pos_rules_df = pd.read_csv(pos_rules_path)
            pos_rules_df['source_index'] = index_value  # Add the dummy index column
            pos_rules_df.to_csv(all_pos_rules_path, mode='a', index=False, header=not os.path.getsize(all_pos_rules_path))

        # Append contents of neg_rules.csv to all_neg_rules.csv with the dummy index column
        if os.path.exists(neg_rules_path):
            neg_rules_df = pd.read_csv(neg_rules_path)
            neg_rules_df['source_index'] = index_value  # Add the dummy index column
            neg_rules_df.to_csv(all_neg_rules_path, mode='a', index=False, header=not os.path.getsize(all_neg_rules_path))

# Call normalize_and_testing with the combined rules

# Get the value of top_n_lower from command line arguments
top_n_lower = int(sys.argv[3])

normalize_and_testing(
    all_pos_rules_path,
    all_neg_rules_path,
    top_n_lower,
    top_n_lower,
    output_base_path
)
