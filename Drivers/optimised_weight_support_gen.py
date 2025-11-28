import pandas as pd
import sys
import os

def evaluate_term_vectorized(term, df):
    term = term.strip()
    is_negated = term.startswith("~")
    if is_negated:
        term = term[1:].strip()
    feature, condition = term.split('cp')
    feature = feature.strip()
    condition = condition.strip()
    
    if '>=' in condition:
        value = float(condition.split('>=')[1])
        mask = df[feature] >= value
    elif '<' in condition:
        value = float(condition.split('<')[1])
        mask = df[feature] < value
    else:
        mask = pd.Series(False, index=df.index)
    
    return ~mask if is_negated else mask

def calculate_metrics(data_df, rules_data, instances_mask, total_instances):
    coverage_values = []
    h_values = []
    ch_values = []

    for rule in rules_data['rule']:
        pattern = rule.split(' & ')
        rule_mask = pd.Series(True, index=data_df.index)
        for term in pattern:
            term_mask = evaluate_term_vectorized(term, data_df)
            rule_mask &= term_mask
        
        num_covered = (rule_mask & instances_mask).sum()
        total_covered = rule_mask.sum()

        coverage = num_covered / total_instances
        h_value = num_covered / total_covered if total_covered > 0 else 0
        ch_value = coverage * h_value

        coverage_values.append(coverage)
        h_values.append(h_value)
        ch_values.append(ch_value)

    rules_data['coverage'] = coverage_values
    rules_data['h_value'] = h_values
    rules_data['ch_value'] = ch_values
    return rules_data

# Load datasets and process rules as before
input_folder = sys.argv[1]
output_folder = os.path.join(sys.argv[2], "All_Weights")
os.makedirs(output_folder, exist_ok=True)
cleaned_rules_folder = os.path.join(sys.argv[2], "Cleaned_Rules")

for data_file in os.listdir(input_folder):
    data_file_path = os.path.join(input_folder, data_file)
    data_df = pd.read_csv(data_file_path)
    subdirectory_name = os.path.splitext(data_file)[0]
    subdirectory_path = os.path.join(cleaned_rules_folder, subdirectory_name)

    if os.path.isdir(subdirectory_path):
        pos_rules_path = os.path.join(subdirectory_path, f"{subdirectory_name}_pos_clean_rules.csv")
        neg_rules_path = os.path.join(subdirectory_path, f"{subdirectory_name}_neg_clean_rules.csv")

        if os.path.exists(pos_rules_path) and os.path.exists(neg_rules_path):
            pos_rules_data = pd.read_csv(pos_rules_path)
            neg_rules_data = pd.read_csv(neg_rules_path)
            label_column = data_df.columns[-1]
            total_positive = (data_df[label_column] == 1).sum()
            total_negative = (data_df[label_column] == 0).sum()

            # Use vectorized masks
            pos_rules_data = calculate_metrics(data_df, pos_rules_data, data_df[label_column] == 1, total_positive)
            neg_rules_data = calculate_metrics(data_df, neg_rules_data, data_df[label_column] == 0, total_negative)
            pos_rules_data['oh_value'] = pos_rules_data['normalized_support'] * pos_rules_data['h_value']
            neg_rules_data['oh_value'] = neg_rules_data['normalized_support'] * neg_rules_data['h_value']

            output_subdir = os.path.join(output_folder, subdirectory_name)
            os.makedirs(output_subdir, exist_ok=True)
            pos_rules_data.to_csv(os.path.join(output_subdir, f"{subdirectory_name}_pos_rules.csv"), index=False)
            neg_rules_data.to_csv(os.path.join(output_subdir, f"{subdirectory_name}_neg_rules.csv"), index=False)

print("Processing complete. Results saved in 'All_Weights' folder.")