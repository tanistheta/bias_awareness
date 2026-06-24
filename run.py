"""
run.py -- Main entry point for the Bias-Aware AI Pipeline.

Usage:
    python run.py                          <- German Credit (default)
    python run.py --dataset adult          <- Adult Income dataset
    python run.py --dataset german         <- German Credit dataset

"""

import sys
import os
import argparse
import numpy as np
import pandas as pd
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader import load_from_url, load_csv, validate_dataset, preprocess
from mutual_information import compute_mi
from rawness import compute_rawness_score, interpret_rawness
from threshold import compute_threshold, get_sensitivity_label
from abs_score import compute_abs_all_features
from legitimacy import run_legitimacy_tests
from mitigation import apply_mitigation
from model_evaluation import evaluate_models, compare_results, compare_mitigation_methods
from report import (
    print_header, print_rawness_report, print_legitimacy_report,
    print_threshold_report, print_abs_report, print_flagging_report,
    print_mitigation_report, print_model_comparison,
    print_pipeline_summary, save_json_report
)
from config import DEFAULT_ALPHA


# =============================================================================
# DATASET LOADERS
# =============================================================================

def load_german_credit():
    """
    German Credit dataset from UCI.
    Known biases: age, personal_status (encodes gender), foreign_worker.
    """
    column_names = [
        'checking_account', 'duration', 'credit_history', 'purpose',
        'credit_amount', 'savings_account', 'employment', 'installment_rate',
        'personal_status', 'other_debtors', 'residence_since', 'property',
        'age', 'other_installments', 'housing', 'existing_credits',
        'job', 'num_dependents', 'telephone', 'foreign_worker', 'credit_risk'
    ]
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
    df  = load_from_url(url, sep=' ', header=None, column_names=column_names)
    df['credit_risk'] = df['credit_risk'].map({1: 0, 2: 1})
    path = 'german_credit.csv'
    df.to_csv(path, index=False)
    print(f"  Saved to: {path}")
    return df, path, 'credit_risk', 'personal_status', ['credit_amount', 'duration']


def load_adult_income():
    """
    Adult Income dataset from UCI.
    Known biases: sex, race, age.
    Task: predict whether income > 50K.
    """
    column_names = [
        'age', 'workclass', 'fnlwgt', 'education', 'education_num',
        'marital_status', 'occupation', 'relationship', 'race', 'sex',
        'capital_gain', 'capital_loss', 'hours_per_week', 'native_country', 'income'
    ]
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
    df  = load_from_url(url, sep=',', header=None, column_names=column_names)

    # Clean whitespace from string columns
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].str.strip()

    # Encode outcome as binary
    df['income'] = (df['income'] == '>50K').astype(int)

    # Drop fnlwgt (sampling weight, not a real feature)
    df = df.drop(columns=['fnlwgt'])

    path = 'adult_income.csv'
    df.to_csv(path, index=False)
    print(f"  Saved to: {path}")
    return df, path, 'income', 'sex', ['age', 'education_num']


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def run_pipeline(df, csv_path, outcome_col, sensitive_col,
                 non_negotiable=None, alpha=DEFAULT_ALPHA,
                 mitigation_method='splitting', time_col=None,
                 run_mitigation_comparison=True):

    non_negotiable = non_negotiable or []
    results = {
        'dataset':          csv_path,
        'outcome_column':   outcome_col,
        'sensitive_column': sensitive_col,
        'n_rows':           len(df),
        'n_features':       len([c for c in df.columns if c != outcome_col]),
        'alpha':            alpha,
        'mitigation_method': mitigation_method,
        'timestamp':        datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }

    print_header("BIAS-AWARE AI PIPELINE")
    print(f"  Dataset  : {csv_path}")
    print(f"  Outcome  : {outcome_col}")
    print(f"  Sensitive: {sensitive_col}")
    print(f"  Features : {[c for c in df.columns if c != outcome_col]}")

    # Validate and preprocess
    warnings = validate_dataset(df, outcome_col)
    if warnings:
        print("\n  [!] Warnings:")
        for w in warnings:
            print(f"      {w}")
    df = preprocess(df, outcome_col)

    features = [c for c in df.columns if c != outcome_col]
    if time_col and time_col in features:
        features.remove(time_col)

    # Step 1: Rawness Score
    rawness_results = compute_rawness_score(df[features + [outcome_col]], outcome_col)
    rawness_results['interpretation'] = interpret_rawness(rawness_results['rawness_score'])
    results['rawness'] = rawness_results
    print_rawness_report(rawness_results)
    rs        = rawness_results['rawness_score']
    mi_scores = rawness_results['feature_mi']

    # Step 2: Legitimacy Tests on high-MI features
    avg_mi          = np.mean(list(mi_scores.values()))
    high_mi_features = [f for f, mi in mi_scores.items() if mi >= avg_mi]
    legitimacy_results  = {}
    legitimate_features = []
    illegitimate_features = []

    for feat in high_mi_features:
        leg = run_legitimacy_tests(feat, df, outcome_col)
        legitimacy_results[feat] = leg
        if leg['is_legitimate']:
            legitimate_features.append(feat)
        else:
            illegitimate_features.append(feat)

    results['legitimacy_tests']   = legitimacy_results
    results['legitimate_features'] = legitimate_features
    print_legitimacy_report(legitimacy_results)

    # Handle non-negotiable features
    for feat in non_negotiable:
        if feat in illegitimate_features:
            print(f"\n  [!!] WARNING: '{feat}' failed legitimacy tests but is non-negotiable.")
            print(f"       MI Score: {mi_scores.get(feat, 'N/A')}")
            print(f"       Risk: may be a proxy or driving group disparity.")
            illegitimate_features.remove(feat)
            if feat not in legitimate_features:
                legitimate_features.append(feat)

    # Step 3: Threshold
    tau               = compute_threshold(rs, alpha)
    sensitivity_label = get_sensitivity_label(alpha)
    results['threshold'] = tau
    print_threshold_report(tau, alpha, sensitivity_label)

    # Step 4: ABS
    abs_results = compute_abs_all_features(
        df, outcome_col, exclude=legitimate_features, time_col=time_col
    )
    results['abs_scores'] = abs_results
    print_abs_report(abs_results, tau)

    # Step 5: Flag
    flagged_features     = [f for f, r in abs_results.items() if r['abs_score'] > tau]
    results['flagged_features'] = flagged_features
    print_flagging_report(flagged_features, legitimate_features)

    # Step 6: Mitigation
    mitigation_output = apply_mitigation(df, flagged_features, outcome_col, method=mitigation_method)
    df_mitigated      = mitigation_output['df_mitigated']
    results['mitigation_log'] = mitigation_output['log']
    print_mitigation_report(mitigation_output['log'])

    # Step 7: Model training before and after
    print_header("MODEL TRAINING AND EVALUATION")

    eval_sensitive_after = sensitive_col
    if sensitive_col not in df_mitigated.columns:
        alt = f'{sensitive_col}_frequency_bucket'
        eval_sensitive_after = alt if alt in df_mitigated.columns else outcome_col

    sw = None
    if mitigation_method == 'reweighting' and flagged_features:
        sw = mitigation_output['sample_weights'].get(flagged_features[0])

    before_results = evaluate_models(df, outcome_col, sensitive_col, label='BEFORE mitigation')
    after_results  = evaluate_models(df_mitigated, outcome_col, eval_sensitive_after,
                                     label='AFTER mitigation', sample_weights=sw)

    # Step 8: Compare before vs after
    comparison = compare_results(before_results, after_results, flagged_features)
    results['model_evaluation'] = {
        'before': before_results, 'after': after_results,
        'comparison': comparison, 'flagged_features': flagged_features
    }
    print_model_comparison(comparison)

    # Step 9: Mitigation method comparison
    if run_mitigation_comparison and flagged_features:
        method_comparison = compare_mitigation_methods(
            df, outcome_col, sensitive_col, flagged_features
        )
        results['mitigation_comparison'] = {
            m: v['RandomForest'] for m, v in method_comparison.items()
        }

    # Summary and save
    print_pipeline_summary(results)
    report_path = csv_path.replace('.csv', '_full_report.json')
    save_json_report(results, report_path)

    # Generate charts
    try:
        from visualize import generate_all_charts
        prefix = csv_path.replace('.csv', '').replace('/', '_')
        generate_all_charts(results, prefix=prefix)
    except ImportError:
        print("  [!] matplotlib not installed -- skipping charts. Run: pip install matplotlib")

    return results


# =============================================================================
# ENTRY POINT
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(description='Bias-Aware AI Pipeline')
    p.add_argument('--dataset', type=str, default='german',
                   choices=['german', 'adult'],
                   help='Dataset to use: german (default) or adult')
    p.add_argument('--alpha', type=float, default=DEFAULT_ALPHA,
                   help='Sensitivity: 0.5=Low, 1.0=Medium, 2.0=High, 3.0=VeryHigh')
    p.add_argument('--mitigation', type=str, default='splitting',
                   choices=['splitting', 'reweighting', 'suppression'])
    p.add_argument('--no-comparison', action='store_true',
                   help='Skip mitigation method comparison (faster)')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()

    try:
        if args.dataset == 'german':
            print("Loading German Credit dataset...")
            df, path, outcome, sensitive, non_neg = load_german_credit()
        else:
            print("Loading Adult Income dataset...")
            df, path, outcome, sensitive, non_neg = load_adult_income()

        run_pipeline(
            df=df,
            csv_path=path,
            outcome_col=outcome,
            sensitive_col=sensitive,
            non_negotiable=non_neg,
            alpha=args.alpha,
            mitigation_method=args.mitigation,
            run_mitigation_comparison=not args.no_comparison
        )

    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
