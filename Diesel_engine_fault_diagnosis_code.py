import numpy as np
import pandas as pd
import warnings # <-- 1. Import warnings module

# --- Sklearn ---
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler # <-- [Code Improvement] 1. Import StandardScaler

# --- Scikit-Optimize (Skopt) ---
from skopt import gp_minimize
from skopt.space import Integer, Categorical # <-- Import Categorical
from skopt.utils import use_named_args

# --- SHAP ---
import shap

# --- DS Evidence Theory (NumPy Implementation) ---
from scipy.stats import entropy as shannon_entropy_scipy

def jousselme_distance_simple(bba_vec_1, bba_vec_2):
    """
    Calculate the Jousselme distance between two singleton BBA vectors (NumPy implementation).
    """
    if not isinstance(bba_vec_1, np.ndarray):
        bba_vec_1 = np.array(bba_vec_1)
    if not isinstance(bba_vec_2, np.ndarray):
        bba_vec_2 = np.array(bba_vec_2)
        
    diff = bba_vec_1 - bba_vec_2
    squared_diff = np.dot(diff, diff) 
    return np.sqrt(0.5 * squared_diff)
# --- (NumPy implementation end) ---


# =============================================================================
# --- Main execution block ---
# =============================================================================
if __name__ == "__main__":

    print(f"SHAP Version: {shap.__version__}")
    
    # Warning: Detected you are still using Python 3.7.
    # To bypass the 'SYNCHRONIZE' error, parallel processing has been disabled (n_jobs=1).
    # The script will run slowly. Upgrading to Python 3.10+ is strongly recommended.
    
    # --- [Code Improvement] 1. Replace with your CSV data ---
    print("Step 1: Preparing data...")
    try:
        data = pd.read_csv('../data/100%_engine_dataset.csv')
    except FileNotFoundError:
        print("Error: CSV file not found. Please ensure the path '../data/100%_engine_dataset.csv' is correct.")
        exit()
        
    X = data.drop('y_label', axis=1)
    y = data['y_label']
    
    # Get the number of classes
    N_CLASSES = y.nunique()
    print(f"Data loaded. Loaded from CSV. Number of classes: {N_CLASSES}")

    # Add noise
    noise_level = 0.02  # 2% noise
    noise = X.values * noise_level * np.random.randn(*X.shape)
    X = X + noise
    print(f"Added {noise_level*100}% noise.")
    
    # Feature selection
    selected_features_indices = np.array([4, 5, 6, 7, 8, 9, 10, 14, 16, 20, 21, 23])
    # Use .iloc to select from DataFrame to preserve feature names
    X_selected = X.iloc[:, selected_features_indices]
    
    # Data split (splitting the DataFrame)
    X_train, X_test, y_train, y_test = train_test_split(
        X_selected, y, 
        test_size=0.2, # Use your specified 0.2
        random_state=42, 
        shuffle=True, 
        stratify=y
    )

    print(f"Data split complete. Training set samples: {X_train.shape[0]}, Features: {X_train.shape[1]}")
    
    # Data scaling (StandardScaler)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("Data scaling complete.")
    # --- [Code Improvement] Step 1 End ---


    # --- 2. Define hyperparameter search space ---
    print("\nStep 2: Defining hyperparameter search space...")
    search_space = [
        # [Code Modification] Removed float 0.5 to prevent type-mixing bug
        Categorical(['sqrt', 'log2'], name='max_features'), 
        Integer(1, 20, name='min_samples_leaf'),
        Integer(50, 500, name='n_estimators'),
        Integer(5, 50, name='max_depth')
    ]


    # --- 3. Define objective function (for Bayesian Optimization) ---
    print("\nStep 3: Defining objective function for Bayesian Optimization...")
    
    rf_model_for_opt = RandomForestClassifier(criterion='gini', random_state=42)

    @use_named_args(search_space)
    def objective_function(**params):
        rf_model_for_opt.set_params(**params)
        
        # [Code Improvement] Objective function uses scaled data
        score = np.mean(cross_val_score(
            rf_model_for_opt, 
            X_train_scaled, # <-- Use X_train_scaled
            y_train, 
            cv=3, 
            n_jobs=1,
            scoring='accuracy'
        ))
        return -score


    # --- 4. Run Bayesian Optimization (Gaussian Process) ---
    print("\nStep 4: Starting Bayesian Optimization (Gaussian Process)...")
    print("This will take some time as parallel processing is disabled...")
    
    opt_result = gp_minimize(
        func=objective_function,
        dimensions=search_space,
        n_calls=50,
        n_initial_points=10,
        acq_func='EI',
        random_state=42,
        n_jobs=1 # [Compromise] Keep n_jobs=1 to avoid Python 3.7's _winapi error
    )
    print("Optimization complete.")


    # --- 5. Output optimization results ---
    print("\nStep 5: Outputting Bayesian Optimization results...")
    best_accuracy = -opt_result.fun
    best_parameters_list = opt_result.x

    print(f"\nBest cross-validation accuracy: {best_accuracy:.4f}")
    print("Best hyperparameter combination found:")
    # The value for max_features will now be 'sqrt' or 'log2'
    print(f"  max_features:     {best_parameters_list[0]}")
    print(f"  min_samples_leaf: {best_parameters_list[1]}")
    print(f"  n_estimators:     {best_parameters_list[2]}")
    print(f"  max_depth:        {best_parameters_list[3]}")

    best_params = {
        'max_features': best_parameters_list[0],
        'min_samples_leaf': best_parameters_list[1],
        'n_estimators': best_parameters_list[2],
        'max_depth': best_parameters_list[3],
        'criterion': 'gini',
        'random_state': 42
    }


    # --- 6. Train final model with best parameters (on all features) ---
    print("\nStep 6: Training final model with best parameters on *all* selected features...")
    final_rf_model = RandomForestClassifier(**best_params)
    # [Code Improvement] Train using scaled data
    final_rf_model.fit(X_train_scaled, y_train) 

    # [Code Improvement] Evaluate using scaled data
    test_accuracy = final_rf_model.score(X_test_scaled, y_test)
    print(f"Final model accuracy on test set (all selected features): {test_accuracy:.4f}")


    # --- Suppress benign warnings ---
    warnings.filterwarnings("ignore", category=UserWarning, message="X has feature names, but")
    # --- End ---


    # --- 7. (New) Optimize feature selection using TreeSHAP ---
    print("\n" + "="*30)
    print("Step 7: Feature selection using TreeSHAP")
    print("="*30)
    print("Calculating SHAP values (this may take longer for multi-class)...")

    explainer = shap.TreeExplainer(final_rf_model)
    # [Code Improvement] SHAP explainer must use the same data as when the model was trained (X_train_scaled)
    shap_exp = explainer(X_train_scaled) 
    shap_values_tensor = shap_exp.values 

    print(f"SHAP values tensor shape: {shap_values_tensor.shape}") 

    vals = np.abs(shap_values_tensor).mean(axis=(0, 2))
    # [Code Improvement] Get feature names from X_train (DataFrame)
    feature_names = X_train.columns 

    shap_importance_df = pd.DataFrame({
        'feature': feature_names,
        'mean_abs_shap': vals
    }).sort_values(by='mean_abs_shap', ascending=False)

    print("\nGlobal feature importance calculated by TreeSHAP (Top 10):")
    print(shap_importance_df.head(10))

    TOP_K_FEATURES = 10 # Let's assume we only keep Top 10 (since you started with 12)
    top_features = shap_importance_df['feature'].iloc[:TOP_K_FEATURES].tolist()

    print(f"\nSelected Top {TOP_K_FEATURES} features: {top_features}")

    # [Code Improvement] Select new feature subset from original DataFrames
    X_train_shap_selected = X_train[top_features]
    X_test_shap_selected = X_test[top_features]

    print(f"New training set dimensions: {X_train_shap_selected.shape}")

    # [Code Improvement] Must create a new Scaler for this new data subset
    scaler_shap = StandardScaler()
    X_train_shap_scaled = scaler_shap.fit_transform(X_train_shap_selected)
    X_test_shap_scaled = scaler_shap.transform(X_test_shap_selected)
    
    print("\nRetraining model using SHAP-selected features (and rescaling)...")
    rf_model_shap_optimized = RandomForestClassifier(**best_params)
    rf_model_shap_optimized.fit(X_train_shap_scaled, y_train) # Train on scaled data

    shap_test_accuracy = rf_model_shap_optimized.score(X_test_shap_scaled, y_test) # Evaluate on scaled data

    print("\n" + "--- Performance Comparison ---")
    print(f"Original model ({X_train.shape[1]} features) test accuracy: {test_accuracy:.4f}")
    print(f"SHAP-optimized ({TOP_K_FEATURES} features) test accuracy: {shap_test_accuracy:.4f}")

    if shap_test_accuracy >= test_accuracy - 0.005: 
        print("Result: SHAP feature selection successful (similar or better performance, but simpler model).")
    else:
        print("Result: SHAP feature selection led to performance drop (Top_K might be wrong or all original features were important).")


    # --- 8. (New) Improved DS Evidence Theory Fusion (Runnable Demo) ---
    print("\n" + "="*40)
    print(f"Step 8: Improved DS Evidence Theory Fusion ({N_CLASSES} classes)")
    print("="*40)

    try:
        print("Executing DS fusion using NumPy...")
        FOD = [f'Class {i}' for i in range(N_CLASSES)]
        
        N_SAMPLES_TO_TEST = 5
        # [Code Improvement] Get scaled test samples for prediction
        X_test_sample_scaled = X_test_scaled[:N_SAMPLES_TO_TEST, :] 
        y_test_sample = y_test.iloc[:N_SAMPLES_TO_TEST].values # .values to convert to numpy

        all_tree_probs = []
        for tree in final_rf_model.estimators_:
            # [Code Improvement] Tree models must use scaled data for prediction
            all_tree_probs.append(tree.predict_proba(X_test_sample_scaled)) 
            
        print(f"Obtained predictions from {len(all_tree_probs)} trees for {N_SAMPLES_TO_TEST} samples.")
        
        for sample_idx in range(N_SAMPLES_TO_TEST):
            print(f"\n--- Fusing Test Sample {sample_idx} ---")
            print(f"True Label: {y_test_sample[sample_idx]}")
            
            # [Code Improvement] Standard RF must also use scaled data
            standard_rf_probs = final_rf_model.predict_proba(X_test_sample_scaled)[sample_idx]
            standard_rf_pred = final_rf_model.predict(X_test_sample_scaled)[sample_idx]
            print(f"Standard RF prediction: {standard_rf_pred} (Top prob: {np.max(standard_rf_probs):.3f})")

            # 8.A: Convert BBA to NumPy vectors
            tree_bbas_vecs = []
            for tree_idx in range(len(all_tree_probs)):
                # probs is an (n_classes,) array, which is exactly the BBA vector we need
                probs = all_tree_probs[tree_idx][sample_idx]
                tree_bbas_vecs.append(probs)

            # 8.B: Calculate weights (using NumPy)
            n_trees = len(tree_bbas_vecs)
            tree_entropies = []
            
            for bba_vec in tree_bbas_vecs:
                # bba_vec is already a list of probabilities, use directly for entropy
                probs = bba_vec
                probs_sum = np.sum(probs)
                if probs_sum > 0:
                    probs = probs / probs_sum
                ent = shannon_entropy_scipy(probs, base=2)
                tree_entropies.append(ent)
            
            max_ent = np.log2(len(FOD)) if len(FOD) > 1 else 1.0
            weights_entropy = 1.0 - (np.array(tree_entropies) / max_ent)
            
            # Use our custom jousselme_distance_simple function
            dist_matrix = np.zeros((n_trees, n_trees))
            for i in range(n_trees):
                for j in range(i + 1, n_trees):
                    dist = jousselme_distance_simple(tree_bbas_vecs[i], tree_bbas_vecs[j])
                    dist_matrix[i, j] = dist_matrix[j, i] = dist
                    
            avg_distances = np.mean(dist_matrix, axis=1)
            max_dist = np.max(avg_distances)
            if max_dist == 0:
                weights_distance = np.ones(n_trees)
            else:
                weights_distance = 1.0 - (avg_distances / max_dist)

            final_tree_weights = weights_entropy * weights_distance
            weights_sum = np.sum(final_tree_weights)
            if weights_sum > 0:
                final_tree_weights_normalized = final_tree_weights / weights_sum
            else:
                final_tree_weights_normalized = np.ones(n_trees) / n_trees

            # 8.C: Fusion (using NumPy)
            # Convert BBA list to an (n_trees, n_classes) matrix
            bba_matrix = np.array(tree_bbas_vecs)
            
            # (n_trees,) -> (1, n_trees)
            weights_vec = final_tree_weights_normalized.reshape(1, -1)
            
            # (1, n_trees) @ (n_trees, n_classes) -> (1, n_classes)
            # This is the weighted average
            fused_bba_vec = np.dot(weights_vec, bba_matrix).flatten() # (n_classes,)
                
            # 8.D: Decision (using NumPy)
            # For singleton BBAs, the Pignistic probability is the BBA vector itself
            
            prob_dict = {i: fused_bba_vec[i] for i in range(N_CLASSES)}
            
            ds_pred = np.argmax(fused_bba_vec)
            ds_max_prob = fused_bba_vec[ds_pred]

            print(f"Improved DS prediction: {ds_prod} (Pignistic prob: {ds_max_prob:.3f})")
            
            if ds_pred == standard_rf_pred:
                print("  -> DS prediction matches standard RF.")
            else:
                # [Code Improvement] Fixed typo from standard_fs_pred
                print(f"  -> DS prediction differs from standard RF ({standard_rf_pred}).")

    except Exception as e:
        print(f"\nError during DS fusion in Step 8: {e}")
        print("DS fusion part may not have executed correctly.")
    # --- [Code Improvement] End ---

    # --- Restore all warnings ---
    warnings.filterwarnings("default", category=UserWarning)
    # --- End ---

    print("\n--- Script execution finished ---")
