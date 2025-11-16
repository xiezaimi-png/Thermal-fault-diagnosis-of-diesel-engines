import numpy as np
import pandas as pd
import warnings
import matplotlib.pyplot as plt
import seaborn as sns

# --- [NEW] Import GA library ---
# You must install this library: pip install geneticalgorithm
try:
    from geneticalgorithm import geneticalgorithm as ga
except ImportError:
    print("=" * 50)
    print("Warning: 'geneticalgorithm' library not found.")
    print("Please install: pip install geneticalgorithm")
    print("Will skip Genetic Algorithm (GA) comparison.")
    print("=" * 50)
    ga = None  # Set to None to skip later

# --- Sklearn ---
from matplotlib.colors import LinearSegmentedColormap
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# --- Scikit-Optimize (Skopt) ---
from skopt import gp_minimize, dummy_minimize, forest_minimize  # Import other optimizers
from skopt.space import Integer, Categorical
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

    # --- 1. Replace with your CSV data ---
    print("Step 1: Preparing data...")
    try:
        data = pd.read_csv('../data/100%_Target_Total.csv')
    except FileNotFoundError:
        print("Error: CSV file not found. Please ensure the path '../data/Engine_dataset.csv' is correct.")
        exit()

    X = data.drop('y_label', axis=1)
    y = data['y_label']

    Class = ['d1', 'd2', 'd3', 'd4', 'd5', 'd6', 'd7', 'd8', 'd9', 'd10', 'd11']
    Label = ['p1', 'p2', 'p3', 'p4', 'p5', 'p6', 'p7', 'p8', 'p9', 'p10', 'p11', 'p12', 'p13', 'p14', 'p15', 'p16',
             'p17',
             'p18', 'p19', 'p20', 'p21', 'p22', 'p23', 'p24']

    features = data.columns[:-1]  # Select all columns except the last one as features

    # --- [Code completion 1/2: Heatmap] ---
    print("Running: Correlation Heatmap")
    # Parameter correlation analysis. Calculate the correlation matrix between parameters (Pearson correlation).
    data_scaled_df = pd.DataFrame(data[features], columns=features)
    corr_matrix = data_scaled_df.corr()
    # Define parameter names (P1 to P24)
    param_names = [f'P{i + 1}' for i in range(24)]

    # Convert the correlation matrix to a Pandas DataFrame
    df_corr = pd.DataFrame(corr_matrix.values, index=param_names, columns=param_names)

    np.fill_diagonal(df_corr.values, 1)  # Ensure the diagonal values are 1

    # 1. Create a custom colormap
    base_color = '#D62728'  # Select the base color (here, red)
    # Generate a gradient from light to dark (smaller values = lighter color)
    colors = [sns.light_palette(base_color, n_colors=20)[0],  # Lightest color
              sns.light_palette(base_color, n_colors=20)[-1]]  # Darkest color (base_color)
    cmap = LinearSegmentedColormap.from_list("custom_cmap", colors, N=256)

    # 2. Create a mask for the diagonal
    mask = np.eye(len(df_corr), dtype=bool)

    # Plot the heatmap
    plt.figure(figsize=(16, 12))
    # First, plot the off-diagonal elements (using the custom gradient cmap)
    heatmap = sns.heatmap(
        df_corr,
        mask=mask,  # hide the diagonal
        annot=True,
        fmt=".2f",
        cmap=cmap,
        vmin=0,
        vmax=1,
        annot_kws={"size": 12},
        cbar_kws={"shrink": 0.8}
    )

    # Then, plot the diagonal elements (using a fixed color)
    sns.heatmap(
        df_corr,
        mask=~mask,  # show only the diagonal
        annot=True,
        fmt=".2f",
        cmap=sns.color_palette([base_color]),  # single color
        vmin=0,
        vmax=1,
        annot_kws={"size": 12},
        cbar=False
    )

    # Get the colorbar object
    cbar = heatmap.collections[0].colorbar
    # Set the colorbar ticks to point inwards
    if cbar:
        cbar.ax.tick_params(
            direction='in',  # ticks inwards
            labelsize=15,  # tick label font size
        )
    # Set main plot tick parameters
    plt.tick_params(axis='both', which='both', length=0)
    plt.xticks(fontsize=15)  # Adjust x-axis tick label font size
    plt.yticks(fontsize=15)  # Adjust y-axis tick label font size
    # Set labels
    plt.xlabel('Thermal parameter', fontsize=20)
    plt.ylabel('Thermal parameter', fontsize=20)

    # Show the heatmap
    plt.plot()
    plt.show()
    # ====================================================================================================================

    # --- [Code completion 2/2: Mutual Information Plot] ---
    print("Running: Mutual Information Plot")
    # Calculate mutual information
    # 'X' represents the features, 'y' represents the target variable
    mi = mutual_info_classif(X, y, random_state=42)

    # Select features based on mutual information scores
    threshold = 0.950  # Set the MI threshold
    selected_features = np.where(mi > threshold)[0]
    print("Indices of selected features:", selected_features)

    # Convert the results to a DataFrame and sort
    # 'Label' is assumed to be a list of feature names
    mi_df = pd.DataFrame({'Feature': Label, 'MI Score': mi})
    mi_df = mi_df.sort_values('MI Score', ascending=False)

    # --- Plotting Section ---
    plt.figure(figsize=(20, 9))
    # Plot horizontal bar chart using Seaborn, already sorted by 'MI Score'
    sns.barplot(x='MI Score', y='Feature', data=mi_df, palette='viridis')

    # Add a vertical line for the threshold
    plt.axvline(x=threshold, color='red', linestyle='--')
    # Add text label for the threshold
    plt.text(threshold + 0.01, len(mi) / 2,  # Adjust text position
             f'Threshold = {threshold}',
             color='red', ha='left', va='center', backgroundcolor='white', fontsize=15)

    # Add value labels to each bar
    # Iterate through the bars (patches) in the plot
    for bar in plt.gca().patches:
        # Get the width of the bar (which is the MI score)
        width = bar.get_width()
        # Add text annotation
        plt.text(width + 0.01,  # Position x (slightly right of the bar)
                 bar.get_y() + bar.get_height() / 2,  # Position y (center of the bar)
                 f'{width:.4f}',  # Text to display (formatted score)
                 ha='left',  # Horizontal alignment
                 va='center',  # Vertical alignment
                 fontsize=15)

    # Customize plot ticks and labels
    plt.tick_params(axis='x', labelsize=15)
    plt.tick_params(axis='y', labelsize=15)
    plt.xlabel("Mutual information value", fontsize=20)
    plt.ylabel("Thermal parameter", fontsize=20)

    plt.tight_layout()  # Adjust layout to prevent labels from overlapping
    plt.plot()  # This line is not necessary for showing the plot
    plt.show()  # Display the plot
    # ====================================================================================================================

    # --- Step 1 (Continued): Data Processing ---
    # Get the number of classes
    N_CLASSES = y.nunique()
    print(f"Data loaded. Loaded from CSV. Number of classes: {N_CLASSES}")

    # Add noise
    noise_level = 0.02  # 2% noise
    noise = X.values * noise_level * np.random.randn(*X.shape)
    X = X + noise
    print(f"Added {noise_level * 100}% noise.")

    # Feature selection
    selected_features_indices = np.array([4, 5, 6, 7, 8, 9, 10, 14, 16, 20, 21, 23])
    # Use .iloc to select from DataFrame to preserve feature names
    X_selected = X.iloc[:, selected_features_indices]

    # Data split (splitting the DataFrame)
    X_train, X_test, y_train, y_test = train_test_split(
        X_selected, y,
        test_size=0.2,  # Use your specified 0.2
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
    # --- Step 1 End ---

    # --- 2. Define hyperparameter search space ---
    print("\nStep 2: Defining hyperparameter search space...")
    # This space is for SKOPT-based optimizers
    search_space = [
        Categorical(['sqrt', 'log2'], name='max_features'),
        Integer(3, 10, name='min_samples_leaf'),
        Integer(5, 50, name='n_estimators'),
        Integer(3, 15, name='max_depth')
    ]

    # --- 3. Define objective function (for Bayesian Optimization) ---
    print("\nStep 3: Defining objective function...")

    # This model instance is shared by all optimizers
    rf_model_for_opt = RandomForestClassifier(criterion='gini', random_state=42)


    # Objective function for SKOPT (BO, Random Search)
    @use_named_args(search_space)
    def objective_function_skopt(**params):
        rf_model_for_opt.set_params(**params)

        score = np.mean(cross_val_score(
            rf_model_for_opt,
            X_train_scaled,
            y_train,
            cv=3,
            n_jobs=1,
            scoring='accuracy'
        ))
        return -score  # skopt minimizes, so we return negative accuracy


    # Objective function for GA (Genetic Algorithm)
    # GA libraries pass a vector 'x', not named args
    def objective_function_ga(x):
        # x[0] = max_features (0='sqrt', 1='log2')
        # x[1] = min_samples_leaf
        # x[2] = n_estimators
        # x[3] = max_depth

        # 1. Map parameters from vector
        max_features_val = 'sqrt' if int(x[0]) == 0 else 'log2'

        params = {
            'max_features': max_features_val,
            'min_samples_leaf': int(x[1]),
            'n_estimators': int(x[2]),
            'max_depth': int(x[3])
        }

        # 2. Run cross-validation
        rf_model_for_opt.set_params(**params)
        score = np.mean(cross_val_score(
            rf_model_for_opt,
            X_train_scaled,
            y_train,
            cv=3,
            n_jobs=1,
            scoring='accuracy'
        ))
        # GA minimizes, so we return -score
        return -score


    # --- 4. [REVISED] Run Optimization Algorithm Comparison ---
    print("\nStep 4: Starting Hyperparameter Optimization Comparison...")
    print("This will take some time...")

    N_CALLS = 50  # Total number of evaluations for each algorithm
    N_INITIAL_POINTS = 10  # For BO

    optimization_results = {}

    # --- 4.A: Standard Bayesian Optimization (BO-GP) ---
    print("\nRunning 1/4: Standard Bayesian Optimization (GP)...")
    opt_result_gp = gp_minimize(
        func=objective_function_skopt,
        dimensions=search_space,
        n_calls=N_CALLS,
        n_initial_points=N_INITIAL_POINTS,
        acq_func='EI',
        random_state=42,
        n_jobs=1
    )
    # Store results in a standard dictionary format
    params_list_gp = opt_result_gp.x
    optimization_results['BO (GP)'] = {
        'score': -opt_result_gp.fun,
        'params_dict': {
            'max_features': params_list_gp[0],
            'min_samples_leaf': params_list_gp[1],
            'n_estimators': params_list_gp[2],
            'max_depth': params_list_gp[3]
        }
    }

    # --- 4.B: Bayesian Optimization (BO-RF) ---
    print("\nRunning 2/4: Bayesian Optimization (Random Forest)...")
    opt_result_rf = forest_minimize(
        func=objective_function_skopt,
        dimensions=search_space,
        n_calls=N_CALLS,
        n_initial_points=N_INITIAL_POINTS,
        random_state=42,
        n_jobs=1
    )
    params_list_rf = opt_result_rf.x
    optimization_results['BO (RF)'] = {
        'score': -opt_result_rf.fun,
        'params_dict': {
            'max_features': params_list_rf[0],
            'min_samples_leaf': params_list_rf[1],
            'n_estimators': params_list_rf[2],
            'max_depth': params_list_rf[3]
        }
    }

    # --- 4.C: Random Search (Baseline) ---
    print("\nRunning 3/4: Random Search...")
    opt_result_dummy = dummy_minimize(
        func=objective_function_skopt,
        dimensions=search_space,
        n_calls=N_CALLS,
        random_state=42
    )
    params_list_dummy = opt_result_dummy.x
    optimization_results['Random Search'] = {
        'score': -opt_result_dummy.fun,
        'params_dict': {
            'max_features': params_list_dummy[0],
            'min_samples_leaf': params_list_dummy[1],
            'n_estimators': params_list_dummy[2],
            'max_depth': params_list_dummy[3]
        }
    }

    # --- 4.D: Genetic Algorithm (GA) ---
    if ga is not None:
        print("\nRunning 4/4: Genetic Algorithm (GA)...")
        # Define the search space for GA
        # Matches the 'search_space'
        varbound = np.array([
            [0, 1],  # max_features: 0='sqrt', 1='log2'
            [3, 10],  # min_samples_leaf
            [5, 50],  # n_estimators
            [3, 15]  # max_depth
        ])
        # vartype = ['int', 'int', 'int', 'int'] # <--- [Deleted] This line is no longer needed

        # To get ~N_CALLS evaluations: population * max_num_iteration ~= N_CALLS
        ga_pop_size = 10
        ga_max_iter = 5  # Total evals = 10 * 5 = 50

        # --- [FIX] ---
        # 1. Define algorithm_parameters dictionary separately
        algorithm_parameters_dict = {
            'max_num_iteration': ga_max_iter,
            'population_size': ga_pop_size,
            'elit_ratio': 0.01,
            'parents_portion': 0.3,
            'crossover_probability': 0.5,
            'mutation_probability': 0.1,
            'crossover_type': 'uniform',
            'max_iteration_without_improv': None
        }

        # 2. Call the constructor with the correct parameter 'variable_type'
        ga_model = ga(
            function=objective_function_ga,
            dimension=4,
            variable_type='int',  # <--- [FIX] Changed 'variable_type_array' to 'variable_type'
            variable_boundaries=varbound,
            algorithm_parameters=algorithm_parameters_dict
        )
        # --- [END FIX] ---

        ga_model.run()

        # Get best parameters and map them to our dict format
        ga_best_params = ga_model.best_variable
        optimization_results['GA'] = {
            'score': -ga_model.best_function,
            'params_dict': {
                'max_features': 'sqrt' if int(ga_best_params[0]) == 0 else 'log2',
                'min_samples_leaf': int(ga_best_params[1]),
                'n_estimators': int(ga_best_params[2]),
                'max_depth': int(ga_best_params[3])
            }
        }
    else:
        print("\nSkipping 4/4: Genetic Algorithm (GA) (library not found).")

    print("\n" + "=" * 50)
    print("Step 4: Optimization Comparison Complete.")
    print("=" * 50)
    print("\nNOTE: PSO was not run as it is ill-suited for mixed (categorical/integer) search spaces.")

    # --- 5. [REVISED] Output optimization results and select best ---
    print("\nStep 5: Outputting Optimization Comparison results...")

    print("\n--- Optimization Performance Summary ---")
    print(f"{'Algorithm':<20} | {'Best CV Score':<15} | {'Parameters'}")
    print("-" * 70)

    best_algo = ''
    best_score = -1.0

    for algo, results in optimization_results.items():
        score = results['score']
        params = results['params_dict']
        print(f"{algo:<20} | {score:<15.4f} | {params}")

        if score > best_score:
            best_score = score
            best_algo = algo

    # Select the overall best parameters to use for the rest of the script
    best_params_from_opt = optimization_results[best_algo]['params_dict']

    print("-" * 70)
    print(f"\n--- Overall Best Algorithm: {best_algo} (Score: {best_score:.4f}) ---")
    print("Using these parameters for the final model.")
    print(f"  max_features:     {best_params_from_opt['max_features']}")
    print(f"  min_samples_leaf: {best_params_from_opt['min_samples_leaf']}")
    print(f"  n_estimators:     {best_params_from_opt['n_estimators']}")
    print(f"  max_depth:        {best_params_from_opt['max_depth']}")

    # This is the final parameter set for Step 6
    best_params = best_params_from_opt.copy()
    best_params['criterion'] = 'gini'
    best_params['random_state'] = 42

    # --- 6. Train final model with best parameters (on all features) ---
    print("\nStep 6: Training final model with *best* parameters on *all* selected features...")
    # best_params is now the dictionary from the winning algorithm
    final_rf_model = RandomForestClassifier(**best_params)
    final_rf_model.fit(X_train_scaled, y_train)

    test_accuracy = final_rf_model.score(X_test_scaled, y_test)
    print(f"Final model accuracy on test set (all selected features): {test_accuracy:.4f}")

    # --- Suppress benign warnings ---
    warnings.filterwarnings("ignore", category=UserWarning, message="X has feature names, but")
    # --- End ---

    # --- 7. (New) Optimize feature selection using TreeSHAP ---
    print("\n" + "=" * 30)
    print("Step 7: Feature selection using TreeSHAP")
    print("=" * 30)
    print("Calculating SHAP values (this may take longer for multi-class)...")

    explainer = shap.TreeExplainer(final_rf_model)
    # SHAP explainer must use the same data as when the model was trained (X_train_scaled)
    shap_exp = explainer(X_train_scaled)
    shap_values_tensor = shap_exp.values

    print(f"SHAP values tensor shape: {shap_values_tensor.shape}")

    vals = np.abs(shap_values_tensor).mean(axis=(0, 2))
    # Get feature names from X_train (DataFrame)
    feature_names = X_train.columns

    shap_importance_df = pd.DataFrame({
        'feature': feature_names,
        'mean_abs_shap': vals
    }).sort_values(by='mean_abs_shap', ascending=False)

    print("\nGlobal feature importance calculated by TreeSHAP (Top 10):")
    print(shap_importance_df.head(10))

    TOP_K_FEATURES = 10  # Let's assume we only keep Top 10 (since you started with 12)
    top_features = shap_importance_df['feature'].iloc[:TOP_K_FEATURES].tolist()

    print(f"\nSelected Top {TOP_K_FEATURES} features: {top_features}")

    # Select new feature subset from original DataFrames
    X_train_shap_selected = X_train[top_features]
    X_test_shap_selected = X_test[top_features]

    print(f"New training set dimensions: {X_train_shap_selected.shape}")

    # Must create a new Scaler for this new data subset
    scaler_shap = StandardScaler()
    X_train_shap_scaled = scaler_shap.fit_transform(X_train_shap_selected)
    X_test_shap_scaled = scaler_shap.transform(X_test_shap_selected)

    print("\nRetraining model using SHAP-selected features (and rescaling)...")
    rf_model_shap_optimized = RandomForestClassifier(**best_params)
    rf_model_shap_optimized.fit(X_train_shap_scaled, y_train)  # Train on scaled data

    shap_test_accuracy = rf_model_shap_optimized.score(X_test_shap_scaled, y_test)  # Evaluate on scaled data

    print("\n" + "--- Performance Comparison ---")
    print(f"Original model ({X_train.shape[1]} features) test accuracy: {test_accuracy:.4f}")
    print(f"SHAP-optimized ({TOP_K_FEATURES} features) test accuracy: {shap_test_accuracy:.4f}")

    if shap_test_accuracy >= test_accuracy - 0.005:
        print("Result: SHAP feature selection successful (similar or better performance, but simpler model).")
    else:
        print(
            "Result: SHAP feature selection led to performance drop (Top_K might be wrong or all original features were important).")

    # --- 8. (New) Improved DS Evidence Theory Fusion (Runnable Demo) ---
    print("\n" + "=" * 40)
    print(f"Step 8: Improved DS Evidence Theory Fusion ({N_CLASSES} classes)")
    print("=" * 40)

    try:
        print("Executing DS fusion using NumPy...")
        FOD = [f'Class {i}' for i in range(N_CLASSES)]

        N_SAMPLES_TO_TEST = 5
        # Get scaled test samples for prediction
        X_test_sample_scaled = X_test_scaled[:N_SAMPLES_TO_TEST, :]
        y_test_sample = y_test.iloc[:N_SAMPLES_TO_TEST].values  # .values to convert to numpy

        all_tree_probs = []
        for tree in final_rf_model.estimators_:
            # Tree models must use scaled data for prediction
            all_tree_probs.append(tree.predict_proba(X_test_sample_scaled))

        print(f"Obtained predictions from {len(all_tree_probs)} trees for {N_SAMPLES_TO_TEST} samples.")

        for sample_idx in range(N_SAMPLES_TO_TEST):
            print(f"\n--- Fusing Test Sample {sample_idx} ---")
            print(f"True Label: {y_test_sample[sample_idx]}")

            # Standard RF must also use scaled data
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
            fused_bba_vec = np.dot(weights_vec, bba_matrix).flatten()  # (n_classes,)

            # 8.D: Decision (using NumPy)
            # For singleton BBAs, the Pignistic probability is the BBA vector itself
            ds_pred = np.argmax(fused_bba_vec)
            ds_max_prob = fused_bba_vec[ds_pred]

            print(f"Improved DS prediction: {ds_pred} (Pignistic prob: {ds_max_prob:.3f})")

            if ds_pred == standard_rf_pred:
                print("  -> DS prediction matches standard RF.")
            else:
                print(f"  -> DS prediction differs from standard RF ({standard_rf_pred}).")

    except Exception as e:
        print(f"\nError during DS fusion in Step 8: {e}")
        print("DS fusion part may not have executed correctly.")
    # --- End ---

    # --- 9. (New) Ablation Study ---
    print("\n" + "=" * 50)
    print("Step 9: Ablation Study")
    print("=" * 50)

    # --- Strategy 3: Remove the improved Bayesian optimization algorithm ---
    # Compare "Default RF" with the "winning optimization algorithm from Step 4"
    print("\n--- Strategy 3: No Optimization (Default RF) ---")
    print("Training default Random Forest...")
    # Use selected features, but default hyperparameters
    rf_default = RandomForestClassifier(random_state=42)
    # We still use the *selected* features (X_train_scaled) from the main script
    rf_default.fit(X_train_scaled, y_train)
    acc_strategy_3 = rf_default.score(X_test_scaled, y_test)
    print(f"Accuracy (Default RF, {X_train.shape[1]} features): {acc_strategy_3:.4f}")

    # --- Strategies 1 & 2: DS Fusion Ablation ---
    print("\n--- Strategies 1 & 2: DS Fusion Ablation (IDS-I & IDS-L) ---")
    print("Calculating predictions for all trees on the *entire* test set...")

    # We use the 'final_rf_model' (the one *with* Bayesian Opt) as the base for DS fusion
    all_tree_probs_test = []
    for tree in final_rf_model.estimators_:
        all_tree_probs_test.append(tree.predict_proba(X_test_scaled))

    print(f"...Done. Obtained {len(all_tree_probs_test)} tree predictions for {X_test_scaled.shape[0]} test samples.")

    n_test_samples = X_test_scaled.shape[0]
    n_trees = len(final_rf_model.estimators_)
    max_ent = np.log2(N_CLASSES) if N_CLASSES > 1 else 1.0

    preds_strategy_1 = []  # IDS-I
    preds_strategy_2 = []  # IDS-L
    preds_ids_full = []  # Full IDS (for comparison)

    print("Fusing predictions for each test sample (this may take a moment)...")

    for sample_idx in range(n_test_samples):
        # 1. Get all BBAs (probability vectors) for this sample
        tree_bbas_vecs = [all_tree_probs_test[tree_idx][sample_idx] for tree_idx in range(n_trees)]

        # 2. Calculate weights (Entropy)
        tree_entropies = []
        for bba_vec in tree_bbas_vecs:
            probs_sum = np.sum(bba_vec)
            if probs_sum > 0:
                probs_norm = bba_vec / probs_sum
            else:
                # Handle case of all-zero probabilities (should be rare)
                probs_norm = np.ones(N_CLASSES) / N_CLASSES
            ent = shannon_entropy_scipy(probs_norm, base=2)
            tree_entropies.append(ent)

        weights_entropy = 1.0 - (np.array(tree_entropies) / max_ent)

        # 3. Calculate weights (Distance/Conflict)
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

        # 4. Apply weighting strategies
        
        # Full IDS (Baseline for fusion)
        weights_ids = weights_entropy * weights_distance
        weights_sum_ids = np.sum(weights_ids)
        if weights_sum_ids > 0:
            final_weights_ids = weights_ids / weights_sum_ids
        else:
            final_weights_ids = np.ones(n_trees) / n_trees

        # Strategy 1: IDS-I (Entropy only)
        weights_s1 = weights_entropy
        weights_sum_s1 = np.sum(weights_s1)
        if weights_sum_s1 > 0:
            final_weights_s1 = weights_s1 / weights_sum_s1
        else:
            final_weights_s1 = np.ones(n_trees) / n_trees
            
        # Strategy 2: IDS-L (Distance/Conflict only)
        weights_s2 = weights_distance
        weights_sum_s2 = np.sum(weights_s2)
        if weights_sum_s2 > 0:
            final_weights_s2 = weights_s2 / weights_sum_s2
        else:
            final_weights_s2 = np.ones(n_trees) / n_trees

        # 5. Fuse and get decisions
        bba_matrix = np.array(tree_bbas_vecs)  # (n_trees, n_classes)

        fused_bba_ids = np.dot(final_weights_ids.reshape(1, -1), bba_matrix).flatten()
        fused_bba_s1 = np.dot(final_weights_s1.reshape(1, -1), bba_matrix).flatten()
        fused_bba_s2 = np.dot(final_weights_s2.reshape(1, -1), bba_matrix).flatten()

        preds_ids_full.append(np.argmax(fused_bba_ids))
        preds_strategy_1.append(np.argmax(fused_bba_s1))
        preds_strategy_2.append(np.argmax(fused_bba_s2))

    print("...Fusion complete.")

    # --- 6. Calculate accuracies and show results ---
    print("\nCalculating final ablation accuracies...")

    # Baseline: RF w/ Bayesian Opt (from Step 6)
    acc_baseline = test_accuracy 
    
    # Full IDS (re-calculated on full test set)
    acc_ids_full = accuracy_score(y_test, preds_ids_full)
    
    # Strategy 1
    acc_strategy_1 = accuracy_score(y_test, preds_strategy_1)
    
    # Strategy 2
    acc_strategy_2 = accuracy_score(y_test, preds_strategy_2)
    
    # Strategy 3 (already calculated)
    
    print("\n" + "=" * 50)
    print("--- ABLATION STUDY RESULTS ---")
    print("=" * 50)
    print(f"Baseline (RF w/ {best_algo} Opt):   {acc_baseline:.4f} (Accuracy from Step 6)")
    print(f"Strategy 3 (RF w/o Optimization):    {acc_strategy_3:.4f}")
    print("-" * 50)
    print(f"Full IDS (Entropy * Conflict):       {acc_ids_full:.4f} (DS fusion on Baseline model)")
    print(f"Strategy 1 (IDS-I, Entropy only):    {acc_strategy_1:.4f}")
    print(f"Strategy 2 (IDS-L, Conflict only):   {acc_strategy_2:.4f}")
    print("=" * 50)
    # --- [NEW] End of Step 9 ---
    
    # --- Restore all warnings ---
    warnings.filterwarnings("default", category=UserWarning)
    # --- End ---

    print("\n--- Script execution finished ---")
