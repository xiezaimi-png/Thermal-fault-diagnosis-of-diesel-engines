import numpy as np
import pandas as pd
import warnings
import matplotlib.pyplot as plt
import seaborn as sns

# This script requires the 'geneticalgorithm' library: pip install geneticalgorithm
try:
    from geneticalgorithm import geneticalgorithm as ga
except ImportError:
    print("=" * 50)
    print("Warning: 'geneticalgorithm' library not found.")
    print("Please install: pip install geneticalgorithm")
    print("Will skip Genetic Algorithm (GA) comparison.")
    print("=" * 50)
    ga = None  # Set to None to skip GA comparison later

# This script requires PyTorch and PyTorch Geometric for the skeleton models
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import TensorDataset, DataLoader
except ImportError:
    print("=" * 50)
    print("Warning: 'torch' library not found.")
    print("Please install: pip install torch")
    print("PyTorch-based model skeletons (DFCSSAEs, BSD-SDAE) will not run.")
    print("=" * 50)
    torch = None

try:
    import torch_geometric.nn as gnn
    from torch_geometric.data import Data
    from sklearn.neighbors import kneighbors_graph
except ImportError:
    print("=" * 50)
    print("Warning: 'torch_geometric' library not found.")
    print("Please install: pip install torch_geometric")
    print("The MGCN-TMIF model skeleton will not run.")
    print("=" * 50)
    gnn = None

# --- Scikit-Learn ---
from matplotlib.colors import LinearSegmentedColormap
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder

# --- Scikit-Optimize (Skopt) ---
from skopt import gp_minimize, dummy_minimize, forest_minimize  # Import optimizers for comparison
from skopt.space import Integer, Categorical
from skopt.utils import use_named_args

# --- SHAP ---
import shap

# --- DS Evidence Theory (NumPy Implementation) ---
from scipy.stats import entropy as shannon_entropy_scipy


# =============================================================================
# --- Helper Functions & Model Definitions ---
# =============================================================================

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


# --- Skeleton Class 1: MGCN-TMIF ---
if gnn is not None and torch is not None:
    class MGCN_TMIF_Model(BaseEstimator, ClassifierMixin):
        """
        Skeleton class for the MGCN-TMIF model.
        You must implement the "TODO" sections based on your paper.
        """

        def __init__(self, n_features, n_classes, k_neighbors=5, learning_rate=0.01, epochs=100, device='cpu'):
            self.n_features = n_features
            self.n_classes = n_classes
            self.k_neighbors = k_neighbors  # K for the K-NN graph
            self.learning_rate = learning_rate
            self.epochs = epochs
            self.device = torch.device(device)
            self.model = None
            self.label_encoder_ = None

        def _build_graph(self, X):
            """ (Private method) TODO: Implement graph construction from tabular data. """
            # This is a critical step! Using K-NN as an example.
            adjacency_matrix = kneighbors_graph(X, self.k_neighbors, mode='connectivity', include_self=False)
            coo = adjacency_matrix.tocoo()
            edge_index = torch.tensor([coo.row, coo.col], dtype=torch.long).to(self.device)
            return edge_index

        def _define_gcn_architecture(self):
            """ (Private method) TODO: Define your "Modified GCN" architecture. """

            class SimpleGCN(nn.Module):
                def __init__(self, in_feat, out_classes):
                    super(SimpleGCN, self).__init__()
                    # Abstract mentions "deep mining", so multiple layers might be needed.
                    self.conv1 = gnn.GCNConv(in_feat, 64)
                    self.conv2 = gnn.GCNConv(64, out_classes)

                def forward(self, x, edge_index):
                    x = self.conv1(x, edge_index).relu()
                    x = self.conv2(x, edge_index)

                    # TODO: Combine with Dirichlet
                    # Abstract mentions "combining with Dirichlet"
                    # Alphas must be positive, so use softplus.
                    alphas = torch.nn.functional.softplus(x) + 1.0
                    return alphas

            return SimpleGCN(self.n_features, self.n_classes).to(self.device)

        def _dirichlet_loss(self, alphas, y_true):
            """ (Private method) TODO: Define the evidential deep learning loss. """
            y_one_hot = torch.nn.functional.one_hot(y_true, num_classes=self.n_classes).float()
            S = torch.sum(alphas, dim=1)
            # This is a standard Evidential Loss (Type-II MLO)
            loss = torch.sum(y_one_hot * (torch.digamma(S) - torch.digamma(alphas)) +
                             (1.0 - y_one_hot) * (torch.log(alphas) - torch.digamma(alphas) + torch.digamma(S)))
            return torch.mean(loss)

        def fit(self, X, y):
            self.label_encoder_ = LabelEncoder()
            y_encoded = self.label_encoder_.fit_transform(y)

            X_tensor = torch.tensor(X, dtype=torch.float).to(self.device)
            y_tensor = torch.tensor(y_encoded, dtype=torch.long).to(self.device)

            print("MGCN-TMIF: Building graph...")
            edge_index = self._build_graph(X)
            self.graph_data_ = Data(x=X_tensor, edge_index=edge_index, y=y_tensor)

            self.model = self._define_gcn_architecture()

            optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)

            print("MGCN-TMIF: Starting training...")
            self.model.train()
            for epoch in range(self.epochs):
                optimizer.zero_grad()
                alphas = self.model(self.graph_data_.x, self.graph_data_.edge_index)
                loss = self._dirichlet_loss(alphas, self.graph_data_.y)
                loss.backward()
                optimizer.step()
                if (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch + 1}/{self.epochs}, Loss: {loss.item():.4f}")
            print("MGCN-TMIF: Training complete.")
            self.model.eval()
            return self

        def predict(self, X):
            if self.model is None:
                raise RuntimeError("Model is not trained. Call fit() first.")

            # --- TODO: GCN Prediction Logic ---
            # GCNs are transductive, so handling new (test) samples is complex.
            # This is a *major* simplification (simulated output) as a placeholder.
            # You MUST replace this with the method from your paper.

            print("MGCN-TMIF: Warning - Using placeholder prediction logic.")
            with torch.no_grad():
                # [Simulated output, as GCN prediction logic is complex]
                alphas = torch.rand(X.shape[0], self.n_classes).to(self.device) + 1.0
                evidence = alphas - 1.0

                # TODO: Implement "reduced D-S evidence theory (DST)"
                # Placeholder: use max evidence
                final_decision_indices = torch.argmax(evidence, dim=1)

                final_predictions = self.label_encoder_.inverse_transform(final_decision_indices.cpu().numpy())
                return final_predictions

        def score(self, X, y):
            y_pred = self.predict(X)
            return accuracy_score(y, y_pred)

# --- Skeleton Class 2: DFCSSAEs ---
if torch is not None:
    class _SAE_Softmax_Module(nn.Module):
        """Helper class for the Stacked Autoencoder (SAE) + Softmax model."""

        def __init__(self, n_features, n_classes, hidden_layers=[100, 50]):
            super(_SAE_Softmax_Module, self).__init__()
            layers = []
            in_feat = n_features
            for h_dim in hidden_layers:
                layers.append(nn.Linear(in_feat, h_dim))
                layers.append(nn.ReLU())
                in_feat = h_dim
            self.encoder = nn.Sequential(*layers)
            self.classifier = nn.Linear(in_feat, n_classes)

        def forward(self, x):
            features = self.encoder(x)
            logits = self.classifier(features)
            return logits

        def predict_proba(self, X_tensor):
            self.eval()
            with torch.no_grad():
                logits = self.forward(X_tensor)
                probas = torch.softmax(logits, dim=1)
                return probas


    class DFCSSAEs_Model(BaseEstimator, ClassifierMixin):
        """Skeleton for the DFCSSAEs framework."""

        def __init__(self, learning_rate=0.01, epochs=50, batch_size=32):
            self.learning_rate = learning_rate
            self.epochs = epochs
            self.batch_size = batch_size
            self.label_encoder_ = None
            self.n_classes_ = 0
            self.sub_blocks_ = {}
            self.coarse_models_ = {}
            self.fine_model_unclassifiable_ = None

        # --- STAGE 1: SUB-BLOCK DIVISION ---
        def _stage1_sub_block_division(self, X, y):
            print("DFCSSAEs: Running Stage 1: Sub-block Division...")
            # TODO: Use "prior knowledge" and MI to divide features.
            # EXAMPLE SKELETON: Manually create two blocks.
            n_features = X.shape[1]
            mid_point = n_features // 2
            self.sub_blocks_[0] = list(range(0, mid_point))
            self.sub_blocks_[1] = list(range(mid_point, n_features))
            print(f"  > (Placeholder) Created {len(self.sub_blocks_)} sub-blocks.")
            # TODO: Use "feature visualization" to identify "composite classes".
            pass

        # --- STAGE 2: COARSE DIAGNOSIS ---
        def _train_sae_softmax(self, X_train, y_train, n_features, n_classes):
            """Helper to train a single SAE-Softmax model."""
            model = _SAE_Softmax_Module(n_features, n_classes)
            optimizer = optim.Adam(model.parameters(), lr=self.learning_rate)
            criterion = nn.CrossEntropyLoss()
            dataset = TensorDataset(X_train, y_train)
            loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
            model.train()
            for epoch in range(self.epochs):
                for X_batch, y_batch in loader:
                    optimizer.zero_grad()
                    logits = model(X_batch)
                    loss = criterion(logits, y_batch)
                    loss.backward()
                    optimizer.step()
            model.eval()
            return model

        def _stage2_coarse_diagnosis(self, X, y):
            print("DFCSSAEs: Running Stage 2: Coarse Diagnosis Training...")
            X_tensor = torch.tensor(X, dtype=torch.float)
            y_tensor = torch.tensor(y, dtype=torch.long)

            for block_id, feature_indices in self.sub_blocks_.items():
                print(f"  > Training coarse model for sub-block {block_id}...")
                X_sub = X_tensor[:, feature_indices]
                n_features_sub = len(feature_indices)
                # TODO: y_sub logic might be complex if using composite classes
                y_sub = y_tensor

                sae_model = self._train_sae_softmax(X_sub, y_sub, n_features_sub, self.n_classes_)
                self.coarse_models_[block_id] = sae_model

        # --- STAGE 3: FINE DIAGNOSIS (TRAINING) ---
        def _stage3_weighted_ds_fusion(self, coarse_evidence_list):
            """ TODO: Implement the Weighted D-S Evidence Theory. """
            # Placeholder: Simple averaging (NOT D-S)
            fused_probas = torch.zeros_like(coarse_evidence_list[0])
            for probas in coarse_evidence_list:
                fused_probas += probas
            fused_probas /= len(coarse_evidence_list)

            # TODO: Identify "unclassifiable faults"
            # Placeholder: Mark samples with small margin as unclassifiable
            sorted_probas, _ = torch.sort(fused_probas, dim=1, descending=True)
            margin = sorted_probas[:, 0] - sorted_probas[:, 1]
            unclassifiable_mask = (margin < 0.1).cpu().numpy()  # Example threshold

            return fused_probas, unclassifiable_mask

        def _get_coarse_evidence(self, X_tensor):
            coarse_evidence_list = []
            for block_id, model in self.coarse_models_.items():
                feature_indices = self.sub_blocks_[block_id]
                X_sub = X_tensor[:, feature_indices]
                probas = model.predict_proba(X_sub)
                coarse_evidence_list.append(probas)
            return coarse_evidence_list

        def _stage3_fine_diagnosis_train(self, X, y):
            print("DFCSSAEs: Running Stage 3: Fine Diagnosis Training...")
            X_tensor = torch.tensor(X, dtype=torch.float)
            y_tensor = torch.tensor(y, dtype=torch.long)

            coarse_evidence_list = self._get_coarse_evidence(X_tensor)
            _, unclassifiable_mask = self._stage3_weighted_ds_fusion(coarse_evidence_list)

            X_unclassifiable = X_tensor[unclassifiable_mask]
            y_unclassifiable = y_tensor[unclassifiable_mask]

            if len(X_unclassifiable) > 0:
                print(f"  > Found {len(X_unclassifiable)} unclassifiable samples.")
                print("  > Training final fine-diagnosis model...")
                self.fine_model_unclassifiable_ = self._train_sae_softmax(
                    X_unclassifiable, y_unclassifiable,
                    n_features=X.shape[1], n_classes=self.n_classes_
                )
            else:
                print("  > No unclassifiable samples found. Skipping fine model.")
                self.fine_model_unclassifiable_ = None

        # --- SKLEARN API METHODS ---
        def fit(self, X, y):
            self.label_encoder_ = LabelEncoder()
            y_encoded = self.label_encoder_.fit_transform(y)
            self.n_classes_ = len(self.label_encoder_.classes_)

            self._stage1_sub_block_division(X, y_encoded)
            self._stage2_coarse_diagnosis(X, y_encoded)
            self._stage3_fine_diagnosis_train(X, y_encoded)

            print("DFCSSAEs: Model fitting complete.")
            return self

        def predict(self, X):
            if not self.coarse_models_:
                raise RuntimeError("Model is not fitted. Call fit() first.")

            X_tensor = torch.tensor(X, dtype=torch.float)

            coarse_evidence_list = self._get_coarse_evidence(X_tensor)
            fused_probas, unclassifiable_mask = self._stage3_weighted_ds_fusion(coarse_evidence_list)

            classifiable_mask = ~unclassifiable_mask
            _, initial_preds_indices = torch.max(fused_probas, dim=1)
            final_preds_indices = initial_preds_indices.cpu().numpy()

            if np.any(unclassifiable_mask) and self.fine_model_unclassifiable_ is not None:
                X_unclassifiable = X_tensor[unclassifiable_mask]
                probas_fine = self.fine_model_unclassifiable_.predict_proba(X_unclassifiable)
                _, preds_fine_indices = torch.max(probas_fine, dim=1)
                final_preds_indices[unclassifiable_mask] = preds_fine_indices.cpu().numpy()

            final_predictions = self.label_encoder_.inverse_transform(final_preds_indices)
            return final_predictions

        def score(self, X, y):
            y_pred = self.predict(X)
            return accuracy_score(y, y_pred)

# --- Skeleton Class 3: BSD-SDAE ---
if torch is not None:
    class BSD_SDAE_Model(BaseEstimator, ClassifierMixin):
        """
        Skeleton for the model based on Belief Sinkhorn Distance (BSD)
        and Stacked Denoising Autoencoders (SDAE).
        """

        def __init__(self, learning_rate=0.01, epochs=50, batch_size=32):
            self.learning_rate = learning_rate
            self.epochs = epochs
            self.batch_size = batch_size
            self.label_encoder_ = None
            self.n_classes_ = 0
            self.sub_blocks_ = {}
            self.models_ = {}

        # --- STAGE 1: FIT THE SDAE MODELS ---
        def _create_sub_blocks(self, X, y):
            """ TODO: Implement logic to identify "diverse monitoring data". """
            print("BSD_SDAE: (Placeholder) Creating sub-blocks...")
            n_features = X.shape[1]
            mid_point = n_features // 2
            self.sub_blocks_[0] = list(range(0, mid_point))
            self.sub_blocks_[1] = list(range(mid_point, n_features))
            print(f"  > Created {len(self.sub_blocks_)} data sources (sub-blocks).")

        def _train_single_sdae_classifier(self, X_train, y_train, n_features, n_classes):
            """Helper to train one _SDAE_Classifier_Module."""
            model = _SAE_Softmax_Module(n_features, n_classes)  # Using helper from DFCSSAEs
            optimizer = optim.Adam(model.parameters(), lr=self.learning_rate)
            criterion = nn.CrossEntropyLoss()
            dataset = TensorDataset(X_train, y_train)
            loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
            model.train()
            for epoch in range(self.epochs):
                for X_batch, y_batch in loader:
                    optimizer.zero_grad()
                    logits = model(X_batch)
                    loss = criterion(logits, y_batch)
                    loss.backward()
                    optimizer.step()
            model.eval()
            return model

        def fit(self, X, y):
            self.label_encoder_ = LabelEncoder()
            y_encoded = self.label_encoder_.fit_transform(y)
            self.n_classes_ = len(self.label_encoder_.classes_)

            self._create_sub_blocks(X, y_encoded)

            print("BSD_SDAE: Training SDAE-classifiers for each data source...")
            X_tensor = torch.tensor(X, dtype=torch.float)
            y_tensor = torch.tensor(y_encoded, dtype=torch.long)

            for block_id, feature_indices in self.sub_blocks_.items():
                print(f"  > Training model for source {block_id}...")
                X_sub = X_tensor[:, feature_indices]
                n_features_sub = len(feature_indices)
                sdae_model = self._train_single_sdae_classifier(X_sub, y_tensor, n_features_sub, self.n_classes_)
                self.models_[block_id] = sdae_model

            print("BSD_SDAE: Model fitting complete.")
            return self

        # --- STAGE 2: PREDICTION & FUSION ---
        def _calculate_deng_entropy(self, bpa):
            """ TODO: Implement Deng Entropy. This is NOT Shannon entropy. """
            # Placeholder: returning random uncertainty
            uncertainty = torch.rand(bpa.shape[0])
            return uncertainty

        def _calculate_belief_sinkhorn(self, bpa_list):
            """ TODO: Implement Belief Sinkhorn Distance (BSD). Requires POT library. """
            # Placeholder: returning a matrix of random conflicts
            num_sources = len(bpa_list)
            N_samples = bpa_list[0].shape[0]
            conflict_matrix = torch.rand(N_samples, num_sources, num_sources)
            return conflict_matrix

        def _calculate_reliability_factor(self, bpa_list):
            """ TODO: Combine BSD and Deng Entropy to form reliability. """
            uncertainties = torch.stack(
                [self._calculate_deng_entropy(bpa) for bpa in bpa_list], dim=1
            )  # (N, num_sources)

            conflict_matrix = self._calculate_belief_sinkhorn(bpa_list)  # (N, num_sources, num_sources)

            # TODO: Combine them. Placeholder:
            avg_conflict = torch.mean(conflict_matrix, dim=2)  # (N, num_sources)
            reliability_factors = (1.0 - avg_conflict) * (1.0 - uncertainties)

            # Normalize factors
            reliability_factors = reliability_factors / torch.sum(
                reliability_factors, dim=1, keepdim=True
            )
            return reliability_factors  # Shape (N, num_sources)

        def _modify_and_fuse_bpas(self, bpa_list, reliability_factors):
            """ TODO: Modify BPAs and fuse them (e.g., weighted D-S). """
            # Placeholder: Weighted Average Fusion
            stacked_bpas = torch.stack(bpa_list, dim=1)  # (N, num_sources, C)
            weights = reliability_factors.unsqueeze(2)  # (N, num_sources, 1)
            weighted_bpas = stacked_bpas * weights
            fused_probas = torch.sum(weighted_bpas, dim=1)  # (N, C)
            return fused_probas

        def predict(self, X):
            if not self.models_:
                raise RuntimeError("Model is not fitted. Call fit() first.")

            X_tensor = torch.tensor(X, dtype=torch.float)

            # 1. Get BPAs from all SDAE models
            bpa_list = []
            for block_id, model in self.models_.items():
                feature_indices = self.sub_blocks_[block_id]
                X_sub = X_tensor[:, feature_indices]
                bpa_list.append(model.predict_proba(X_sub))

            # 2. Calculate reliability
            reliability_factors = self._calculate_reliability_factor(bpa_list)

            # 3. Modify BPAs and Fuse
            fused_probas = self._modify_and_fuse_bpas(bpa_list, reliability_factors)

            # 4. Make final decision
            _, final_preds_indices = torch.max(fused_probas, dim=1)

            final_predictions = self.label_encoder_.inverse_transform(
                final_preds_indices.cpu().numpy()
            )
            return final_predictions

        def score(self, X, y):
            y_pred = self.predict(X)
            return accuracy_score(y, y_pred)
else:
    print("=" * 50)
    print("PyTorch not installed. Skipping all PyTorch-based model skeleton definitions.")
    print("=" * 50)
    MGCN_TMIF_Model = None
    DFCSSAEs_Model = None
    BSD_SDAE_Model = None

# =============================================================================
# --- Main Execution Block ---
# =============================================================================
if __name__ == "__main__":

    print(f"SHAP Version: {shap.__version__}")

    # Warning: Detected you are still using Python 3.7.
    # To bypass the 'SYNCHRONIZE' error, parallel processing has been disabled (n_jobs=1).
    # The script will run slowly. Upgrading to Python 3.10+ is strongly recommended.

    # --- 1. Data Loading and Preprocessing ---
    print("Step 1: Preparing data...")
    try:
        data = pd.read_csv('../data/100%_Target_Total.csv')
    except FileNotFoundError:
        print("Error: CSV file not found. Please ensure the path '../data/100%_Target_Total.csv' is correct.")
        exit()

    X = data.drop('y_label', axis=1)
    y = data['y_label']

    Class = ['d1', 'd2', 'd3', 'd4', 'd5', 'd6', 'd7', 'd8', 'd9', 'd10', 'd11']
    Label = ['p1', 'p2', 'p3', 'p4', 'p5', 'p6', 'p7', 'p8', 'p9', 'p10', 'p11', 'p12', 'p13', 'p14', 'p15', 'p16',
             'p17',
             'p18', 'p19', 'p20', 'p21', 'p22', 'p23', 'p24']

    features = data.columns[:-1]  # Select all columns except the last one as features

    # --- 1A. Plot: Feature Correlation Heatmap ---
    print("Running: Correlation Heatmap")
    data_scaled_df = pd.DataFrame(data[features], columns=features)
    corr_matrix = data_scaled_df.corr()
    param_names = [f'P{i + 1}' for i in range(24)]
    df_corr = pd.DataFrame(corr_matrix.values, index=param_names, columns=param_names)

    np.fill_diagonal(df_corr.values, 1)  # Ensure the diagonal values are 1

    # 1. Create a custom colormap
    base_color = '#D62728'
    colors = [sns.light_palette(base_color, n_colors=20)[0],  # Lightest color
              sns.light_palette(base_color, n_colors=20)[-1]]  # Darkest color (base_color)
    cmap = LinearSegmentedColormap.from_list("custom_cmap", colors, N=256)

    # 2. Create a mask for the diagonal
    mask = np.eye(len(df_corr), dtype=bool)

    # Plot the heatmap
    plt.figure(figsize=(16, 12))
    # Plot the off-diagonal elements
    heatmap = sns.heatmap(
        df_corr, mask=mask, annot=True, fmt=".2f", cmap=cmap, vmin=0, vmax=1,
        annot_kws={"size": 12}, cbar_kws={"shrink": 0.8}
    )
    # Plot the diagonal elements
    sns.heatmap(
        df_corr, mask=~mask, annot=True, fmt=".2f", cmap=sns.color_palette([base_color]),
        vmin=0, vmax=1, annot_kws={"size": 12}, cbar=False
    )
    # Get the colorbar object
    cbar = heatmap.collections[0].colorbar
    if cbar:
        cbar.ax.tick_params(direction='in', labelsize=15)

    plt.tick_params(axis='both', which='both', length=0)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.xlabel('Thermal parameter', fontsize=20)
    plt.ylabel('Thermal parameter', fontsize=20)
    plt.plot()
    plt.show()

    # --- 1B. Plot: Mutual Information Feature Selection ---
    print("Running: Mutual Information Plot")
    # Calculate mutual information
    mi = mutual_info_classif(X, y, random_state=42)

    # Select features based on mutual information scores
    threshold = 0.950  # Set the MI threshold
    selected_features = np.where(mi > threshold)[0]
    print("Indices of selected features:", selected_features)

    # Convert the results to a DataFrame and sort
    mi_df = pd.DataFrame({'Feature': Label, 'MI Score': mi})
    mi_df = mi_df.sort_values('MI Score', ascending=False)

    # Plotting
    plt.figure(figsize=(20, 9))
    sns.barplot(x='MI Score', y='Feature', data=mi_df, palette='viridis')

    # Add threshold line and text
    plt.axvline(x=threshold, color='red', linestyle='--')
    plt.text(threshold + 0.01, len(mi) / 2, f'Threshold = {threshold}',
             color='red', ha='left', va='center', backgroundcolor='white', fontsize=15)

    # Add value labels to each bar
    for bar in plt.gca().patches:
        width = bar.get_width()
        plt.text(width + 0.01, bar.get_y() + bar.get_height() / 2,
                 f'{width:.4f}', ha='left', va='center', fontsize=15)

    # Customize plot ticks and labels
    plt.tick_params(axis='x', labelsize=15)
    plt.tick_params(axis='y', labelsize=15)
    plt.xlabel("Mutual information value", fontsize=20)
    plt.ylabel("Thermal parameter", fontsize=20)
    plt.tight_layout()
    plt.plot()
    plt.show()

    # --- 1C. Final Data Preparation ---
    N_CLASSES = y.nunique()
    print(f"Data loaded. Loaded from CSV. Number of classes: {N_CLASSES}")

    # Add noise
    noise_level = 0.02  # 2% noise
    noise = X.values * noise_level * np.random.randn(*X.shape)
    X = X + noise
    print(f"Added {noise_level * 100}% noise.")

    # Feature selection
    selected_features_indices = np.array([4, 5, 6, 7, 8, 9, 10, 14, 16, 20, 21, 23])
    X_selected = X.iloc[:, selected_features_indices]

    # Data split
    X_train, X_test, y_train, y_test = train_test_split(
        X_selected, y, test_size=0.2, random_state=42, shuffle=True, stratify=y
    )
    print(f"Data split complete. Training set samples: {X_train.shape[0]}, Features: {X_train.shape[1]}")

    # Data scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("Data scaling complete.")

    # --- 2. Hyperparameter Search Space Definition ---
    print("\nStep 2: Defining hyperparameter search space...")
    # This space is for SKOPT-based optimizers
    search_space = [
        Categorical(['sqrt', 'log2'], name='max_features'),
        Integer(3, 10, name='min_samples_leaf'),
        Integer(5, 50, name='n_estimators'),
        Integer(3, 15, name='max_depth')
    ]

    # --- 3. Objective Function Definition ---
    print("\nStep 3: Defining objective function...")
    # This model instance is shared by all optimizers
    rf_model_for_opt = RandomForestClassifier(criterion='gini', random_state=42)


    # Objective function for SKOPT (BO, Random Search)
    @use_named_args(search_space)
    def objective_function_skopt(**params):
        rf_model_for_opt.set_params(**params)
        score = np.mean(cross_val_score(rf_model_for_opt, X_train_scaled, y_train, cv=3, n_jobs=1, scoring='accuracy'))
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
        score = np.mean(cross_val_score(rf_model_for_opt, X_train_scaled, y_train, cv=3, n_jobs=1, scoring='accuracy'))
        return -score  # GA minimizes, so we return -score


    # --- 4. Hyperparameter Optimization Comparison ---
    print("\nStep 4: Starting Hyperparameter Optimization Comparison...")
    print("This will take some time...")

    N_CALLS = 50  # Total number of evaluations for each algorithm
    N_INITIAL_POINTS = 10  # For BO
    optimization_results = {}

    # --- 4A. Optimizer 1: Bayesian Optimization (GP) ---
    print("\nRunning 1/4: Standard Bayesian Optimization (GP)...")
    opt_result_gp = gp_minimize(
        func=objective_function_skopt, dimensions=search_space, n_calls=N_CALLS,
        n_initial_points=N_INITIAL_POINTS, acq_func='EI', random_state=42, n_jobs=1
    )
    params_list_gp = opt_result_gp.x
    optimization_results['BO (GP)'] = {
        'score': -opt_result_gp.fun,
        'params_dict': {'max_features': params_list_gp[0], 'min_samples_leaf': params_list_gp[1],
                        'n_estimators': params_list_gp[2], 'max_depth': params_list_gp[3]}
    }

    # --- 4B. Optimizer 2: Bayesian Optimization (RF) ---
    print("\nRunning 2/4: Bayesian Optimization (Random Forest)...")
    opt_result_rf = forest_minimize(
        func=objective_function_skopt, dimensions=search_space, n_calls=N_CALLS,
        n_initial_points=N_INITIAL_POINTS, random_state=42, n_jobs=1
    )
    params_list_rf = opt_result_rf.x
    optimization_results['BO (RF)'] = {
        'score': -opt_result_rf.fun,
        'params_dict': {'max_features': params_list_rf[0], 'min_samples_leaf': params_list_rf[1],
                        'n_estimators': params_list_rf[2], 'max_depth': params_list_rf[3]}
    }

    # --- 4C. Optimizer 3: Random Search (Baseline) ---
    print("\nRunning 3/4: Random Search...")
    opt_result_dummy = dummy_minimize(
        func=objective_function_skopt, dimensions=search_space, n_calls=N_CALLS, random_state=42
    )
    params_list_dummy = opt_result_dummy.x
    optimization_results['Random Search'] = {
        'score': -opt_result_dummy.fun,
        'params_dict': {'max_features': params_list_dummy[0], 'min_samples_leaf': params_list_dummy[1],
                        'n_estimators': params_list_dummy[2], 'max_depth': params_list_dummy[3]}
    }

    # --- 4D. Optimizer 4: Genetic Algorithm (GA) ---
    if ga is not None:
        print("\nRunning 4/4: Genetic Algorithm (GA)...")
        varbound = np.array([[0, 1], [3, 10], [5, 50], [3, 15]])

        # To get ~N_CALLS evaluations: population * max_num_iteration ~= N_CALLS
        ga_pop_size = 10
        ga_max_iter = 5  # Total evals = 10 * 5 = 50

        # Define the algorithm_parameters dictionary
        algorithm_parameters_dict = {
            'max_num_iteration': ga_max_iter, 'population_size': ga_pop_size, 'elit_ratio': 0.01,
            'parents_portion': 0.3, 'crossover_probability': 0.5, 'mutation_probability': 0.1,
            'crossover_type': 'uniform', 'max_iteration_without_improv': None
        }

        # Call the constructor with the correct parameter 'variable_type' ('int')
        ga_model = ga(
            function=objective_function_ga, dimension=4, variable_type='int',
            variable_boundaries=varbound, algorithm_parameters=algorithm_parameters_dict
        )
        ga_model.run()

        # Get best parameters and map to our standardized format
        ga_best_params = ga_model.best_variable
        optimization_results['GA'] = {
            'score': -ga_model.best_function,
            'params_dict': {'max_features': 'sqrt' if int(ga_best_params[0]) == 0 else 'log2',
                            'min_samples_leaf': int(ga_best_params[1]), 'n_estimators': int(ga_best_params[2]),
                            'max_depth': int(ga_best_params[3])}
        }
    else:
        print("\nSkipping 4/4: Genetic Algorithm (GA) (library not found).")

    print("\n" + "=" * 50)
    print("Step 4: Optimization Comparison Complete.")
    print("=" * 50)
    print("\nNOTE: PSO was not run as it is ill-suited for mixed (categorical/integer) search spaces.")

    # --- 5. Process Optimization Results ---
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

    # This is the final parameter set for Step 6
    best_params = best_params_from_opt.copy()
    best_params['criterion'] = 'gini'
    best_params['random_state'] = 42

    # --- 6. Train Final Model ---
    print("\nStep 6: Training final model with *best* parameters...")
    # Train the final RF model using the best parameters found in Step 5
    final_rf_model = RandomForestClassifier(**best_params)
    final_rf_model.fit(X_train_scaled, y_train)
    test_accuracy = final_rf_model.score(X_test_scaled, y_test)
    print(f"Final model accuracy on test set: {test_accuracy:.4f}")

    # --- 7. SHAP Feature Importance Analysis ---
    print("\n" + "=" * 30)
    print("Step 7: Feature selection using TreeSHAP")
    print("=" * 30)
    print("Calculating SHAP values...")

    explainer = shap.TreeExplainer(final_rf_model)
    # SHAP explainer must use the same data the model was trained on (X_train_scaled)
    shap_exp = explainer(X_train_scaled)
    shap_values_tensor = shap_exp.values

    vals = np.abs(shap_values_tensor).mean(axis=(0, 2))
    feature_names = X_train.columns  # Get feature names from X_train (DataFrame)

    shap_importance_df = pd.DataFrame({'feature': feature_names, 'mean_abs_shap': vals}).sort_values(by='mean_abs_shap',
                                                                                                     ascending=False)
    print("\nGlobal feature importance calculated by TreeSHAP (Top 10):")
    print(shap_importance_df.head(10))

    TOP_K_FEATURES = 10  # Assume we only keep Top 10
    top_features = shap_importance_df['feature'].iloc[:TOP_K_FEATURES].tolist()
    print(f"\nSelected Top {TOP_K_FEATURES} features: {top_features}")

    # Select new feature subset from original DataFrames
    X_train_shap_selected = X_train[top_features]
    X_test_shap_selected = X_test[top_features]

    # Must create a new Scaler for this new data subset
    scaler_shap = StandardScaler()
    X_train_shap_scaled = scaler_shap.fit_transform(X_train_shap_selected)
    X_test_shap_scaled = scaler_shap.transform(X_test_shap_selected)

    print("\nRetraining model using SHAP-selected features...")
    rf_model_shap_optimized = RandomForestClassifier(**best_params)
    rf_model_shap_optimized.fit(X_train_shap_scaled, y_train)
    shap_test_accuracy = rf_model_shap_optimized.score(X_test_shap_scaled, y_test)

    print("\n" + "--- Performance Comparison ---")
    print(f"Original model ({X_train.shape[1]} features) test accuracy: {test_accuracy:.4f}")
    print(f"SHAP-optimized ({TOP_K_FEATURES} features) test accuracy: {shap_test_accuracy:.4f}")
    if shap_test_accuracy >= test_accuracy - 0.005:
        print("Result: SHAP feature selection successful (similar or better performance, but simpler model).")
    else:
        print(
            "Result: SHAP feature selection led to performance drop (Top_K might be wrong or all original features were important).")

    # --- 8. D-S Evidence Fusion (Demo on RF Model) ---
    print("\n" + "=" * 40)
    print(f"Step 8: Improved DS Evidence Theory Fusion ({N_CLASSES} classes)")
    print("=" * 40)

    try:
        print("Executing DS fusion using NumPy...")
        FOD = [f'Class {i}' for i in range(N_CLASSES)]
        N_SAMPLES_TO_TEST = 5
        X_test_sample_scaled = X_test_scaled[:N_SAMPLES_TO_TEST, :]
        y_test_sample = y_test.iloc[:N_SAMPLES_TO_TEST].values

        all_tree_probs = []
        for tree in final_rf_model.estimators_:
            all_tree_probs.append(tree.predict_proba(X_test_sample_scaled))
        print(f"Obtained predictions from {len(all_tree_probs)} trees for {N_SAMPLES_TO_TEST} samples.")

        for sample_idx in range(N_SAMPLES_TO_TEST):
            print(f"\n--- Fusing Test Sample {sample_idx} ---")
            print(f"True Label: {y_test_sample[sample_idx]}")

            # Standard RF prediction
            standard_rf_probs = final_rf_model.predict_proba(X_test_sample_scaled)[sample_idx]
            standard_rf_pred = final_rf_model.predict(X_test_sample_scaled)[sample_idx]
            print(f"Standard RF prediction: {standard_rf_pred} (Top prob: {np.max(standard_rf_probs):.3f})")

            # 8A: Convert BBA to NumPy vectors
            tree_bbas_vecs = [all_tree_probs[tree_idx][sample_idx] for tree_idx in range(len(all_tree_probs))]

            # 8B: Calculate weights (Entropy and Distance)
            n_trees = len(tree_bbas_vecs)
            tree_entropies = []
            for bba_vec in tree_bbas_vecs:
                probs = bba_vec
                probs_sum = np.sum(probs)
                if probs_sum > 0:
                    probs = probs / probs_sum
                ent = shannon_entropy_scipy(probs, base=2)
                tree_entropies.append(ent)
            max_ent = np.log2(len(FOD)) if len(FOD) > 1 else 1.0
            weights_entropy = 1.0 - (np.array(tree_entropies) / max_ent)

            dist_matrix = np.zeros((n_trees, n_trees))
            for i in range(n_trees):
                for j in range(i + 1, n_trees):
                    dist = jousselme_distance_simple(tree_bbas_vecs[i], tree_bbas_vecs[j])
                    dist_matrix[i, j] = dist_matrix[j, i] = dist
            avg_distances = np.mean(dist_matrix, axis=1)
            max_dist = np.max(avg_distances)
            weights_distance = np.ones(n_trees) if max_dist == 0 else (1.0 - (avg_distances / max_dist))

            final_tree_weights = weights_entropy * weights_distance
            weights_sum = np.sum(final_tree_weights)
            if weights_sum > 0:
                final_tree_weights_normalized = final_tree_weights / weights_sum
            else:
                final_tree_weights_normalized = np.ones(n_trees) / n_trees

            # 8C: Fusion
            bba_matrix = np.array(tree_bbas_vecs)
            weights_vec = final_tree_weights_normalized.reshape(1, -1)
            fused_bba_vec = np.dot(weights_vec, bba_matrix).flatten()

            # 8D: Decision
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

    # --- 9. Ablation Study (Baseline Model) ---
    print("\n" + "=" * 50)
    print("Step 9: Ablation Study")
    print("=" * 50)

    # Strategy 3: Compare "Default RF" vs. the "Optimized RF" from Step 5.
    print("\n--- Strategy 3: No Optimization (Default RF) ---")
    print("Training default Random Forest...")
    rf_default = RandomForestClassifier(random_state=42)
    # We still use the *selected* features (X_train_scaled) for a fair comparison.
    rf_default.fit(X_train_scaled, y_train)
    acc_strategy_3 = rf_default.score(X_test_scaled, y_test)
    print(f"Accuracy (Default RF, {X_train.shape[1]} features): {acc_strategy_3:.4f}")

    # Strategies 1 & 2: Ablate the D-S fusion weights
    print("\n--- Strategies 1 & 2: DS Fusion Ablation (IDS-I & IDS-L) ---")
    print("Calculating predictions for all trees on the *entire* test set...")
    # Use 'final_rf_model' (the optimized one) as the base for DS fusion.
    all_tree_probs_test = []
    for tree in final_rf_model.estimators_:
        all_tree_probs_test.append(tree.predict_proba(X_test_scaled))
    print(f"...Done. Obtained {len(all_tree_probs_test)} tree predictions for {X_test_scaled.shape[0]} test samples.")

    n_test_samples = X_test_scaled.shape[0]
    n_trees = len(final_rf_model.estimators_)
    max_ent = np.log2(N_CLASSES) if N_CLASSES > 1 else 1.0
    preds_strategy_1 = []  # IDS-I (Entropy only)
    preds_strategy_2 = []  # IDS-L (Distance only)
    preds_ids_full = []  # Full IDS (Both)

    print("Fusing predictions for each test sample (this may take a moment)...")

    for sample_idx in range(n_test_samples):
        # 1. Get all BBAs for this sample
        tree_bbas_vecs = [all_tree_probs_test[tree_idx][sample_idx] for tree_idx in range(n_trees)]

        # 2. Calculate weights (Entropy)
        tree_entropies = []
        for bba_vec in tree_bbas_vecs:
            probs_sum = np.sum(bba_vec)
            probs_norm = (bba_vec / probs_sum) if probs_sum > 0 else (np.ones(N_CLASSES) / N_CLASSES)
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
        weights_distance = np.ones(n_trees) if max_dist == 0 else (1.0 - (avg_distances / max_dist))

        # 4. Apply weighting strategies
        # Full IDS (Baseline for fusion)
        weights_ids = weights_entropy * weights_distance
        weights_sum_ids = np.sum(weights_ids)
        final_weights_ids = (weights_ids / weights_sum_ids) if weights_sum_ids > 0 else (np.ones(n_trees) / n_trees)

        # Strategy 1: IDS-I (Entropy only)
        weights_s1 = weights_entropy
        weights_sum_s1 = np.sum(weights_s1)
        final_weights_s1 = (weights_s1 / weights_sum_s1) if weights_sum_s1 > 0 else (np.ones(n_trees) / n_trees)

        # Strategy 2: IDS-L (Distance/Conflict only)
        weights_s2 = weights_distance
        weights_sum_s2 = np.sum(weights_s2)
        final_weights_s2 = (weights_s2 / weights_sum_s2) if weights_sum_s2 > 0 else (np.ones(n_trees) / n_trees)

        # 5. Fuse and get decisions
        bba_matrix = np.array(tree_bbas_vecs)  # (n_trees, n_classes)
        fused_bba_ids = np.dot(final_weights_ids.reshape(1, -1), bba_matrix).flatten()
        fused_bba_s1 = np.dot(final_weights_s1.reshape(1, -1), bba_matrix).flatten()
        fused_bba_s2 = np.dot(final_weights_s2.reshape(1, -1), bba_matrix).flatten()

        preds_ids_full.append(np.argmax(fused_bba_ids))
        preds_strategy_1.append(np.argmax(fused_bba_s1))
        preds_strategy_2.append(np.argmax(fused_bba_s2))

    print("...Fusion complete.")

    # 6. Calculate and Display Ablation Accuracies
    print("\nCalculating final ablation accuracies...")

    acc_baseline = test_accuracy  # Baseline: Optimized RF (from Step 6)
    acc_ids_full = accuracy_score(y_test, preds_ids_full)  # Full IDS (re-calculated on full test set)
    acc_strategy_1 = accuracy_score(y_test, preds_strategy_1)  # Strategy 1
    acc_strategy_2 = accuracy_score(y_test, preds_strategy_2)  # Strategy 2
    # Strategy 3 (acc_strategy_3) was already calculated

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

    # --- 10. Performance Comparison (New Skeleton Models) ---
    print("\n" + "=" * 50)
    print("Step 10: Performance Comparison with New Skeleton Models")
    print("=" * 50)

    # --- 10A. Skeleton Model: MGCN-TMIF ---
    print("\n--- Running MGCN-TMIF (Skeleton) ---")
    acc_mgcn = 0.0
    if MGCN_TMIF_Model is not None:
        try:
            n_samples, n_feats = X_train_scaled.shape
            n_classes = N_CLASSES

            model_mgcn = MGCN_TMIF_Model(
                n_features=n_feats, n_classes=n_classes,
                k_neighbors=5, learning_rate=0.01, epochs=100
            )
            model_mgcn.fit(X_train_scaled, y_train)
            acc_mgcn = model_mgcn.score(X_test_scaled, y_test)
            print(f"MGCN-TMIF (Skeleton) Test Accuracy: {acc_mgcn:.4f}")

        except Exception as e:
            print(f"Could not run MGCN-TMIF comparison: {e}")
            print("This is expected if the model is just a skeleton.")
    else:
        print("Skipping MGCN-TMIF (torch_geometric or torch not found).")

    # --- 10B. Skeleton Model: DFCSSAEs ---
    print("\n--- Running DFCSSAEs (Skeleton) ---")
    acc_dfcssae = 0.0
    if DFCSSAEs_Model is not None:
        try:
            model_dfcssae = DFCSSAEs_Model(
                learning_rate=0.01, epochs=50, batch_size=32
            )
            model_dfcssae.fit(X_train_scaled, y_train)
            acc_dfcssae = model_dfcssae.score(X_test_scaled, y_test)
            print(f"DFCSSAEs (Skeleton) Test Accuracy: {acc_dfcssae:.4f}")

        except Exception as e:
            print(f"Could not run DFCSSAEs comparison: {e}")
            print("This is expected if the model is just a skeleton.")
    else:
        print("Skipping DFCSSAEs (torch not found).")

    # --- 10C. Skeleton Model: BSD-SDAE ---
    print("\n--- Running BSD-SDAE (Skeleton) ---")
    acc_bsd_sdae = 0.0
    if BSD_SDAE_Model is not None:
        try:
            model_bsd_sdae = BSD_SDAE_Model(
                learning_rate=0.01, epochs=50, batch_size=32
            )
            model_bsd_sdae.fit(X_train_scaled, y_train)
            acc_bsd_sdae = model_bsd_sdae.score(X_test_scaled, y_test)
            print(f"BSD-SDAE (Skeleton) Test Accuracy: {acc_bsd_sdae:.4f}")

        except Exception as e:
            print(f"Could not run BSD-SDAE comparison: {e}")
            print("This is expected if the model is just a skeleton.")
    else:
        print("Skipping BSD-SDAE (torch not found).")

    # --- 11. Final Performance Overview ---
    print("\n" + "=" * 50)
    print("--- STEP 11: FINAL PERFORMANCE OVERVIEW ---")
    print("=" * 50)
    print("--- Random Forest Methods (from Step 9) ---")
    print(f"Baseline (RF w/ {best_algo} Opt):   {acc_baseline:.4f}")
    print(f"Strategy 3 (RF w/o Optimization):    {acc_strategy_3:.4f}")
    print(f"Full IDS (DS Fusion on RF):      {acc_ids_full:.4f}")
    print("-" * 50)
    print("--- New Skeleton Methods (from Step 10) ---")
    print(f"MGCN-TMIF (Skeleton):            {acc_mgcn:.4f}")
    print(f"DFCSSAEs (Skeleton):             {acc_dfcssae:.4f}")
    print(f"BSD-SDAE (Skeleton):             {acc_bsd_sdae:.4f}")
    print("=" * 50)

    # Restore default warnings
    warnings.filterwarnings("default", category=UserWarning)

    print("\n--- Script execution finished ---")
