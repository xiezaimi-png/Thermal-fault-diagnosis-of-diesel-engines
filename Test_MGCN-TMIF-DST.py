import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# PyTorch Geometric is required for this model
try:
    import torch_geometric.nn as gnn
    from torch_geometric.data import Data
    from sklearn.neighbors import kneighbors_graph
except ImportError:
    print("Warning: torch_geometric not found. MGCN_TMIF_Model will not work.")
    print("Please install: pip install torch_geometric")

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score


# --- MGCN-TMIF Scikit-Learn Wrapper ---

class MGCN_TMIF_Model(BaseEstimator, ClassifierMixin):
    """
    This is a SKELETON class for the MGCN-TMIF model.
    You must implement the logic in the "TODO" sections
    based on the specifics of your paper.
    """

    def __init__(self, n_features, n_classes, k_neighbors=5, learning_rate=0.01, epochs=100, device='cpu'):
        """
        Initialize model hyperparameters.
        """
        self.n_features = n_features
        self.n_classes = n_classes
        self.k_neighbors = k_neighbors  # K for the K-NN graph
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.device = torch.device(device)
        self.model = None
        self.label_encoder_ = None

    def _build_graph(self, X):
        """
        (Private method) TODO: Build the graph from tabular data.
        This is a critical step. Using a K-NN graph as an example.
        """
        # 1. Use K-NN to compute the adjacency matrix (sparse)
        adjacency_matrix = kneighbors_graph(X, self.k_neighbors, mode='connectivity', include_self=False)

        # 2. Convert to PyTorch Geometric 'edge_index' format
        coo = adjacency_matrix.tocoo()
        edge_index = torch.tensor([coo.row, coo.col], dtype=torch.long).to(self.device)
        return edge_index

    def _define_gcn_architecture(self):
        """
        (Private method) TODO: Define your "Modified GCN" (MGCN) architecture.
        Using a simple GCNConv as a placeholder.
        """

        class SimpleGCN(nn.Module):
            def __init__(self, in_feat, out_classes):
                super(SimpleGCN, self).__init__()
                # Abstract mentions "deep mining", so multiple layers might be needed
                self.conv1 = gnn.GCNConv(in_feat, 64)
                self.conv2 = gnn.GCNConv(64, out_classes)

            def forward(self, x, edge_index):
                x = self.conv1(x, edge_index).relu()
                x = self.conv2(x, edge_index)

                # Abstract mentions "combining with Dirichlet"
                # This typically means the GCN outputs Dirichlet alphas, not logits.
                # Alphas must be positive, so use softplus.
                alphas = torch.nn.functional.softplus(x) + 1.0  # Ensure alphas > 1
                return alphas

        return SimpleGCN(self.n_features, self.n_classes).to(self.device)

    def _dirichlet_loss(self, alphas, y_true):
        """
        (Private method) TODO: Define the Evidential Deep Learning loss function.
        This is core to the MGCN-TMIF's success.
        """
        # 'y_true' is (N,)
        # 'alphas' is (N, C)

        # 1. Convert y_true to one-hot encoding
        y_one_hot = torch.nn.functional.one_hot(y_true, num_classes=self.n_classes).float()

        S = torch.sum(alphas, dim=1)

        # This is a standard Evidential Loss (Type-II MLO)
        loss = torch.sum(y_one_hot * (torch.digamma(S) - torch.digamma(alphas)) +
                         (1.0 - y_one_hot) * (torch.log(alphas) - torch.digamma(alphas) + torch.digamma(S)))

        return torch.mean(loss)

    def fit(self, X, y):
        """
        Train the model
        """
        # 1. Encode labels
        self.label_encoder_ = LabelEncoder()
        y_encoded = self.label_encoder_.fit_transform(y)

        # 2. Convert data to Tensors
        # Note: GCNs are often trained semi-supervised on all data.
        # The X here should be *all* data used for graph construction.
        X_tensor = torch.tensor(X, dtype=torch.float).to(self.device)
        y_tensor = torch.tensor(y_encoded, dtype=torch.long).to(self.device)

        # 3. TODO: Build graph
        print("MGCN-TMIF: Building graph...")
        edge_index = self._build_graph(X)
        self.graph_data_ = Data(x=X_tensor, edge_index=edge_index, y=y_tensor)

        # 4. TODO: Define GCN model
        self.model = self._define_gcn_architecture()

        # 5. TODO: Training loop
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)

        print("MGCN-TMIF: Starting training...")
        self.model.train()
        for epoch in range(self.epochs):
            optimizer.zero_grad()

            # GCN runs on the entire graph
            alphas = self.model(self.graph_data_.x, self.graph_data_.edge_index)

            # TODO: Loss Function
            # We only compute loss on training nodes (if semi-supervised).
            # But in this scenario, all X_train_scaled has labels, so we use all nodes.
            loss = self._dirichlet_loss(alphas, self.graph_data_.y)

            loss.backward()
            optimizer.step()

            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{self.epochs}, Loss: {loss.item():.4f}")

        print("MGCN-TMIF: Training complete.")
        self.model.eval()

        # Note on GCNs: GCNs are transductive (not inductive). They have "seen"
        # all nodes during training. This makes predicting on *new*, unseen
        # test data a design challenge. The 'predict' method below must
        # contain the paper's logic for handling new samples.

        return self

    def predict(self, X):
        """
        Make predictions on new data.
        """
        if self.model is None:
            raise RuntimeError("Model is not trained. Call fit() first.")

        X_tensor = torch.tensor(X, dtype=torch.float).to(self.device)

        with torch.no_grad():
            # TODO: Implement the *actual* prediction logic for new samples.
            # GCNs are transductive, and GCNConv cannot process nodes that
            # were not in the training graph's edge_index.
            # You must replace this placeholder with your paper's method
            # (e.g., using an inductive GCN like GraphSAGE, or
            # re-building the graph with test nodes).

            # --- [PLACEHOLDER LOGIC] ---
            # Simulating output, as the real prediction logic is complex.
            print("MGCN-TMIF: Warning - Using placeholder prediction logic.")
            # The real 'alphas' should come from your GCN's inductive method.
            alphas = torch.rand(X.shape[0], self.n_classes).to(self.device) + 1.0
            # --- [END PLACEHOLDER] ---

            # 2. Abstract mentions "integrated D-S evidence theory"
            # For a Dirichlet distribution, Evidence E = alphas - 1
            evidence = alphas - 1.0

            # "BBA" (Basic Belief Assignment)
            S = torch.sum(alphas, dim=1, keepdim=True)
            bba = evidence / S  # m(A_i) = E_i / S

            # 3. TODO: Implement "reduced D-S evidence theory (DST)"
            # Apply your fusion rule here.
            # The simplest decision rule (as a placeholder) is to use max evidence.
            final_decision_indices = torch.argmax(evidence, dim=1)

            # 4. Decode labels
            final_predictions = self.label_encoder_.inverse_transform(final_decision_indices.cpu().numpy())

            return final_predictions

    def score(self, X, y):
        """
        Evaluate the model's accuracy.
        """
        y_pred = self.predict(X)
        return accuracy_score(y, y_pred)