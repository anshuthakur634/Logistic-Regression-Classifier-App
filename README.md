# Logistic Regression Classifier App

This app shows a live logistic regression classifier with interactive plots for binary and multiclass classification. You can adjust parameters like regularization, learning rate, and solver to see how the decision boundary changes in real time.

## How to Use
1. Select a dataset (Binary or Multiclass) from the sidebar.
2. Adjust model parameters in the sidebar:
   - **C**: Learning rate (C = 1.0 is default)
   - **penalty**: Choose L2, L1, or ElasticNet regularization
   - **solver**: Choose optimization algorithm (e.g., 'newton-cg', 'lbfgs', 'liblinear', etc.)
   - **max iterations**: Control training steps
   - **l1 ratio**: Adjust L1 regularization strength
3. Click **"Run Algorithm"** to train the model and see the accuracy score.
4. The decision boundary will update in the plot automatically.

## Technical Details
- Built with Python, Scikit-learn, and Streamlit
- Uses synthetic data generation via `make_blobs`
- Decision boundary visualizes model predictions across the feature space
- Accuracy is calculated on a test set using `accuracy_score`

## Requirements
- Python 3.7+
- Required packages: `streamlit`, `matplotlib`, `scikit-learn`, `numpy`
