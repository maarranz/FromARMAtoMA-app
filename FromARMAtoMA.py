import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima_process import ArmaProcess

# --- Setup ---
st.set_page_config(
    page_title="ARMA(3,3) Infinite MA Representation",
    layout="wide"
)

# --- Functions ---

def run_ma_weights_analysis(phi1, phi2, phi3, theta1, theta2, theta3, num_weights):
    """
    Checks for causality and computes the MA($\infty$) $\psi$ weights using impulse_response.
    """
    
    # 1. Causality Check (Manual Root Check for robustness)
    # AR Characteristic Poly: 1 - phi1*L - phi2*L^2 - phi3*L^3 = 0. 
    # Coeffs: [-phi3, -phi2, -phi1, 1]
    ar_poly_coeffs = np.array([-phi3, -phi2, -phi1, 1])
    ar_roots = np.roots(ar_poly_coeffs)
    
    # Causality requires all roots of the AR polynomial to be OUTSIDE the unit circle (|L| > 1).
    is_causal = np.all(np.abs(ar_roots) > 1)
    
    if not is_causal:
        return False, None, ar_roots

    # 2. Weight Calculation (Process is Causal)
    
    # statsmodels convention for ArmaProcess: AR: [1, -phi1, -phi2, -phi3], MA: [1, theta1, theta2, theta3]
    ar_params = np.array([1, -phi1, -phi2, -phi3])
    ma_params = np.array([1, theta1, theta2, theta3])

    try:
        process = ArmaProcess(ar=ar_params, ma=ma_params)
    except ValueError as e:
        st.error(f"Internal error creating process: {e}")
        return False, None, ar_roots

    # Calculate the infinite MA weights ($\psi_j$) using the stable impulse_response method.
    # We request num_weights + 1 because the weights start at $\psi_0=1$.
    psi_weights = process.impulse_response(num_weights + 1)
    
    # Create DataFrame for display
    df = pd.DataFrame({
        'Lag (j)': np.arange(num_weights + 1),
        r'$\psi_j$ Weight': psi_weights,
        'Cumulative $\sum\psi_j$': np.cumsum(np.abs(psi_weights))
    })
    
    return True, df, ar_roots

def plot_ma_weights(df):
    """Plots the $\psi$ weights."""
    fig, ax = plt.subplots(figsize=(10, 5))
    
    # Stem plot for $\psi$ weights
    ax.stem(df['Lag (j)'], df[r'$\psi_j$ Weight'], linefmt='b-', markerfmt='bo', basefmt='r-')
    
    ax.set_title(r'Weights ($\psi_j$) of the Infinite MA Representation')
    ax.set_xlabel('Lag (j)')
    ax.set_ylabel(r'Weight ($\psi_j$)')
    ax.axhline(0, color='black', linewidth=0.8)
    ax.grid(axis='y', linestyle='--', alpha=0.6)
    
    st.pyplot(fig)


# --- UI Layout ---

st.sidebar.header("ARMA(3,3) Coefficients")
st.sidebar.markdown("Define the parameters for the process:")

# 1. AR Coefficients ($\phi_1, \phi_2, \phi_3$)
st.sidebar.subheader(r"Autoregressive (AR) Coefficients ($\phi$)") 
phi1 = st.sidebar.slider(r"$\phi_1$:", -1.99, 1.99, 0.5, 0.01)
phi2 = st.sidebar.slider(r"$\phi_2$:", -0.99, 0.99, 0.3, 0.01)
phi3 = st.sidebar.slider(r"$\phi_3$:", -0.99, 0.99, 0.1, 0.01)

# 2. MA Coefficients ($\theta_1, \theta_2, \theta_3$)
st.sidebar.subheader(r"Moving Average (MA) Coefficients ($\theta$)")
theta1 = st.sidebar.slider(r"$\theta_1$:", -1.99, 1.99, 0.2, 0.01)
theta2 = st.sidebar.slider(r"$\theta_2$:", -0.99, 0.99, 0.2, 0.01)
theta3 = st.sidebar.slider(r"$\theta_3$:", -0.99, 0.99, 0.1, 0.01)

# 3. Number of Weights
st.sidebar.subheader("Output Control")
num_weights = st.sidebar.slider("Number of Weights to Display (j=1 to N):", 1, 50, 20)


# --- Main Content ---

st.header("ARMA(3,3) Infinite MA Representation ($\Psi$) Explorer")
st.markdown(r"""
This application calculates the weights ($\psi_j$) of the infinite Moving Average ($\text{MA}(\infty)$) representation of a Causal $\text{ARMA}(3,3)$ process:
$$ Y_t = \sum_{j=0}^{\infty} \psi_j \epsilon_{t-j} $$
The weights are derived from the relationship $\Psi(L) = \frac{\Theta(L)}{\Phi(L)}$, where $\psi_0 = 1$.
""")

# Run the core logic
is_causal, weights_df, ar_roots = run_ma_weights_analysis(phi1, phi2, phi3, theta1, theta2, theta3, num_weights)

st.markdown("---")
st.subheader("1. Causality Check (Prerequisite for MA($\infty$))")

if not is_causal:
    st.error("The ARMA(3,3) process is **NON-CAUSAL** (Non-Stationary).")
    st.warning("The infinite MA representation does not exist for non-causal processes. Please adjust the AR ($\phi$) coefficients.")
    
    # Display the roots for verification
    st.markdown("---")
    st.subheader("AR Characteristic Polynomial Roots (L)")
    st.markdown("Causality requires all root **Magnitudes** to be **greater than 1** (outside the unit circle).")
    for i, root in enumerate(ar_roots):
        root_str = f"{root.real:.4f} + {root.imag:.4f}i" if root.imag != 0 else f"{root.real:.4f}"
        if np.abs(root) <= 1:
            st.error(f"Root {i+1}: `{root_str}` | **Magnitude:** `{np.abs(root):.4f}` (Violates Causality)")
        else:
            st.info(f"Root {i+1}: `{root_str}` | **Magnitude:** `{np.abs(root):.4f}`")

else:
    st.success("The ARMA(3,3) process is **CAUSAL** (Stationary). The infinite MA representation exists.")
    
    # 3. Results (Plot and Table)
    st.markdown("---")
    st.subheader("2. Infinite MA Weights ($\psi_j$)")

    col_plot, col_table = st.columns([7, 3])

    with col_plot:
        plot_ma_weights(weights_df)
    
    with col_table:
        st.markdown(f"**Calculated Weights (Lags 0 to {num_weights}):**")
        # Display the table, excluding the cumulative column for a cleaner sidebar look
        st.dataframe(weights_df[['Lag (j)', r'$\psi_j$ Weight']].set_index('Lag (j)'), use_container_width=True)

    st.markdown("""
    The plot illustrates how the effects of an innovation ($\epsilon_t$) persist over time. 
    Since the process is Causal, the weights must decay, eventually approaching zero.
    """)
