import gradio as gr
import pandas as pd
import joblib
import os

# Load the trained model
model    = joblib.load("fraud_model.pkl")
features = joblib.load("features.pkl")


def build_features(amount, old_orig, new_orig, old_dest, new_dest, txn_type):
    is_transfer = 1 if txn_type == "TRANSFER" else 0
    return pd.DataFrame([{
        "amount"            : amount,
        "oldbalanceOrg"     : old_orig,
        "newbalanceOrig"    : new_orig,
        "oldbalanceDest"    : old_dest,
        "newbalanceDest"    : new_dest,
        "orig_balance_diff" : old_orig - new_orig,
        "dest_balance_diff" : new_dest - old_dest,
        "orig_zero_after"   : int(new_orig == 0),
        "dest_unchanged"    : int(old_dest == new_dest and amount > 0),
        "is_transfer"       : is_transfer,
        "amount_ratio"      : amount / (old_orig + 1),
        "error_balance_orig": new_orig + amount - old_orig,
        "error_balance_dest": old_dest + amount - new_dest,
    }])


def check_transaction(amount, old_orig, new_orig, old_dest, new_dest, txn_type):
    sample = build_features(amount, old_orig, new_orig, old_dest, new_dest, txn_type)
    prob   = model.predict_proba(sample)[0][1]
    pct    = prob * 100

    if pct >= 75:
        result = (
            f"🚨  HIGH RISK — This looks like fraud\n\n"
            f"Fraud Probability : {pct:.1f}%\n"
            f"Action            : Block this transaction immediately\n\n"
            f"Red flags detected:\n"
            f"  • {'Sender account drained to zero' if new_orig == 0 else 'Unusually high amount ratio'}\n"
            f"  • {'Recipient balance unchanged' if old_dest == new_dest else 'Suspicious balance pattern'}"
        )
    elif pct >= 40:
        result = (
            f"⚠️   MEDIUM RISK — Needs a closer look\n\n"
            f"Fraud Probability : {pct:.1f}%\n"
            f"Action            : Flag for manual review before processing"
        )
    else:
        result = (
            f"✅  LOW RISK — Looks legitimate\n\n"
            f"Fraud Probability : {pct:.1f}%\n"
            f"Action            : Safe to proceed"
        )

    return result


# ── Interface ──────────────────────────────────────────────
with gr.Blocks(theme=gr.themes.Soft(), title="M-Pesa Fraud Detector") as demo:

    gr.Markdown("""
    # 🔍 M-Pesa Fraud Detection System
    Enter the transaction details below to instantly check if it looks fraudulent.
    Built on **6.3 million** mobile money transactions using **XGBoost + SMOTE**.
    > **ROC-AUC: 0.9990 · Fraud Recall: 100% · Fraud Precision: 97%**
    ---
    """)

    with gr.Row():
        with gr.Column():
            amount   = gr.Number(label="Transaction Amount (KES)",    value=10000)
            old_orig = gr.Number(label="Sender Old Balance (KES)",    value=50000)
            new_orig = gr.Number(label="Sender New Balance (KES)",    value=40000)
            old_dest = gr.Number(label="Recipient Old Balance (KES)", value=5000)
            new_dest = gr.Number(label="Recipient New Balance (KES)", value=15000)
            txn_type = gr.Dropdown(
                choices=["TRANSFER", "CASH_OUT"],
                label="Transaction Type",
                value="TRANSFER"
            )
            btn = gr.Button("Check Transaction 🔍", variant="primary")

        with gr.Column():
            result = gr.Textbox(
                label="Detection Result",
                lines=8,
                interactive=False
            )

    btn.click(
        fn=check_transaction,
        inputs=[amount, old_orig, new_orig, old_dest, new_dest, txn_type],
        outputs=result
    )

    gr.Markdown("### 🧪 Try These Examples")
    gr.Examples(
        examples=[
            [500000, 500000, 0,      0,     500000, "TRANSFER"],
            [5000,   50000,  45000,  10000, 15000,  "CASH_OUT"],
            [200000, 200000, 0,      0,     0,      "TRANSFER"],
            [100000, 500000, 400000, 50000, 150000, "CASH_OUT"],
        ],
        inputs=[amount, old_orig, new_orig, old_dest, new_dest, txn_type],
        outputs=result,
        fn=check_transaction,
        cache_examples=True,
        label="Click any row to auto-fill and run"
    )

    gr.Markdown("""
    ---
    Built by **Jemimah Mugure Kaberia** · BSc Data Science, Co-operative University of Kenya  
    [GitHub](https://github.com/jemimahkaberia)
    """)

demo.launch()