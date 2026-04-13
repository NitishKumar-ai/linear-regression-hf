import gradio as gr
import pandas as pd
from datasets import load_dataset
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


def load_data(file, hf_dataset):
    if file is not None:
        df = pd.read_csv(file.name)
    elif hf_dataset:
        dataset = load_dataset(hf_dataset)
        df = dataset["train"].to_pandas()
    else:
        return None, "No data provided"

    return df, "Data loaded successfully"


def get_columns(df):
    if df is None:
        return []
    return df.select_dtypes(include=["number"]).columns.tolist()


def run_regression(df, target):
    if df is None or target is None:
        return "Invalid input"

    df = df.dropna()

    X = df.drop(columns=[target])
    y = df[target]

    X = X.select_dtypes(include=["number"])

    if X.shape[1] == 0:
        return "No numeric features available"

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    corr = df.corr(numeric_only=True)[target].sort_values(ascending=False)

    result = f"""
    R2 Score: {r2:.4f}
    MSE: {mse:.4f}

    Top Correlations:
    {corr.head(10)}
    """

    return result


with gr.Blocks() as app:
    gr.Markdown("# Linear Regression Analyzer")

    file_input = gr.File(label="Upload CSV")
    hf_input = gr.Textbox(label="Hugging Face Dataset (optional)")

    load_btn = gr.Button("Load Data")
    output_msg = gr.Textbox(label="Status")

    df_state = gr.State()

    load_btn.click(
        fn=load_data,
        inputs=[file_input, hf_input],
        outputs=[df_state, output_msg],
    )

    target_dropdown = gr.Dropdown(label="Select Target Column")

    refresh_btn = gr.Button("Get Columns")
    refresh_btn.click(
        fn=get_columns,
        inputs=df_state,
        outputs=target_dropdown,
    )

    run_btn = gr.Button("Run Regression")
    result_output = gr.Textbox(label="Results")

    run_btn.click(
        fn=run_regression,
        inputs=[df_state, target_dropdown],
        outputs=result_output,
    )

app.launch()