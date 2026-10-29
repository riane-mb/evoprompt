import pandas as pd
from llm_utils import get_llm_response
from evaluate import calculate_exact_match
import wandb

def run_baseline():
    print("Loading financial complaints dataset...")
    wandb.init(project="evoprompt-project", name="human-baseline")
    df = pd.read_csv("data/finance_complaints.csv").dropna(subset=["narrative", "product"])
    prompt = "You are a financial compliance expert. Read the following consumer complaint and classify it into its main category. Reply strictly with one of these exact labels: credit_reporting, debt_collection, mortgages_and_loans, credit_card, retail_banking. Reply with only the category name."
    
    total_score = 0.0
    num_samples = 15
    
    print(f"Running baseline on {num_samples} samples...\n")
    for index, row in df.head(num_samples).iterrows():
        text = row["narrative"]
        truth = row["product"]
        prediction=get_llm_response(prompt,text)
        score= calculate_exact_match(prediction,truth)
        total_score+= score 
        wandb.log({"step_score": score})
        print(f"Vrai: {truth} | Prédit: {prediction} | Score: {score}")
        pass 
        # --------------------

    accuracy = total_score / num_samples
    print(f"\nBaseline Accuracy: {accuracy * 100}%")
    wandb.log({"baseline_accuracy": accuracy * 100})
    wandb.finish()

if __name__ == "__main__":
    run_baseline()