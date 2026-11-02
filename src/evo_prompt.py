import re
from llm_utils import get_llm_response
import pandas as pd
from evaluate import calculate_exact_match
import wandb
from fetch_data import load_data
import json

def generate_initial_population(base_prompt: str, num_variations: int = 5) -> list:
    print(f"Generating {num_variations} prompt variations for the initial population...")
    
    meta_prompt = f"""
    You are an expert Prompt Engineer. From the base prompt below, generate {num_variations} variations of it. 
    These variations will be used as a base population for an evolutionary algorithm, so they need to be of different types (e.g., concise, highly detailed, step-by-step, persona-driven, and analytical).
    
    Strictly format your response by wrapping each prompt variation in <PROMPT> and </PROMPT> tags. Do not output any other conversational text.

    Here is the base prompt: {base_prompt}
    """

    response = get_llm_response(meta_prompt, "")
    prompts_list = re.findall(r'<PROMPT>(.*?)</PROMPT>', response, re.DOTALL)
    clean_prompts = [p.strip() for p in prompts_list]
    
    return clean_prompts



def evaluate_prompt(prompt: str, df: pd.DataFrame, num_samples: int = 5) -> float:
    """Teste un seul prompt sur le dataset et retourne son score de précision."""
    total_score = 0.0
    for _, row in df.head(num_samples).iterrows():
        text = row["narrative"]
        truth = row["product"]
        
        prediction = get_llm_response(prompt, text)
        total_score += calculate_exact_match(prediction, truth)
        
    return total_score / num_samples

def evaluate_population(population: list) -> dict:
    print("\nLoading dataset for fitness evaluation...")
    df = load_data().dropna(subset=["narrative", "product"])
    
    scored_population = {}
    
    print(f"Evaluating fitness for {len(population)} prompts...\n")
    for i, prompt in enumerate(population):
        print(f"Testing Prompt {i+1}...")
        score = evaluate_prompt(prompt, df)
        scored_population[prompt] = score
        print(f"Score: {score * 100}%\n")
        
    return scored_population

def mutate_prompts(parent_prompts: list, num_children: int = 5) -> list:
    meta_prompt = f"""
        You are an expert Prompt Engineer. From the parents prompts below, generate {num_children} mutations of it. 
        These mutations will be used as a mutation population for an evolutionary algorithm, so they need to take their best qualities and keep them. 
        Strictly format your response by wrapping each new prompt in <PROMPT> and </PROMPT> tags. Do not output any other conversational text.
    
        Here are the parents prompt: {parent_prompts}
        """
    response = get_llm_response(meta_prompt, "")
    prompts_list = re.findall(r'<PROMPT>(.*?)</PROMPT>', response, re.DOTALL)
    clean_prompts = [p.strip() for p in prompts_list]
    if len(clean_prompts) == 0:
            print("⚠️ The LLM formatted its response poorly (missing tags). Retrying...")
        
    return clean_prompts

def run_evolution(base_prompt: str, generations: int = 3):
    # Initialisation de la session sur ton dashboard
    wandb.init(project="evoprompt-project", name="evolution-run")
    
    print(f"--- STARTING EVOLUTION ({generations} GENERATIONS) ---")
    population = generate_initial_population(base_prompt)
    
    for gen in range(generations):
        print(f"\n========== GENERATION {gen} ==========")
        
        scored_pop = evaluate_population(population)
        sorted_prompts = sorted(scored_pop.items(), key=lambda item: item[1], reverse=True)
        
        best_prompt, best_score = sorted_prompts[0]
        
        # Calcul du score moyen de la population
        avg_score = sum(scored_pop.values()) / len(scored_pop)
        
        print(f"\n🏆 BEST SCORE GENERATION {gen} : {best_score * 100}%")
        print(f"Prompt : {best_prompt}\n")
        
        # Envoi des métriques à Weights & Biases pour les graphiques
        wandb.log({
            "generation": gen,
            "best_score": best_score * 100,
            "average_score": avg_score * 100,
            "best_prompt": best_prompt
        })
        
        if gen < generations - 1:
            parents = [sorted_prompts[0][0], sorted_prompts[1][0]]
            print(f"Selecting the top 2 prompts as parents for generation {gen + 1}...")
            population = mutate_prompts(parents, num_children=5)
            
    print("\n=== EVOLUTION COMPLETE ===")
    
    # Clôture propre de la connexion W&B
    wandb.finish()
    
    return best_prompt


if __name__ == "__main__":
    human_prompt = "You are a financial compliance expert. Read the following consumer complaint and classify it into its main category. Reply strictly with one of these exact labels: credit_reporting, debt_collection, mortgages_and_loans, credit_card, retail_banking. Reply with only the category name."
    run_evolution(human_prompt, generations=3)

def lambda_handler(event, context):
    """
    Entry point for AWS Lambda.
    'event' contains the data passed when triggering the function.
    'context' provides information about the execution environment.
    """
    print("🚀 Launching EvoPrompt from AWS Cloud!")
    
    # 1. Retrieve the initial prompt from the incoming request
    # If the request is missing this field, use a default prompt
    human_prompt = event.get("human_prompt", "You are a financial compliance expert. Read the following consumer complaint and classify it into its category. Reply with one of these exact labels: credit_reporting, debt_collection, mortgages_and_loans, credit_card, retail_banking.")
    generations = event.get("generations", 3)
    
    try:
        # 2. Run the evolutionary algorithm (which reads data from S3)
        best_prompt = run_evolution(human_prompt, generations=generations)
        
        # 3. Return the formatted response for the web API
        return {
            'statusCode': 200,
            'headers': {
                'Content-Type': 'application/json'
            },
            'body': json.dumps({
                'message': 'Evolution completed successfully',
                'winning_prompt': best_prompt
            })
        }
        
    except Exception as e:
        # Error handling to prevent the API from failing silently
        return {
            'statusCode': 500,
            'body': json.dumps({'error': str(e)})
        }