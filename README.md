# EvoPrompt: Evolutionary Prompt Optimization for Automotive NLP

## 📌 Overview
This project implements an automated pipeline that uses Evolutionary Algorithms (Genetic Algorithms and Differential Evolution) to discover the optimal LLM prompt for an industrial NLP task. 

Based on the ICLR 2024 paper *"Connecting Large Language Models with Evolutionary Algorithms Yields Powerful Prompt Optimizers"*, this system generates, evaluates, and mutates prompts without human intervention, treating the LLM itself as the evolutionary operator.

**Use Case:** Classifying mechanical car defects from real driver complaints (NHTSA database) into specific vehicle components (e.g., Engine, Brakes, Steering).

## 🛠️ Tech Stack
* **Orchestration:** Python, LangChain
* **LLM Inference:** Groq API (Llama 3) for high-speed, low-compute cloud inference
* **MLOps & Tracking:** Weights & Biases (W&B) for fitness scoring and mutation monitoring
* **Data:** NHTSA Car Defect Complaints Dataset

## 📁 Project Structure
* `data/` - Contains the NHTSA complaints dataset (CSV).
* `src/baseline.py` - Evaluates a human-crafted baseline prompt for comparison.
* `src/evo_prompt.py` - The core evolutionary algorithm (Population Initialization, Selection, Crossover, Mutation).
* `src/evaluate.py` - Fitness function computing the Exact Match score.
* `src/llm_utils.py` - Configuration for LangChain and the Groq API.

## 🚀 Setup & Execution
1. Clone this repository.
2. Create a virtual environment and activate it:
   ```bash
   python -m venv env
   source env/bin/activate  
   On Windows use: .\env\Scripts\activate 
   ```

3. Install the required dependencies:
```bash pip install -r requirements.txt```
4. Create a .env file at the root of the project and add your API keys:
GROQ_API_KEY=your_groq_api_key
WANDB_API_KEY=your_wandb_api_key

5.Run the baseline evaluation:
```bash python src/baseline.py```


