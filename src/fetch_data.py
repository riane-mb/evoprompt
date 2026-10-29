import kagglehub
import shutil
import os

def download_data():
    print("Downloading financial complaints dataset via kagglehub...")
    
    # Ton snippet Kaggle
    path = kagglehub.dataset_download("shashwatwork/consume-complaints-dataset-fo-nlp")
    print(f"Downloaded to cache: {path}")
    
    # Kaggle cache le fichier, on va le copier dans notre projet
    os.makedirs("data", exist_ok=True)
    
    # Le fichier s'appelle complaints_processed.csv dans ce dataset
    source_file = os.path.join(path, "complaints_processed.csv")
    destination = "data/finance_complaints.csv"
    
    shutil.copy(source_file, destination)
    print(f"Success! Dataset successfully moved to: {destination}")

if __name__ == "__main__":
    download_data()