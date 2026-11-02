import kagglehub
import shutil
import os

import os
import boto3
import pandas as pd
from io import BytesIO

def load_data():
    print("☁️ Connexion to AWS S3...")
    
    
    s3 = boto3.client(
        's3',
        aws_access_key_id=os.getenv('AWS_ACCESS_KEY_ID'),
        aws_secret_access_key=os.getenv('AWS_SECRET_ACCESS_KEY')
    )
    
  
    bucket_name = 'evo-prompt-data-riane' 
    file_key = 'finance_complaints.csv'
    
    response = s3.get_object(Bucket=bucket_name, Key=file_key)
    
    
    df = pd.read_csv(response['Body'])
    return df

if __name__ == "__main__":
    load_data()