import kaggle

def download_dataset():
    """
    Downloads the Vehicle Insurance Claim Fraud Detection dataset from Kaggle.
    Requires Kaggle API setup (kaggle.json in ~/.kaggle/).
    """
    kaggle.api.dataset_download_files('shivamb/vehicle-claim-fraud-detection', path='data/', unzip=True)
    print("Dataset downloaded and unzipped to data/")

if __name__ == "__main__":
    download_dataset()
