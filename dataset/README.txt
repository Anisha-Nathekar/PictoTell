================================================================
  FLICKR8K DATASET — SETUP INSTRUCTIONS
================================================================

Place the Flickr8k dataset files in THIS folder as shown below:

  image_caption_generator/
  └── dataset/
      ├── Images/               ← PASTE ALL 8,091 .jpg FILES HERE
      │   ├── 1000268201_693b08cb0e.jpg
      │   ├── 1001773457_577c3a7d70.jpg
      │   └── ... (8,000+ images)
      │
      ├── captions.txt          ← PASTE THIS FILE HERE
      │
      ├── train_images.txt      ← auto-created by prepare_dataset.py
      ├── val_images.txt        ← auto-created by prepare_dataset.py
      └── test_images.txt       ← auto-created by prepare_dataset.py

----------------------------------------------------------------
DOWNLOAD
----------------------------------------------------------------
1. Go to: https://www.kaggle.com/datasets/adityajn105/flickr8k
2. Click "Download" (requires free Kaggle account)
3. Extract the downloaded archive.zip
4. Copy the Images/ folder → dataset/Images/
5. Copy captions.txt        → dataset/captions.txt

----------------------------------------------------------------
WHAT captions.txt LOOKS LIKE (Kaggle 3-column format)
----------------------------------------------------------------
image_name              caption_number  caption
1000268201_693b08cb0e.jpg    0    A child in a pink dress ...
1000268201_693b08cb0e.jpg    1    A girl going into a wooden building .
...

----------------------------------------------------------------
STEP AFTER PLACING FILES
----------------------------------------------------------------
Run this once to validate the dataset and create train/val/test splits:

    python dataset/prepare_dataset.py

Then train the model:

    python training/train.py

================================================================
