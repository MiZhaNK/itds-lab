PUT THE TWO KAGGLE FILES IN THIS FOLDER (data/raw/)
====================================================

You can drop either the downloaded .zip files or the extracted .csv files here.
The pipeline unzips .zip files automatically the first time it runs.

1) PRIMARY dataset (used for cleaning, EDA, testing, models, clustering)
   Name   : Pakistan House Price Prediction
   Author : Ebrahim Haque Bhatti (Kaggle)
   Link   : https://www.kaggle.com/datasets/ebrahimhaquebhatti/pakistan-house-price-prediction
   Zip    : pakistan-house-price-prediction.zip
   CSV    : Entities.csv   (168,446 rows, 18 columns, listings from 2018-2019)
   Columns used: price, city, location, property_type, Total_Area (already in sq ft),
                 bedrooms, baths, purpose, latitude, longitude

2) SECONDARY dataset (used only to compare city price per sq ft)
   Name   : Zameen.com Property Data Pakistan (Top 10 Cities) - "Zameen.com Dataset as of June 26 2023"
   Author : Saad Aziz (Kaggle)
   Find it: https://www.kaggle.com/datasets?search=zameen.com+dataset+as+of+june+26+2023
   Zip    : zameencom-dataset-as-of-june-26-2023.zip
   CSV    : Zameen.com Dataset as of June 26 2023.csv   (92,765 rows, 22 columns)
   Columns used: Price, City, Location, Property Type, Size (in Zameen.com) (text such as
                 "5 Marla", "1.2 Kanal", "120 Sq. Yd."), Bedrooms, Baths, Purpose

If your files have different names or column names, add them to
PRIMARY_FILE_CANDIDATES / SECONDARY_FILE_CANDIDATES / COLUMN_CANDIDATES in src/config.py.
The raw files are ignored by git (.gitignore) because they are large.
